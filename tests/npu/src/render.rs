//! Change one producer (clustered lights, morph deformation, or contact shadows)
//! in Hybrid. Time capture through GPU completion, not just prediction.
pub mod control;
pub mod grid;
pub mod morph;
pub mod shadow;

use crate::{
    Case, Model,
    metrics::{ReadbackScratch, Stats, compute_image_quality},
    scenes::{BuiltScenario, ScenarioConfig, ScenarioId, build_scenario, set_orbit_camera},
};
use anyhow::{Context, Result, ensure};
use grid::Grid;
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::Instant;
use vela::{
    gpu::{self, wgpu as w},
    lighting::{HybridQuality, LightingPipeline, RenderMethod, sun_from_light},
    prelude::PointLight,
    view::Light,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub extent: [u32; 2],
    pub count: usize,
    pub tile_shift: u32,
    pub slices: u32,
    pub padding: f32,
    pub cutoffs: Vec<f32>,
    pub pairs: usize,
    pub morph: Option<morph::Config>,
    pub shadow: Option<shadow::Settings>,
}

#[derive(Clone, Copy, Debug)]
pub enum Mode {
    Reference,
    Exact,
    Balanced,
    Performance,
    Deferred,
    GpuGrid,
    GpuSphere(f32),
    Native(f32),
    Projection(f32),
    Simd,
    GpuSkin,
    GpuBatch,
    GpuPacked,
    GpuSparse,
    Shadow(u32),
    Loopback,
    GpuFilter,
    Ort,
}

pub enum Work {
    Lights(Box<Grid>, Box<control::Control>),
    Crowd(Box<morph::Crowd>),
    Shadow(shadow::Shadow),
}

pub struct Bench {
    pub pipe: LightingPipeline,
    pub scene: BuiltScenario,
    pub queue: w::Queue,
    pub target: w::TextureView,
    pub work: Work,
    pub amplitudes: Vec<f32>,
}

pub struct Fixture {
    pub bench: Bench,
    pub modes: Vec<Mode>,
    pub texture: w::Texture,
    pub adapter: String,
}

pub struct Capture {
    pub images: Vec<Vec<u8>>,
    pub masks: Vec<Vec<u8>>,
    pub vertices: Value,
}

pub struct Sample {
    /// Same boundary as render_methods: capture through GPU completion.
    pub frame: f64,
    /// Also include camera, light and procedural animation updates.
    pub wall: f64,
    pub inject: f64,
    pub infer: f64,
    pub entries: usize,
    pub overflow: usize,
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        if let Some(shadow) = self.shadow {
            ensure!(self.morph.is_none(), "choose only one render experiment");
            shadow.validate(self.extent[0])?;
        }
        ensure!(
            (128..=2048).contains(&self.count),
            "expected 128..2048 lights"
        );
        ensure!(
            self.extent.iter().all(|n| (64..=4096).contains(n)),
            "invalid extent"
        );
        ensure!(
            (4..=6).contains(&self.tile_shift) && (1..=64).contains(&self.slices),
            "invalid grid"
        );
        ensure!(
            self.pairs > 0 && (0.0..=1.5).contains(&self.padding),
            "invalid pairs or cell padding"
        );
        ensure!(
            !self.cutoffs.is_empty() && self.cutoffs.iter().all(|c| (0.0..=1.0).contains(c)),
            "invalid cutoffs"
        );
        Ok(())
    }

    pub fn setup(&self, model: Option<Model>) -> Result<Fixture> {
        self.validate()?;
        let instance = w::Instance::new(gpu::instance_descriptor());
        let adapter = gpu::block_on(instance.request_adapter(&w::RequestAdapterOptions {
            power_preference: w::PowerPreference::HighPerformance,
            ..Default::default()
        }))?;
        let (device, queue) = gpu::block_on(gpu::request_device(&adapter))?;
        let [width, height] = self.extent;
        let format = w::TextureFormat::Rgba8UnormSrgb;
        let texture = device.create_texture(&w::TextureDescriptor {
            label: Some("vela-npu Hybrid"),
            size: w::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target = texture.create_view(&Default::default());
        let mut pipe = LightingPipeline::new(&device, &queue, format, width, height, 2048);
        pipe.renderer.temporal_jitter = false;
        let mut scene = build_scenario(
            self.shadow
                .map_or(ScenarioId::ManyLights, |s| s.scene.into()),
            ScenarioConfig {
                local_lights: self.count,
                ..Default::default()
            },
            &mut pipe,
            &queue,
        )?;
        let amplitudes = scene
            .scene
            .iter::<PointLight>()
            .map(|(_, pt)| pt.intensity)
            .collect();
        let mut modes = Vec::with_capacity(5 + self.cutoffs.len() * 3);
        let work = if let Some(s) = self.shadow {
            modes.extend([Mode::Shadow(s.reference), Mode::Shadow(0)]);
            for steps in [2, 4, 6, 8] {
                if steps != s.steps && steps < s.reference {
                    modes.push(Mode::Shadow(steps));
                }
            }
            modes.extend([
                Mode::Shadow(s.steps),
                Mode::Loopback,
                Mode::GpuFilter,
                Mode::Ort,
            ]);
            Work::Shadow(shadow::Shadow::new(
                &mut pipe.renderer,
                &queue,
                self,
                model,
            )?)
        } else if let Some(params) = self.morph {
            if !params.batched_only {
                modes.extend([Mode::Simd, Mode::GpuSkin]);
            }
            if params.active < params.targets {
                modes.push(Mode::GpuSparse);
            }
            modes.extend([Mode::GpuBatch, Mode::GpuPacked, Mode::Ort]);
            Work::Crowd(Box::new(morph::Crowd::new(
                params,
                &pipe,
                &queue,
                &mut scene.scene,
                model.context("missing morph model")?,
            )?))
        } else {
            pipe.capture_view(&mut scene.scene, scene.camera, &target)?;
            let grid = Grid::new(
                self,
                &pipe.list,
                scene.orbit,
                model.context("missing grid model")?,
            )?;
            let control = control::Control::new(&device, &queue, &grid)?;
            modes.extend([
                Mode::Exact,
                Mode::Balanced,
                Mode::Performance,
                Mode::Deferred,
                Mode::GpuGrid,
            ]);
            for &cutoff in &self.cutoffs {
                modes.extend([
                    Mode::Native(cutoff),
                    Mode::GpuSphere(cutoff),
                    Mode::Projection(cutoff),
                ]);
            }
            Work::Lights(Box::new(grid), Box::new(control))
        };
        let bench = Bench {
            pipe,
            scene,
            queue,
            target,
            work,
            amplitudes,
        };
        Ok(Fixture {
            bench,
            modes,
            texture,
            adapter: adapter.get_info().name,
        })
    }

    pub fn measure(&self, case: &Case, model: Model) -> Result<Value> {
        let Fixture {
            mut bench,
            modes,
            texture,
            adapter,
        } = self.setup(Some(model))?;
        let device = bench.pipe.renderer.device.clone();
        let mut measurements: Vec<Vec<Sample>> = modes
            .iter()
            .map(|_| Vec::with_capacity(self.pairs * 2 * case.samples))
            .collect();
        let mut blocks: Vec<Vec<f64>> = modes
            .iter()
            .map(|_| Vec::with_capacity(self.pairs * 2))
            .collect();
        for pass in 0..self.pairs * 2 {
            for j in 0..modes.len() {
                let index = if pass % 2 == 0 {
                    j
                } else {
                    modes.len() - 1 - j
                };
                let mut times = Vec::with_capacity(case.samples);
                for frame in 0..case.warmup + case.samples {
                    let sample = bench.frame(self, modes[index], frame, false)?;
                    if frame >= case.warmup {
                        times.push(sample.frame);
                        measurements[index].push(sample);
                    }
                }
                blocks[index].push(Stats::compute(&mut times).p50);
            }
        }
        let mut scratch = ReadbackScratch::default();
        let [width, height] = self.extent;
        let mut capture = |mode| -> Result<Capture> {
            let mut images = Vec::with_capacity(4);
            let mut masks = Vec::with_capacity(4);
            let mut position = 0.0_f32;
            let mut normal = 0.0_f32;
            // Adjacent poses, an abrupt light switch-off and a new camera sector.
            for (step, change) in [(0, false), (1, false), (2, true), (350, true)] {
                bench.frame(self, mode, step, change)?;
                let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
                scratch.read_rgba8(&device, &bench.queue, &texture, &mut pixels)?;
                if step == 0 {
                    let path = case.output.with_extension(format!("{mode:?}.ppm"));
                    crate::metrics::save_ppm_rgba(&path.to_string_lossy(), width, height, &pixels)?;
                }
                if let Some(settings) = self.shadow {
                    let snapshot = (step == 1
                        && case.selection.endpoint.is_none()
                        && matches!(mode, Mode::Shadow(n) if n == settings.steps))
                    .then(|| case.output.with_extension("bin"));
                    let mask = bench.shadow_mask(mode, snapshot.as_deref())?;
                    if step == 0 {
                        std::fs::write(
                            case.output.with_extension(format!("{mode:?}.mask")),
                            &mask,
                        )?;
                    }
                    masks.push(mask);
                }
                // Export a real, nonzero render input for WebNN / WASM replay.
                // The mobile/browser comparison times the projection, not a frame.
                if step == 1 && case.selection.endpoint.is_none() {
                    let input = match (&bench.work, mode) {
                        (Work::Crowd(c), Mode::Ort) => Some(&c.input),
                        (Work::Lights(g, _), Mode::Projection(k)) if k == self.cutoffs[0] => {
                            Some(&g.input)
                        }
                        _ => None,
                    };
                    if let Some(data) = input {
                        std::fs::write(
                            case.output.with_extension("bin"),
                            bytemuck::cast_slice(data),
                        )?;
                    }
                }
                if let Work::Crowd(crowd) = &mut bench.work {
                    let [p, n] = crowd.error(&bench.pipe, &bench.queue)?;
                    position = position.max(p);
                    normal = normal.max(n);
                }
                images.push(pixels);
            }
            let error = self
                .morph
                .map(|_| json!({"max_position_m":position,"max_normal_l2":normal}));
            Ok(Capture {
                images,
                masks,
                vertices: json!(error),
            })
        };
        let reference = capture(match (self.morph, self.shadow) {
            (Some(_), _) => Mode::Simd,
            (_, Some(s)) => Mode::Shadow(s.reference),
            _ => Mode::Reference,
        })?;
        let mut rows = Vec::with_capacity(modes.len());
        let mut native: Option<Vec<Vec<u8>>> = None;
        for ((mode, samples), block) in modes.into_iter().zip(measurements).zip(blocks) {
            let Capture {
                images,
                masks,
                vertices,
            } = capture(mode)?;
            let quality = quality_between(&reference.images, &images, self.extent)?;
            let shadow_error = self
                .shadow
                .map(|_| shadow::compare(&reference.masks, &masks))
                .transpose()?;
            let same_algorithm =
                if let (Mode::Projection(_) | Mode::GpuSphere(_) | Mode::Ort, Some(control)) =
                    (mode, &native)
                {
                    Some(quality_between(control, &images, self.extent)?)
                } else {
                    None
                };
            if matches!(mode, Mode::Native(_) | Mode::GpuFilter) {
                native = Some(images);
            }
            let stats = |get: fn(&Sample) -> f64| {
                let mut data: Vec<_> = samples.iter().map(get).collect();
                let s = Stats::compute(&mut data);
                json!({"p50":s.p50,"p95":s.p95})
            };
            rows.push(json!({
                "method":format!("{mode:?}"), "frame_ms":stats(|s|s.frame), "wall_ms":stats(|s|s.wall),
                "block_p50_ms":block,
                "build_ms":stats(|s|s.inject), "infer_ms":stats(|s|s.infer),
                "entries":stats(|s|s.entries as f64), "max_overflows":samples.iter().map(|s|s.overflow).max(),
                "quality":quality, "vs_native":same_algorithm, "vertex_error":vertices, "shadow_error":shadow_error,
            }));
        }
        let mut result =
            json!({"adapter":adapter, "frames_per_method":case.samples*2*self.pairs, "rows":rows});
        match &bench.work {
            Work::Lights(grid, _) => {
                result["cells"] = json!(grid.cells.len());
                result["total_cells"] = json!(grid.headers.len());
            }
            Work::Crowd(crowd) => result["vertices"] = json!(crowd.rig.targets.vertices),
            Work::Shadow(_) => result["scene"] = json!(bench.scene.id.label()),
        }
        Ok(result)
    }
}

impl Bench {
    pub fn frame(
        &mut self,
        config: &Config,
        mode: Mode,
        step: usize,
        change: bool,
    ) -> Result<Sample> {
        let wall = Instant::now();
        let pipe = &mut self.pipe;
        let built = &mut self.scene;
        let angle = built.orbit.initial_angle + built.orbit.speed * step as f32 / 60.0;
        set_orbit_camera(&mut built.scene, built.camera, &built.orbit, angle)?;
        for (i, ((_, lamp), &power)) in built
            .scene
            .iter_mut::<PointLight>()
            .zip(&self.amplitudes)
            .enumerate()
        {
            lamp.intensity = if change && i % 2 == 0 { 0.0 } else { power };
        }
        let mut settings = built.settings;
        settings.render_method = match mode {
            Mode::Reference => RenderMethod::VisibilityPrepass,
            Mode::Deferred => {
                settings.render_config.deferred_tiled.use_25d_mask = true;
                settings.render_config.deferred_tiled.max_tile_lights = 256;
                RenderMethod::DeferredTiled
            }
            _ => RenderMethod::Hybrid,
        };
        settings.render_config.hybrid.quality = match mode {
            Mode::Exact => HybridQuality::Exact,
            Mode::Balanced => HybridQuality::Balanced,
            _ => HybridQuality::Performance,
        };
        if let (Some(s), Work::Shadow(filter)) = (config.shadow, &self.work) {
            settings.render_config.hybrid.quality = HybridQuality::Balanced;
            let steps = if let Mode::Shadow(n) = mode {
                n
            } else {
                s.steps
            };
            settings.contact.enabled = steps != 0;
            settings.contact.num_steps = steps;
            let mut stage = filter.lock()?;
            stage.mode = mode;
            stage.timing = None;
        }
        if matches!(
            mode,
            Mode::Native(_) | Mode::Projection(_) | Mode::GpuGrid | Mode::GpuSphere(_)
        ) {
            settings.light_grid = config.grid();
            settings.render_config.hybrid.tiled_light_cutoff = 0;
        }
        match &mut self.work {
            Work::Lights(_, control) if matches!(mode, Mode::GpuSphere(_)) => {
                // The GPU control trades a fixed stride for no global allocator.
                settings.light_grid.max_culled_entries = control.rows * control.stride;
            }
            Work::Crowd(crowd) => crowd.animate(step),
            _ => {}
        }
        pipe.settings = settings;
        let start = Instant::now();
        if let (Work::Crowd(crowd), Mode::Ort) = (&mut self.work, mode) {
            crowd.start()?;
        }
        pipe.capture_view(&mut built.scene, built.camera, &self.target)?;
        let list = std::mem::take(&mut pipe.list);
        let mut extractor = std::mem::take(&mut pipe.extractor);
        pipe.sync_shadow_cache(&mut extractor);
        let sun = sun_from_light(Light::from_scene(&built.scene), pipe.sun_radius);
        let [w, h] = config.extent;
        extractor.extract(&built.scene, &list, sun, &settings, w, h);
        pipe.prepare(
            &self.queue,
            &list,
            &mut extractor,
            sun,
            settings,
            config.extent,
        )?;
        let mut sample = Sample {
            frame: 0.0,
            wall: 0.0,
            inject: 0.0,
            infer: 0.0,
            entries: 0,
            overflow: 0,
        };
        if let (Work::Lights(grid, _), Mode::Projection(cutoff) | Mode::Native(cutoff)) =
            (&mut self.work, mode)
        {
            let begin = Instant::now();
            sample.infer = grid.inject(
                &mut pipe.renderer,
                &self.queue,
                list.view,
                cutoff,
                matches!(mode, Mode::Native(_)),
            )?;
            sample.inject = begin.elapsed().as_secs_f64() * 1e3;
            sample.entries = grid.indices.len();
        }
        let mut encoder = pipe
            .renderer
            .device
            .create_command_encoder(&Default::default());
        match (&mut self.work, mode) {
            (Work::Lights(_, control), Mode::GpuSphere(cutoff)) => control.encode(
                &mut pipe.renderer,
                &self.queue,
                &mut encoder,
                list.view,
                cutoff,
            )?,
            (Work::Crowd(crowd), _) => {
                let begin = Instant::now();
                sample.infer = crowd.encode(mode, pipe, &self.queue, &mut encoder)?;
                sample.inject = begin.elapsed().as_secs_f64() * 1e3;
            }
            _ => {}
        }
        pipe.encode(
            &mut encoder,
            &self.target,
            &mut extractor,
            built.scene.background,
        );
        if let Work::Shadow(filter) = &self.work
            && !matches!(mode, Mode::Shadow(_))
        {
            [sample.inject, sample.infer] = filter
                .lock()?
                .timing
                .take()
                .context("contact filter was skipped")??;
        }
        self.queue.submit([encoder.finish()]);
        pipe.list = list;
        pipe.extractor = extractor;
        pipe.renderer
            .device
            .poll(w::PollType::wait_indefinitely())?;
        let done = Instant::now();
        sample.frame = (done - start).as_secs_f64() * 1e3;
        sample.wall = (done - wall).as_secs_f64() * 1e3;
        if let (Work::Lights(grid, _), Mode::Projection(_) | Mode::Native(_)) = (&self.work, mode) {
            sample.overflow = grid.headers.iter().filter(|h| h[1] == u32::MAX).count();
        }
        Ok(sample)
    }
}

pub fn quality_between(
    reference: &[Vec<u8>],
    images: &[Vec<u8>],
    [w, h]: [u32; 2],
) -> Result<Value> {
    let mut psnr = 100.0_f64;
    let mut ssim = 1.0_f64;
    let mut edge = 0.0_f64;
    let mut delta = 0.0_f64;
    for (i, (r, c)) in reference.iter().zip(images).enumerate() {
        let q = compute_image_quality(r, c, w, h)?;
        psnr = psnr.min(q.psnr_db);
        ssim = ssim.min(q.ssim);
        edge = edge.max(q.edge_mean_abs_diff);
        if (1..=2).contains(&i) {
            let sum: u64 = r
                .iter()
                .zip(c)
                .zip(reference[i - 1].iter().zip(&images[i - 1]))
                .enumerate()
                .filter(|(ch, _)| ch % 4 != 3)
                .map(|(_, ((&a, &b), (&prev_a, &prev_b)))| {
                    (i16::from(a) - i16::from(prev_a) - i16::from(b) + i16::from(prev_b))
                        .unsigned_abs() as u64
                })
                .sum();
            delta = delta.max(sum as f64 / (3.0 * w as f64 * h as f64));
        }
    }
    Ok(json!({"min_psnr":psnr,"min_ssim":ssim,"max_edge_mae":edge,"max_delta_mae":delta}))
}
