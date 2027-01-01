//! Native bridge: one outstanding scene snapshot, one persistent 3D texture.
//! Never synchronize a render frame with ONNX, nor copy GPU buffers back to the CPU.
use super::{
    NeuralLighting, NeuralStatus, Stats,
    field::{Frame, Grid, Sampler},
};
use crate::lighting::{LightingPipeline, SceneLightingExtractor};
use std::time::Duration;
use vela_lighting::{
    CameraSliceInput, GpuLocalLight, STAGE_CLUSTERED_LIGHTS, STAGE_FROXEL_FOG, STAGE_HDR,
    STAGE_LOCAL_FOG, STAGE_VOLUMETRICS,
    gpu::FrameInputs,
    simd_fog_cull::{ExtractedFogVolume, MAX_LOCAL_FOG_VOLUMES},
};
use vela_onnx::{
    Endpoint, Fixed, Runtime, Target, Worker,
    anyhow::{Context, Result, ensure},
    half::f16,
    tensor,
};
use vela_time::Instant;
use wgpu as w;

/// Built-in analytic FP16 network, independent of scene data.
pub const MODEL: &[u8] = include_bytes!("froxels.onnx");

pub struct Job {
    pub frame: Option<Frame>,
    pub lights: Vec<GpuLocalLight>,
    pub volumes: Vec<ExtractedFogVolume>,
    pub pixels: Vec<[f16; 4]>,
    pub inference: Duration,
    pub elapsed: Duration,
}

impl Job {
    pub fn new(grid: Grid) -> Self {
        Self {
            frame: None,
            lights: Vec::with_capacity(64),
            volumes: Vec::with_capacity(MAX_LOCAL_FOG_VOLUMES),
            pixels: vec![[f16::ZERO; 4]; grid.cells()],
            inference: Duration::ZERO,
            elapsed: Duration::ZERO,
        }
    }

    pub fn predict(
        &mut self,
        sampler: &mut Sampler,
        model: &mut Fixed,
        options: &NeuralLighting,
    ) -> Result<()> {
        let start = Instant::now();
        let frame = self.frame.as_ref().context("no frame in volumetric job")?;
        sampler.fill(frame, &self.lights, &self.volumes, options);
        let before = Instant::now();
        let result = model.predict(&sampler.input)?;
        let output = result[0].try_extract_tensor::<f16>()?.1;
        self.inference = before.elapsed();
        let cells = self.pixels.len();
        ensure!(
            output.len() == 4 * cells,
            "unexpected ONNX froxel output size"
        );
        for (i, pixel) in self.pixels.iter_mut().enumerate() {
            let rgba = [
                output[i],
                output[cells + i],
                output[2 * cells + i],
                output[3 * cells + i],
            ];
            ensure!(
                rgba.iter().all(|v| v.is_finite()),
                "non-finite ONNX froxel at {i}"
            );
            *pixel = [
                rgba[0].max(f16::ZERO),
                rgba[1].max(f16::ZERO),
                rgba[2].max(f16::ZERO),
                rgba[3].clamp(f16::ZERO, f16::ONE),
            ];
        }
        self.elapsed = start.elapsed();
        Ok(())
    }
}

/// After outrunning a volume, stay on the native path until a new one can
/// survive a whole update cycle. Otherwise fast pans flash at the worker rate.
pub struct Recovery {
    pub camera: CameraSliceInput,
    pub since: Duration,
}

impl Recovery {
    pub fn new(frame: &Frame) -> Self {
        Self {
            camera: frame.camera,
            since: frame.time,
        }
    }

    pub fn ready(&mut self, frame: &Frame, options: &NeuralLighting, worker: Duration) -> bool {
        if !frame.within_motion(&self.camera, options) {
            *self = Self::new(frame);
            return false;
        }
        // A cut straight to a resting camera needs no additional delay.
        if self.camera.eye == frame.camera.eye
            && self.camera.forward == frame.camera.forward
            && self.camera.up == frame.camera.up
        {
            return true;
        }
        // One period to request the next snapshot and one to deliver it.
        let horizon = options.update_interval().max(worker).saturating_mul(2);
        frame.time.saturating_sub(self.since) >= horizon.min(options.max_age)
    }
}

pub struct Transport {
    pub grid: Grid,
    pub options: NeuralLighting,
    pub worker: Worker<Box<Job>>,
    pub view: w::TextureView,
    pub start: Instant,
    pub origin_generation: u64,
    /// Only this snapshot may be published when the single worker returns.
    pub pending: Option<Frame>,
    pub current: Option<Frame>,
    pub recovery: Option<Recovery>,
}

impl Transport {
    pub fn load(device: &w::Device, options: NeuralLighting) -> Result<(Endpoint, Self)> {
        let target = match &options.target {
            Target::Auto => Target::Npu,
            selected => selected.clone(),
        };
        let model =
            Runtime::shared()?.from_bytes(options.model.as_deref().unwrap_or(MODEL), target)?;
        let (input, _) = tensor(model.session.inputs())?;
        let (output, _) = tensor(model.session.outputs())?;
        let grid = Grid::from_shapes(&input, &output)?;
        let limit = device.limits().max_texture_dimension_3d as usize;
        ensure!(
            grid.width.max(grid.height).max(grid.depth) <= limit,
            "froxel graph exceeds the device's 3D texture limit"
        );
        let endpoint = model.endpoint.clone();
        let mut fixed = model.fixed::<f16>()?;
        let mut sampler = Sampler::new(grid);
        // Compile and validate eagerly at level load, never during a frame.
        fixed
            .predict(&sampler.input)
            .context("volumetric model warm-up failed")?;
        let worker_options = options.clone();
        let worker = Worker::spawn(Box::new(Job::new(grid)), move |job| {
            job.predict(&mut sampler, &mut fixed, &worker_options)
        })?;
        let texture = device.create_texture(&w::TextureDescriptor {
            label: Some("Vela ONNX integrated lighting"),
            size: w::Extent3d {
                width: grid.width as u32,
                height: grid.height as u32,
                depth_or_array_layers: grid.depth as u32,
            },
            dimension: w::TextureDimension::D3,
            format: w::TextureFormat::Rgba16Float,
            usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST,
            sample_count: 1,
            mip_level_count: 1,
            view_formats: &[],
        });
        let view = texture.create_view(&w::TextureViewDescriptor::default());
        Ok((
            endpoint,
            Self {
                grid,
                options,
                worker,
                view,
                start: Instant::now(),
                origin_generation: 0,
                pending: None,
                current: None,
                recovery: None,
            },
        ))
    }

    pub fn update(
        &mut self,
        queue: &w::Queue,
        inputs: &mut FrameInputs<'_>,
        extracted: &SceneLightingExtractor,
        stats: &mut Stats,
        paused: bool,
    ) -> Result<Option<CameraSliceInput>> {
        let settings = &inputs.settings;
        let enabled = !paused
            && settings.stage_enabled(STAGE_FROXEL_FOG | STAGE_HDR)
            && settings.hdr.enabled
            && settings.render_method.uses_hdr_pipeline();
        let lights =
            if settings.stage_enabled(STAGE_CLUSTERED_LIGHTS) && settings.light_grid.enabled {
                inputs.local_lights
            } else {
                &[]
            };
        let volumes = if settings.stage_enabled(STAGE_LOCAL_FOG) {
            extracted.volumetrics.volumes.as_slice()
        } else {
            &[]
        };
        let frame = Frame {
            scene: extracted.last_scene_id,
            time: self.start.elapsed(),
            stages: settings.stages & (STAGE_VOLUMETRICS | STAGE_CLUSTERED_LIGHTS),
            camera: inputs.camera,
            sun: inputs.sun,
            fog: settings.fog,
            grid: self.grid.resample(settings.froxel_fog),
            lights: lights.len(),
            volumes: volumes.len(),
        };
        stats.lights = frame.lights;
        stats.volumes = frame.volumes;
        if self.origin_generation != extracted.last_origin_generation {
            // The worker owns the old job until it returns. Remove its publication ticket now,
            // even when the shift is too small to trip the motion gate or is reversed at once.
            self.origin_generation = extracted.last_origin_generation;
            self.pending = None;
            self.current = None;
            self.recovery = None;
        }
        if !enabled
            || self
                .recovery
                .as_mut()
                .is_some_and(|probe| probe.ready(&frame, &self.options, stats.last_worker))
        {
            self.recovery = None;
        }
        let active = enabled && self.recovery.is_none();
        let was_visible = self.current.is_some();
        // Invalidate in-flight work on the cut itself, even if the camera
        // returns (or the pass resumes) before the worker finishes.
        let valid = |old: &Frame| active && frame.accepts(old, &self.options);
        self.pending = self.pending.filter(valid);
        self.current = self.current.filter(valid);
        if let Some(job) = self.worker.poll()? {
            stats.last_worker = job.elapsed;
            stats.last_inference = job.inference;
            if let Some(old) = self.pending.take() {
                let texture = self.view.texture();
                queue.write_texture(
                    texture.as_image_copy(),
                    bytemuck::cast_slice(&job.pixels),
                    w::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(texture.width() * 8),
                        rows_per_image: Some(texture.height()),
                    },
                    texture.size(),
                );
                self.current = Some(old);
                stats.uploads += 1;
            } else {
                stats.rejected += 1;
            }
        }
        if active && was_visible && self.current.is_none() {
            // Allow one speculative request immediately after a cut. If the
            // turn continues, the gate above discards it before publication.
            self.recovery = Some(Recovery::new(&frame));
        }
        let due = self.current.is_none_or(|last| {
            frame.time.saturating_sub(last.time) >= self.options.update_interval()
        });
        if active
            && self.pending.is_none()
            && due
            && self.worker.try_submit(|job| {
                job.frame = Some(frame);
                job.lights.clear();
                job.lights.extend_from_slice(lights);
                job.volumes.clear();
                job.volumes.extend_from_slice(volumes);
            })?
        {
            self.pending = Some(frame);
            stats.submissions += 1;
        }
        Ok(self.current.map(|source| {
            inputs.settings.froxel_fog = source.grid;
            source.camera
        }))
    }
}

impl LightingPipeline {
    pub fn prepare_neural<'a>(
        &mut self,
        queue: &w::Queue,
        mut inputs: FrameInputs<'a>,
        extracted: &SceneLightingExtractor,
    ) -> FrameInputs<'a> {
        let Some(lighting) = self.neural.as_deref_mut() else {
            return inputs;
        };
        lighting.stats.using_onnx = false;
        let Some(pass) = &mut lighting.transport else {
            lighting.stats.native_frames += 1;
            return inputs;
        };
        if self
            .renderer
            .volumetric
            .external_froxels
            .as_ref()
            .is_some_and(|view| view != &pass.view)
        {
            lighting.status =
                NeuralStatus::Fallback("another froxel producer took over".to_owned());
            lighting.transport = None;
            lighting.stats.native_frames += 1;
            return inputs;
        }
        let ready = match pass.update(
            queue,
            &mut inputs,
            extracted,
            &mut lighting.stats,
            lighting.paused,
        ) {
            Ok(camera) => camera.map(|source| (pass.view.clone(), source)),
            Err(error) => {
                lighting.status = NeuralStatus::Fallback(format!("{error:#}"));
                lighting.transport = None;
                None
            }
        };
        lighting.stats.using_onnx = ready.is_some();
        if let Some((view, source)) = ready {
            self.renderer.set_external_froxels_from(view, source);
            lighting.stats.accelerated_frames += 1;
        } else {
            self.renderer.set_external_froxels(None);
            lighting.stats.native_frames += 1;
        }
        inputs
    }
}
