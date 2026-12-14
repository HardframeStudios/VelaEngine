//! cargo run --release --example garden
//! cargo run --release --example garden -- --headless --benchmark --frames 120 --output /tmp/garden.ppm
//! Endless woodland. Hold Space to ascend, release to land. P pauses the wind.
#[cfg(feature = "audit-alloc")]
#[path = "../audit/frame_path/alloc_counter.rs"]
pub mod alloc_counter;
#[path = "garden_sim/bedrock.rs"]
pub mod bedrock;
#[path = "garden_sim/bench.rs"]
pub mod bench;
#[path = "garden_sim/devtools.rs"]
pub mod devtools;
#[path = "garden_sim/flora.rs"]
pub mod flora;
#[path = "garden_sim/horizon.rs"]
pub mod horizon;
#[path = "atom_sim/readback.rs"]
pub mod readback;
#[path = "garden_sim/report.rs"]
pub mod report;
#[path = "garden_sim/window.rs"]
pub mod window;
#[path = "garden_sim/world.rs"]
pub mod world;

use anyhow::{Context, Result};
use std::{
    fmt::Write,
    time::{Duration, Instant},
};
use vela::{
    diagnostics::FrameTimes,
    gpu::wgpu as w,
    hud::Hud,
    lighting::{
        LightingPipeline, LightingSettings, STAGE_CLUSTERED_LIGHTS, STAGE_CONTACT_SHADOWS,
        STAGE_CSM, STAGE_GTAO, STAGE_HDR, STAGE_SHADOW_CACHE, SceneLightingExtractor,
        gpu::Occlusion,
    },
    prelude::*,
};
use world::{GardenWorld, PRESETS, build_world_with, step_world, sun_from_angles};

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;
pub const CLEAR: Vec3 = Vec3::new(0.11, 0.20, 0.36);

#[derive(Clone, Debug)]
pub struct Options {
    pub scale: usize,
    pub lights: usize,
    pub cascades: usize,
    pub shadow_size: u32,
    pub warmup: u32,
    pub clustered: bool,
    pub show_clusters: bool,
    pub cluster_triangles: u32,
    pub clustered_shadows: bool,
    pub shadows: bool,
    pub occlusion: bool,
    pub retained_table: bool,
    pub single: bool,
    pub micro: bool,
    pub save: bool,
    pub vsync: bool,
    pub hud: bool,
    pub headless: bool,
    pub benchmark: bool,
    pub software: bool,
    pub frozen: bool,
    pub sun_move: bool,
    pub frames: Option<u32>,
    pub output: Option<String>,
    pub json: Option<String>,
    pub compare: Option<String>,
    pub port: Option<u16>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            scale: 2,
            lights: 1024,
            cascades: 4,
            shadow_size: 4096,
            warmup: 30,
            clustered: true,
            show_clusters: false,
            cluster_triangles: vela::clusters::CLUSTER_TRIANGLES,
            clustered_shadows: true,
            shadows: true,
            occlusion: true,
            retained_table: true,
            single: false,
            micro: false,
            save: false,
            vsync: false,
            hud: true,
            headless: false,
            benchmark: false,
            software: false,
            frozen: false,
            sun_move: false,
            frames: None,
            output: None,
            json: None,
            compare: None,
            port: None,
        }
    }
}

pub fn parse_args() -> Result<Options> {
    let mut o = Options::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--scale" => {
                o.scale = it
                    .next()
                    .context("--scale requires 0|1|2")?
                    .parse::<usize>()?
                    .min(2)
            }
            "--lights" => {
                o.lights = it
                    .next()
                    .context("--lights requires count")?
                    .parse::<usize>()?
                    .clamp(1, 4096)
            }
            "--cascades" => {
                o.cascades = it
                    .next()
                    .context("--cascades requires 1..4")?
                    .parse::<usize>()?
                    .clamp(1, 4)
            }
            "--shadow-size" => {
                o.shadow_size = it
                    .next()
                    .context("--shadow-size requires texels")?
                    .parse::<u32>()?
                    .clamp(256, 4096)
            }
            "--frames" => o.frames = Some(it.next().context("--frames requires count")?.parse()?),
            "--warmup" => o.warmup = it.next().context("--warmup requires count")?.parse()?,
            "--cluster" => {
                o.cluster_triangles = it
                    .next()
                    .context("--cluster requires triangle count")?
                    .parse::<u32>()?
                    .max(1)
            }
            "--output" => o.output = Some(it.next().context("--output requires path")?),
            "--json" => o.json = Some(it.next().context("--json requires path")?),
            "--compare" => o.compare = Some(it.next().context("--compare requires path")?),
            "--port" => o.port = Some(it.next().context("--port requires port")?.parse()?),
            "--show-clusters" => o.show_clusters = true,
            "--clusters" | "--virtual-dag" => o.clustered = true,
            "--no-clusters" | "--whole" => o.clustered = false,
            "--clustered-shadows" => o.clustered_shadows = true,
            "--no-clustered-shadows" => o.clustered_shadows = false,
            "--shadows" => o.shadows = true,
            "--no-shadows" => o.shadows = false,
            "--occlusion" => o.occlusion = true,
            "--no-occlusion" => o.occlusion = false,
            "--retained-table" => o.retained_table = true,
            "--no-retained-table" => o.retained_table = false,
            "--single" => o.single = true,
            "--save" => o.save = true,
            "--micro" => {
                o.micro = true;
                o.headless = true;
            }
            "--headless" => o.headless = true,
            "--benchmark" => {
                o.benchmark = true;
                o.headless = true;
            }
            "--software" => o.software = true,
            "--vsync" => o.vsync = true,
            "--no-hud" => o.hud = false,
            "--frozen" => o.frozen = true,
            "--sun-move" => o.sun_move = true,
            other => anyhow::bail!("unknown option: {other}"),
        }
    }
    Ok(o)
}

pub struct GardenDemo {
    pub opts: Options,
    pub device: w::Device,
    pub queue: w::Queue,
    pub pipeline: LightingPipeline,
    pub extractor: SceneLightingExtractor,
    pub hud: Hud,
    pub world: GardenWorld,
    pub view: RenderList,
    pub settings: LightingSettings,
    pub frames: FrameTimes<120>,
    pub cam_pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub paused: bool,
    pub keys: [bool; 10],
    pub altitude: f32,
    pub destination: Option<Vec3>,
    pub last: Option<Instant>,
    pub time: Time,
    pub present_label: String,
    pub status: String,
    pub dt_bridge: devtools::GardenDevtools,
}

impl GardenDemo {
    pub fn new(
        opts: Options,
        adapter: &w::Adapter,
        format: w::TextureFormat,
        width: u32,
        height: u32,
    ) -> Result<Self> {
        let (device, queue) = pollster::block_on(vela::gpu::request_device(adapter))?;
        let mut settings = LightingSettings {
            fog_density: 0.,
            surface_grain: 1.,
            ..Default::default()
        };
        if opts.show_clusters {
            settings.debug_view = vela::lighting::DebugView::GeometryClusters;
        }
        settings.csm.max_distance = 108.;
        settings.csm.cascade_count = opts.cascades;
        settings.csm.shadow_size = opts.shadow_size;
        settings.clustered_shadows = opts.clustered_shadows;
        settings.set_stage(STAGE_CSM, opts.shadows);
        let mut pipeline =
            LightingPipeline::new(&device, &queue, format, width, height, opts.shadow_size);
        pipeline.reserve_dag_leaves = true;
        pipeline.renderer.occlusion = opts.occlusion.then(|| Occlusion::new(&device));
        let hud = Hud::new(&device, format);
        let world = build_world_with(
            opts.scale,
            opts.lights,
            opts.clustered.then_some(opts.cluster_triangles),
        )?;
        let dt_bridge = devtools::GardenDevtools::start(opts.port, opts.headless);
        let paused = opts.frozen;
        let mut view = RenderList::new();
        view.table.force_rebuild = !opts.retained_table;

        Ok(Self {
            opts,
            device,
            queue,
            pipeline,
            extractor: SceneLightingExtractor::new(),
            hud,
            world,
            view,
            settings,
            frames: FrameTimes::default(),
            cam_pos: world::START,
            yaw: 0.,
            pitch: -0.04,
            paused,
            keys: [false; 10],
            altitude: 0.,
            destination: None,
            last: None,
            time: Time::default(),
            present_label: "Headless".into(),
            status: String::with_capacity(512),
            dt_bridge,
        })
    }

    pub fn rebuild_world(&mut self, scale: usize, lights: usize) -> Result<()> {
        self.opts.scale = scale.min(PRESETS.len() - 1);
        self.opts.lights = lights.clamp(1, 4096);
        self.world = build_world_with(
            self.opts.scale,
            self.opts.lights,
            self.opts.clustered.then_some(self.opts.cluster_triangles),
        )?;
        self.extractor.invalidate_static_shadows();
        Ok(())
    }

    pub fn toggle_geometry(&mut self) -> Result<()> {
        let on = !self.world.virtualized;
        self.opts.clustered = on;
        if on && self.world.dag_groups == 0 {
            return self.rebuild_world(self.opts.scale, self.opts.lights);
        }
        for plot in &self.world.plots {
            let stems = plot
                .plants
                .iter()
                .take_while(|p| p.sway > 0.)
                .map(|p| p.parts[0]);
            for id in [plot.tile, plot.rock].into_iter().chain(stems) {
                if let Some(mesh) = self.world.scene.get_mut::<Mesh>(id) {
                    mesh.use_clusters = on;
                }
            }
        }
        self.world.virtualized = on;
        self.extractor.invalidate_static_shadows();
        Ok(())
    }

    pub fn set_occlusion(&mut self, on: bool) {
        self.pipeline.renderer.occlusion = on.then(|| Occlusion::new(&self.device));
    }

    pub fn set_retained_table(&mut self, retained: bool) {
        self.view.table.force_rebuild = !retained;
    }

    pub fn turn(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx;
        self.pitch = (self.pitch - dy).clamp(-1.48, 1.48);
    }

    /// Intersect the centre ray with the same height field used for landing.
    pub fn walk_to_sight(&mut self) {
        self.destination = None;
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let ray = Vec3::new(-sy * cp, sp, -cy * cp);
        for step in 1..=240 {
            let p = self.cam_pos + ray * (step as f32 * 0.25);
            if p.y <= world::height(p.x, p.z) {
                self.destination = Some(p);
                break;
            }
        }
    }

    pub fn move_camera(&mut self, forward: f32, right: f32, up: f32) {
        let (sy, cy) = self.yaw.sin_cos();
        let fwd = Vec3::new(-sy, 0.0, -cy);
        let rgt = Vec3::new(cy, 0.0, -sy);
        self.cam_pos += fwd * forward + rgt * right + Vec3::Y * up;
        self.cam_pos.y = self
            .cam_pos
            .y
            .max(world::height(self.cam_pos.x, self.cam_pos.z) + world::START.y);
    }

    pub fn rotate_sun(&mut self, delta: f32) {
        self.world.sun_azimuth = (self.world.sun_azimuth + delta).rem_euclid(std::f32::consts::TAU);
        self.world.sun = sun_from_angles(self.world.sun_azimuth, self.world.sun_elevation);
        world::place_sun(
            &mut self.world.scene,
            self.world.sun_object,
            &self.world.sun,
        );
    }

    pub fn update_camera(&mut self) -> Result<()> {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        let look = Vec3::new(-sy * cp, sp, -cy * cp);
        let tr = self.world.scene.transform_mut(self.world.camera)?;
        tr.position = self.cam_pos;
        tr.look_at(self.cam_pos + look, Vec3::Y);
        Ok(())
    }

    pub fn draw(&mut self, target: &w::TextureView, width: u32, height: u32) -> Result<f64> {
        #[cfg(feature = "audit-alloc")]
        let _alloc_frame = alloc_counter::Frame::begin();
        #[cfg(feature = "audit-alloc")]
        let _p21 = vela::audit_probe::span(21);
        #[cfg(feature = "audit-alloc")]
        let _p20 = vela::audit_probe::span(20);
        let now = Instant::now();
        let wall = self.last.map_or(Duration::ZERO, |t| now.duration_since(t));
        self.last = Some(now);
        self.frames.record(wall);
        self.time.frame += 1;
        self.time.delta = wall;
        self.time.elapsed += wall;

        let (step_once, edited) = self
            .dt_bridge
            .poll_command(&mut self.world.scene, &mut self.paused);
        if let Some(id) = edited {
            if id == self.world.camera
                && let Ok(tr) = self.world.scene.transform(id)
            {
                self.cam_pos = tr.position;
                let fwd = (tr.rotation * Vec3::NEG_Z).normalize_or(Vec3::NEG_Z);
                self.pitch = fwd.y.clamp(-0.99, 0.99).asin();
                self.yaw = (-fwd.x).atan2(-fwd.z);
            }
            if self
                .world
                .scene
                .get::<Mesh>(id)
                .is_some_and(|m| m.static_caster)
            {
                self.extractor.invalidate_static_shadows();
            }
        }

        let dt = if step_once {
            1.0 / 60.0
        } else if self.paused {
            0.0
        } else {
            wall.as_secs_f32().clamp(0.0, 0.05)
        };
        let seconds = wall.as_secs_f32().min(0.1);
        let k = self.keys.map(|b| if b { 1.0_f32 } else { 0. });
        self.yaw += (k[5] - k[6]) * seconds * 1.65;
        self.pitch = (self.pitch + (k[7] - k[8]) * seconds * 1.3).clamp(-1.48, 1.48);
        if !self.opts.headless {
            let speed = seconds * (5. + k[9] * 12.);
            self.altitude = (self.altitude + seconds * (k[4] * 14. - 7.)).clamp(0., 36.);
            if self.keys[..5].contains(&true) {
                self.destination = None;
            }
            if let Some(target) = self.destination {
                let mut delta = target - self.cam_pos;
                delta.y = 0.;
                let distance = delta.length();
                if distance <= speed {
                    self.cam_pos += delta;
                    self.destination = None;
                } else {
                    self.cam_pos += delta * (speed / distance);
                }
            } else {
                let forward = k[0] - k[1];
                let right = k[3] - k[2];
                let stride = speed / (forward * forward + right * right).max(1.).sqrt();
                self.move_camera(forward * stride, right * stride, 0.);
            }
            self.cam_pos.y =
                world::height(self.cam_pos.x, self.cam_pos.z) + world::START.y + self.altitude;
        }
        if world::stream(&mut self.world, self.cam_pos)? {
            self.extractor.invalidate_static_shadows();
        }
        if dt > 0.0 {
            self.time.tick += 1;
            step_world(&mut self.world, dt, self.opts.sun_move);
        }
        self.update_camera()?;
        #[cfg(feature = "audit-alloc")]
        drop(_p20);

        let cpu_start = Instant::now();
        #[cfg(feature = "audit-alloc")]
        let _p0 = vela::audit_probe::span(0);
        self.world.scene.update_world();
        #[cfg(feature = "audit-alloc")]
        drop(_p0);
        #[cfg(feature = "audit-alloc")]
        let _p1 = vela::audit_probe::span(1);
        let scene_light = Light::from_scene(&self.world.scene);
        let sun_radius = DirectionalLight::primary_from_scene(&self.world.scene)
            .map_or(self.world.sun.source_radius, |(_, d)| d.source_radius);
        self.world.sun = vela::lighting::sun_from_light(scene_light, sun_radius);
        #[cfg(feature = "audit-alloc")]
        drop(_p1);
        self.view.gpu_clusters = self.pipeline.supports_gpu_cull();
        self.view.cluster_group =
            if !self.view.gpu_clusters && self.pipeline.renderer.occlusion.is_some() {
                vela::clusters::OCCLUSION_GROUP
            } else {
                0
            };
        #[cfg(feature = "audit-alloc")]
        let _p2 = vela::audit_probe::span(2);
        self.view
            .extract(&self.world.scene, self.world.camera, width, height)?;
        #[cfg(feature = "audit-alloc")]
        drop(_p2);
        #[cfg(feature = "audit-alloc")]
        let _p3 = vela::audit_probe::span(3);
        self.pipeline.sync_shadow_cache(&mut self.extractor);
        #[cfg(feature = "audit-alloc")]
        drop(_p3);
        #[cfg(feature = "audit-alloc")]
        let _p4 = vela::audit_probe::span(4);
        self.extractor.extract(
            &self.world.scene,
            &self.view,
            self.world.sun,
            &self.settings,
            width,
            height,
        );
        #[cfg(feature = "audit-alloc")]
        drop(_p4);
        #[cfg(feature = "audit-alloc")]
        let _p8 = vela::audit_probe::span(8);
        self.pipeline.prepare(
            &self.queue,
            &self.view,
            &mut self.extractor,
            self.world.sun,
            self.settings,
            [width, height],
        )?;
        #[cfg(feature = "audit-alloc")]
        drop(_p8);
        let extract_ms = cpu_start.elapsed().as_secs_f64() * 1000.0;
        #[cfg(feature = "audit-alloc")]
        if alloc_counter::FRAME.load(std::sync::atomic::Ordering::Relaxed)
            == alloc_counter::config().skip + 1
        {
            let x = &self.extractor;
            for c in 0..4 {
                eprintln!(
                    "CASCADE {c}: static rows {} tris {} | movable rows {} tris {} batches {} partial {} | combined rows {} tris {}",
                    x.static_lists[c].rows.len(),
                    x.static_lists[c].triangles,
                    x.movable_lists[c].rows.len(),
                    x.movable_lists[c].triangles,
                    x.movable_lists[c].batches.len(),
                    x.movable_lists[c].partial.len(),
                    x.combined_lists[c].rows.len(),
                    x.combined_lists[c].triangles,
                );
            }
            eprintln!("PLAN {:?}", x.cache_plan);
            for c in [2usize, 3] {
                let l = &x.movable_lists[c];
                let (mut whole_tris, mut clustered_tris) = (0u64, 0u64);
                for b in &l.batches {
                    let n = (b.instances.end - b.instances.start) as u64;
                    let t = (b.geometry.indices().len() / 3) as u64;
                    let cl = u64::from(b.clustered);
                    whole_tris += (n - cl) * t;
                    clustered_tris += cl * t;
                }
                eprintln!(
                    "CASCADE {c} movable: whole tris {whole_tris}, clustered(full-res) tris {clustered_tris}"
                );
                for b in l.batches.iter().take(60) {
                    let n = b.instances.end - b.instances.start;
                    eprintln!(
                        "    batch key {:x} tris {} instances {} clustered {} has_clusters {} dag {}",
                        b.geometry.key(),
                        b.geometry.indices().len() / 3,
                        n,
                        b.clustered,
                        b.geometry.clusters().is_some(),
                        b.geometry.dag().is_some(),
                    );
                }
            }
            let meshes = self.world.scene.components.get::<vela::geometry::Mesh>();
            if let Some(m) = meshes {
                let (mut mov, mut mov_lod, mut mov_cl) = (0usize, 0usize, 0usize);
                for mesh in &m.values {
                    if !mesh.static_caster && mesh.cast_shadows {
                        mov += 1;
                        mov_lod += usize::from(mesh.has_lod());
                        mov_cl +=
                            usize::from(mesh.use_clusters && mesh.geometry().clusters().is_some());
                    }
                }
                eprintln!("MOVABLE casters {mov}: with LOD levels {mov_lod}, clustered {mov_cl}");
            }
        }

        #[cfg(feature = "audit-alloc")]
        let _p15 = vela::audit_probe::span(15);
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.pipeline.encode(
            &mut encoder,
            target,
            &mut self.extractor,
            self.world.scene.background,
        );

        #[cfg(feature = "audit-alloc")]
        drop(_p15);
        #[cfg(feature = "audit-alloc")]
        let _p16 = vela::audit_probe::span(16);
        if self.opts.hud {
            self.build_hud(width, height, extract_ms);
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("vela garden hud"),
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations {
                        load: w::LoadOp::Load,
                        store: w::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                    view: self.pipeline.depth_view(),
                    depth_ops: Some(w::Operations {
                        load: w::LoadOp::Load,
                        store: w::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            self.hud.draw(&self.device, &self.queue, &mut pass);
        }
        #[cfg(feature = "audit-alloc")]
        drop(_p16);
        #[cfg(feature = "audit-alloc")]
        let _p17 = vela::audit_probe::span(17);
        let command_buffer = encoder.finish();
        #[cfg(feature = "audit-alloc")]
        drop(_p17);
        #[cfg(feature = "audit-alloc")]
        let _p18 = vela::audit_probe::span(18);
        self.queue.submit([command_buffer]);
        #[cfg(feature = "audit-alloc")]
        drop(_p18);
        #[cfg(feature = "audit-alloc")]
        let _p19 = vela::audit_probe::span(19);

        self.format_status(extract_ms);
        self.dt_bridge.publish(
            self.paused,
            &devtools::GardenSnapshot {
                world: &self.world,
                time: self.time,
                view: &self.view,
                settings: &self.settings,
                telemetry: &self.extractor.telemetry,
                wall_ms: wall.as_secs_f64() * 1000.0,
                extract_ms,
            },
        );
        Ok(extract_ms)
    }

    pub fn format_status(&mut self, extract_ms: f64) {
        let sum = self.frames.summary();
        let st = self.view.stats();
        let t = self.extractor.telemetry;
        let tm = t.timings;
        self.status.clear();
        let _ = write!(
            self.status,
            "Garden [{}] {:5.1} FPS | wall {:4.2}ms | cpu {:4.2}ms | gpu {} | vis {}/{} cull {} sync {} upload {}B cpu tris {} | lights {}/{} | cache {}/{} | shd/pre/grd/ao/cnt/lit/ton {}/{}/{}/{}/{}/{}/{}",
            PRESETS[self.world.preset_index].name,
            sum.fps,
            sum.mean_ms,
            extract_ms,
            fmt_ms(tm.total_ms()),
            self.view.instances().len(),
            st.considered,
            vela::simd::level().name(),
            st.refreshed,
            self.pipeline.uploaded_bytes,
            st.triangles,
            t.visible_local_lights,
            self.world.stats.local_lights,
            t.cache_hits_frame,
            t.active_cascades,
            fmt_ms(tm.shadows_ms),
            fmt_ms(tm.prepass_ms),
            fmt_ms(tm.light_grid_ms),
            fmt_ms(tm.gtao_ms),
            fmt_ms(tm.contact_ms),
            fmt_ms(tm.lighting_ms),
            fmt_ms(tm.tonemap_ms),
        );
        let mut status = std::mem::take(&mut self.status);
        status.push_str(" | ");
        self.geometry_status(&mut status);
        self.status = status;
    }

    pub fn geometry_status(&self, out: &mut String) {
        let t = self.extractor.telemetry.occlusion;
        let mode = if !self.world.virtualized {
            "WHOLE"
        } else if self.view.gpu_clusters {
            "GPU DAG"
        } else {
            "CPU clusters"
        };
        let hiz = self.view.gpu_clusters
            && self.pipeline.renderer.occlusion.is_some()
            && self.settings.stage_enabled(STAGE_HDR);
        let _ = write!(
            out,
            "{} | {} LODs | {} asset groups | {} view tiles | Hi-Z {} | skipped {}/{}",
            mode,
            self.world.dag_levels,
            self.world.dag_groups,
            self.pipeline.color.total_dag_tiles,
            if hiz { "ON" } else { "OFF" },
            t.skipped,
            t.candidates
        );
    }

    pub fn build_hud(&mut self, width: u32, height: u32, extract_ms: f64) {
        self.hud.begin(width, height);
        let sum = self.frames.summary();
        let st = self.view.stats();
        let t = self.extractor.telemetry;
        let tm = t.timings;
        let on = |flag: u32, tag: &str| -> String {
            if self.settings.stage_enabled(flag) {
                format!("[{tag}:ON]")
            } else {
                format!("[{tag}:off]")
            }
        };
        let line1 = format!(
            "VELA GARDEN ({})  {:5.1} FPS  mean {:4.2}ms  p95 {:4.2}ms  GPU {}  CPU {:4.2}ms",
            PRESETS[self.world.preset_index].name,
            sum.fps,
            sum.mean_ms,
            sum.p95_ms,
            fmt_ms(tm.total_ms()),
            extract_ms,
        );
        let line2 = format!(
            "MESHES {}/{}  CULL {} sync {} up {}K  CPU TRIS {}  SHD {}s/{}m  CACHE {}/{}  LIGHTS {}/{}",
            self.view.instances().len(),
            st.considered,
            vela::simd::level().name(),
            st.refreshed,
            self.pipeline.uploaded_bytes / 1024,
            st.triangles,
            t.static_shadow_instances,
            t.movable_shadow_instances,
            t.cache_hits_frame,
            t.active_cascades,
            t.visible_local_lights,
            self.world.stats.local_lights,
        );
        let line3 = format!(
            "PASS MS  Shd:{}  Pre:{}  Grid:{}  GTAO:{}  Cnt:{}  Lit:{}  Tone:{}",
            fmt_ms(tm.shadows_ms),
            fmt_ms(tm.prepass_ms),
            fmt_ms(tm.light_grid_ms),
            fmt_ms(tm.gtao_ms),
            fmt_ms(tm.contact_ms),
            fmt_ms(tm.lighting_ms),
            fmt_ms(tm.tonemap_ms),
        );
        let line4 = format!(
            "{} {} {} {} {} {}  VIEW: {}",
            on(STAGE_CSM, "1:CSM"),
            on(STAGE_SHADOW_CACHE, "2:CACHE"),
            on(STAGE_HDR, "3:HDR"),
            on(STAGE_GTAO, "4:GTAO"),
            on(STAGE_CONTACT_SHADOWS, "5:CNT"),
            on(STAGE_CLUSTERED_LIGHTS, "6:F+"),
            self.settings.debug_view.label(),
        );
        let line5 = "C geometry | G clusters | O Hi-Z | M lighting | T sun orbit | Q/E sun | WASD move | Space fly | H HUD";
        let mut geometry = String::with_capacity(128);
        self.geometry_status(&mut geometry);
        let max_px = [
            (1.25_f32, line1.as_str()),
            (1.2, line2.as_str()),
            (1.2, line3.as_str()),
            (1.15, line4.as_str()),
            (1.1, line5),
            (1.1, geometry.as_str()),
        ]
        .into_iter()
        .map(|(scale, text)| text.chars().count() as f32 * scale * 8.0)
        .fold(0.0_f32, f32::max);
        let box_w = (max_px + 20.0).min(width.saturating_sub(24) as f32);
        self.hud.rect([12.0, 12.0, box_w, 140.0], [8, 12, 22, 200]);
        self.hud
            .text([22.0, 22.0], 1.25, [245, 250, 255, 255], &line1);
        self.hud
            .text([22.0, 42.0], 1.2, [190, 225, 255, 255], &line2);
        self.hud
            .text([22.0, 62.0], 1.2, [155, 245, 195, 255], &line3);
        self.hud
            .text([22.0, 82.0], 1.15, [255, 220, 145, 255], &line4);
        self.hud
            .text([22.0, 102.0], 1.1, [140, 234, 237, 255], &geometry);
        self.hud
            .text([22.0, 122.0], 1.1, [175, 190, 215, 255], line5);
    }
}

pub fn fmt_ms(v: Option<f64>) -> String {
    match v {
        Some(ms) => format!("{ms:.2}ms"),
        None => "--".into(),
    }
}

pub fn run_headless(opts: Options) -> Result<()> {
    // Audit PoC: honour WGPU_* env flags (e.g. WGPU_VALIDATION_INDIRECT_CALL=0); identical to
    // `Instance::default()` when no such variable is set.
    let instance = w::Instance::new(w::InstanceDescriptor::new_without_display_handle().with_env());
    let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let info = adapter.get_info();
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let color = {
        let mut demo = GardenDemo::new(opts.clone(), &adapter, format, WIDTH, HEIGHT)?;
        let tex = demo.device.create_texture(&w::TextureDescriptor {
            label: Some("vela garden offscreen"),
            size: w::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format,
            usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let frames = opts.frames.unwrap_or(60).max(8);

        if opts.benchmark || opts.micro {
            bench::run(&mut demo, &info, &view)?;
        } else {
            for _ in 0..frames {
                demo.draw(&view, WIDTH, HEIGHT)?;
                let _ = demo.device.poll(w::PollType::Poll);
            }
            println!("{}", demo.status);
        }

        if let Some(path) = &opts.output {
            demo.draw(&view, WIDTH, HEIGHT)?;
            readback::save(&demo.device, &demo.queue, &tex, path)?;
        }
        tex
    };
    drop(color);
    Ok(())
}

pub fn run_software(opts: Options) -> Result<()> {
    let mut world = build_world_with(0, opts.lights.min(256), None)?;
    let mut canvas = Canvas::new(640, 360)?;
    world.scene.background = CLEAR;
    canvas.render(&mut world.scene, world.camera)?;
    let path = opts.output.as_deref().unwrap_or("garden_cpu.ppm");
    canvas.write_ppm(std::fs::File::create(path)?)?;
    println!(
        "wrote {path} ({} visible meshes)",
        canvas.list.instances().len()
    );
    Ok(())
}

fn main() -> Result<()> {
    let opts = parse_args()?;
    if opts.software {
        return run_software(opts);
    }
    if opts.headless {
        return run_headless(opts);
    }
    window::run(opts)
}
