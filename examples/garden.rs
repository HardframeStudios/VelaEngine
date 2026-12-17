//! cargo run --release --example garden
//! cargo run --release --example garden -- --headless --benchmark --frames 120 --output /tmp/garden.ppm
//! Endless woodland. Hold Space to ascend, release to land. P pauses the wind.
//! Add `--features showcase` for baked skylight and mapped surfaces.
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
#[cfg(any(
    feature = "ibl",
    all(feature = "textured-geometry", feature = "texture-rgba8")
))]
#[path = "shared/outdoors.rs"]
pub mod outdoors;
#[path = "atom_sim/readback.rs"]
pub mod readback;
#[path = "garden_sim/report.rs"]
pub mod report;
#[path = "garden_sim/shader_bench.rs"]
pub mod shader_bench;
#[path = "garden_sim/trail.rs"]
pub mod trail;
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
        FogSettings, GodRayConfig, LightingPipeline, LightingSettings, PhaseModel,
        STAGE_CLUSTERED_LIGHTS, STAGE_CONTACT_SHADOWS, STAGE_CSM, STAGE_GOD_RAYS, STAGE_GTAO,
        STAGE_HDR, STAGE_HEIGHT_FOG, STAGE_SHADOW_CACHE, SceneLightingExtractor, gpu::Occlusion,
    },
    prelude::*,
};
use world::{GardenWorld, PRESETS, build_world_with, step_world, sun_from_angles};

pub const DEFAULT_SIZE: [u32; 2] = [1280, 720];
#[path = "shared/frame_size.rs"]
pub mod frame_size;
pub fn frame_width() -> u32 {
    frame_size::size(DEFAULT_SIZE)[0]
}
pub fn frame_height() -> u32 {
    frame_size::size(DEFAULT_SIZE)[1]
}
pub const ATMOSPHERE: u32 = STAGE_GOD_RAYS | STAGE_HEIGHT_FOG;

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
    /// Per-frame DAG refinement budget. Zero selects eager upload for A/B runs.
    pub stream_budget_kb: u64,
    pub lod_fade: f32,
    pub stream_cap_mb: u64,
    pub clustered_shadows: bool,
    pub receiver_culling: bool,
    pub shadows: bool,
    pub edge_aa: bool,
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
    pub camera_move: bool,
    pub altitude: f32,
    pub frames: Option<u32>,
    pub output: Option<String>,
    pub json: Option<String>,
    pub compare: Option<String>,
    pub port: Option<u16>,
    pub shader_mode: shader_bench::ShaderMode,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            scale: 2,
            lights: if cfg!(feature = "showcase") { 512 } else { 0 },
            cascades: 4,
            shadow_size: 2048,
            warmup: 30,
            clustered: true,
            show_clusters: false,
            cluster_triangles: vela::clusters::CLUSTER_TRIANGLES,
            stream_budget_kb: 4096,
            lod_fade: vela::view::lod::DEFAULT_FADE,
            stream_cap_mb: 96,
            clustered_shadows: true,
            receiver_culling: true,
            shadows: true,
            edge_aa: true,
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
            camera_move: false,
            altitude: 0.,
            frames: None,
            output: None,
            json: None,
            compare: None,
            port: None,
            shader_mode: shader_bench::ShaderMode::Lighting,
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
                    .clamp(0, 4096)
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
            "--lod-fade" => {
                o.lod_fade = it.next().context("--lod-fade requires 0..0.5")?.parse()?;
                anyhow::ensure!(
                    (0.0..=0.5).contains(&o.lod_fade),
                    "--lod-fade requires 0..0.5"
                );
            }
            "--stream-budget-kb" => {
                o.stream_budget_kb = it
                    .next()
                    .context("--stream-budget-kb requires KiB")?
                    .parse()?;
            }
            "--stream-cap-mb" => {
                o.stream_cap_mb = it
                    .next()
                    .context("--stream-cap-mb requires MiB")?
                    .parse::<u64>()?
                    .max(1);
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
            "--no-receiver-culling" => o.receiver_culling = false,
            "--shadows" => o.shadows = true,
            "--no-shadows" => o.shadows = false,
            "--no-aa" => o.edge_aa = false,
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
            "--camera-move" => o.camera_move = true,
            "--altitude" => {
                o.altitude = it.next().context("--altitude requires metres")?.parse()?;
                anyhow::ensure!(
                    (0.0..=36.0).contains(&o.altitude),
                    "--altitude requires 0..36"
                );
            }
            "--shader-mode" => {
                let raw = it
                    .next()
                    .context("--shader-mode requires lighting|glsl|tsl")?;
                o.shader_mode = shader_bench::ShaderMode::parse(&raw)?;
            }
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
    pub detailed_hud: bool,
    pub hud_summary: String,
    pub keys: [bool; 10],
    pub altitude: f32,
    pub destination: Option<Vec3>,
    pub last: Option<Instant>,
    pub time: Time,
    pub present_label: String,
    pub status: String,
    pub dt_bridge: devtools::GardenDevtools,
    pub shader_lab: Option<shader_bench::GardenShaderLab>,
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
        vela::audit::mark("start:device");
        let mut settings = LightingSettings {
            surface_grain: 0.94,
            fog: FogSettings {
                inscatter_color: Vec3::new(0.118, 0.152, 0.179),
                sky_max_distance: world::HORIZON,
                sky_fade_start: world::HORIZON * 0.6,
                sun_angular_radius: 0.021,
                sky_dissolve: 0.,
                sun_inscatter_intensity: 0.045,
                sun_inscatter_start: 15.,
                phase: PhaseModel::HenyeyGreenstein { g: 0.56 },
                ..FogSettings::dual_layer_valley(0.009, 1.4, 0.098, 12.)
            },
            god_rays: GodRayConfig {
                intensity: world::SHAFT_INTENSITY,
                max_distance: 38.,
                steps: 32,
                extinction: 0.02,
                // The distant fireflies light surfaces, not the entire air column.
                local_light_steps: 0,
                depth_sigma: 0.012,
            },
            ..Default::default()
        };
        if opts.show_clusters {
            settings.debug_view = vela::lighting::DebugView::GeometryClusters;
        }
        // At four layers keep the near trail sharp, then cover the grove
        // and outer trees with increasingly coarse, overlapping cuts.
        settings.set_stage(ATMOSPHERE, true);
        settings.hdr.edge_aa = opts.edge_aa;
        settings.csm.max_distance = 108.;
        settings.csm.caster_back_distance = 112.;
        settings.csm.distribution_ratio = 2.25;
        settings.csm.transition_fraction = 0.26;
        // A screen-relative ray becomes several metres long in the canopy.
        // Leave those shadows to the cascades instead of darkening distant leaves.
        settings.contact.world_space_length = true;
        settings.contact.ray_length = 0.25;
        settings.csm.cascade_count = opts.cascades;
        settings.csm.shadow_size = opts.shadow_size;
        settings.csm.receiver_culling = opts.receiver_culling;
        settings.clustered_shadows = opts.clustered_shadows;
        settings.set_stage(STAGE_CSM, opts.shadows);
        let mut pipeline =
            LightingPipeline::new(&device, &queue, format, width, height, opts.shadow_size);
        pipeline.reserve_dag_leaves = true;
        if pipeline.supports_gpu_cull() && opts.stream_budget_kb > 0 {
            vela::gpu::lock_scene(&pipeline.scene_gpu).pool.policy =
                vela::streaming::StreamingPolicy::Budgeted {
                    upload_bytes_per_frame: opts.stream_budget_kb.saturating_mul(1024),
                    max_resident_bytes: opts.stream_cap_mb.saturating_mul(1024 * 1024),
                };
        }
        pipeline.renderer.occlusion = opts.occlusion.then(|| Occlusion::new(&device));
        let hud = Hud::new(&device, format);
        vela::audit::mark("start:pipeline");
        let world = build_world_with(
            opts.scale,
            opts.lights,
            opts.clustered.then_some(opts.cluster_triangles),
        )?;
        vela::audit::mark("start:world");
        #[cfg(feature = "ibl")]
        outdoors::skylight(
            &mut pipeline,
            &queue,
            world.sun.direction,
            world.sun.sky,
            world.sun.ground,
        )?;
        #[cfg(all(feature = "textured-geometry", feature = "texture-rgba8"))]
        outdoors::relief::install(&mut pipeline, &queue, 512, |u, v| {
            use outdoors::relief::{Sample, noise};
            let grain = noise(u, v, 197);
            let moss = ((noise(u, v, 7) + 0.32 * noise(u, v, 45) + 0.21 * grain - 0.81) * 5.)
                .clamp(0., 1.);
            Sample {
                color: Vec3::new(1., 0.89, 0.76).lerp(Vec3::new(0.28, 0.98, 0.39), moss)
                    * (0.64 + grain * 0.36),
                height: grain * 1.15 + moss * 0.57,
                roughness: 0.61 + 0.37 * moss,
            }
        })?;
        let dt_bridge = devtools::GardenDevtools::start(opts.port, opts.headless);
        let paused = opts.frozen;
        let altitude = opts.altitude;
        let mut view = RenderList::new();
        view.lod_fade = opts.lod_fade;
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
            cam_pos: world::START + Vec3::Y * altitude,
            yaw: 0.,
            pitch: world::flight_pitch(altitude),
            paused,
            detailed_hud: false,
            hud_summary: String::with_capacity(128),
            keys: [false; 10],
            altitude,
            destination: None,
            last: None,
            time: Time::default(),
            present_label: "Headless".into(),
            status: String::with_capacity(512),
            dt_bridge,
            shader_lab: None,
        })
    }

    pub fn rebuild_world(&mut self, scale: usize, lights: usize) -> Result<()> {
        self.opts.scale = scale.min(PRESETS.len() - 1);
        self.opts.lights = lights.clamp(0, 4096);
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
        if let Some(meshes) = self.world.scene.components.get_mut::<Mesh>() {
            for mesh in &mut meshes.values {
                if mesh.geometry.clusters().is_some() {
                    mesh.use_clusters = on;
                }
            }
            meshes.epoch = meshes.epoch.wrapping_add(1);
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
        } else if vela::audit::mode().on {
            1.0 / 60.0
        } else {
            wall.as_secs_f32().clamp(0.0, 0.05)
        };
        let seconds = wall.as_secs_f32().min(0.1);
        let k = self.keys.map(|b| if b { 1.0_f32 } else { 0. });
        self.yaw += (k[5] - k[6]) * seconds * 1.65;
        self.pitch = (self.pitch + (k[7] - k[8]) * seconds * 1.3).clamp(-1.48, 1.48);
        if self.opts.camera_move {
            // Fixed 60 Hz replay for comparable camera-only and wind runs.
            let t = (self.time.frame - 1) as f32 / 60.;
            self.cam_pos.x = 2. * (1. - (t * 1.25).cos());
            self.cam_pos.z = -12. * t;
            self.cam_pos.y =
                world::height(self.cam_pos.x, self.cam_pos.z) + world::START.y + self.altitude;
            self.yaw = 0.9 * (1.7 * t).sin();
            self.pitch = world::flight_pitch(self.altitude) + 0.15 * (t * 1.1).sin();
        } else if !self.opts.headless {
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
        // The shaft pass integrates homogeneous mist. Above the canopy the
        // analytical atmosphere takes over as the observer leaves that layer.
        self.settings.god_rays.intensity =
            world::SHAFT_INTENSITY * (-0.125 * (self.cam_pos.y - 2.).max(0.)).exp();

        let cpu_start = Instant::now();
        vela::audit::mark("cpu:sim");
        self.world.scene.update_world();
        let scene_light = Light::from_scene(&self.world.scene);
        let sun_radius = DirectionalLight::primary_from_scene(&self.world.scene)
            .map_or(self.world.sun.source_radius, |(_, d)| d.source_radius);
        self.world.sun = vela::lighting::sun_from_light(scene_light, sun_radius);
        if self.opts.shader_mode != shader_bench::ShaderMode::Lighting {
            let extract_ms =
                shader_bench::draw_shader_mode(self, target, width, height, cpu_start)?;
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
            return Ok(extract_ms);
        }
        #[cfg(feature = "ibl")]
        self.pipeline.renderer.environment.set_orientation(
            &self.queue,
            world::SUN_AZIMUTH - self.world.sun_azimuth,
            1.,
        );
        self.view.gpu_clusters = self.pipeline.supports_gpu_cull();
        self.view.skip_cpu_instances = true;
        self.view.cluster_group =
            if !self.view.gpu_clusters && self.pipeline.renderer.occlusion.is_some() {
                vela::clusters::OCCLUSION_GROUP
            } else {
                0
            };
        self.view
            .extract(&self.world.scene, self.world.camera, width, height)?;
        vela::audit::mark("cpu:view");
        self.pipeline.sync_shadow_cache(&mut self.extractor);
        self.extractor.extract(
            &self.world.scene,
            &self.view,
            self.world.sun,
            &self.settings,
            width,
            height,
        );
        vela::audit::mark("cpu:light");
        self.pipeline.prepare(
            &self.queue,
            &self.view,
            &mut self.extractor,
            self.world.sun,
            self.settings,
            [width, height],
        )?;
        let extract_ms = cpu_start.elapsed().as_secs_f64() * 1000.0;
        vela::audit::mark("cpu:prepare");

        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.pipeline.encode(
            &mut encoder,
            target,
            &mut self.extractor,
            self.world.scene.background,
        );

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
                ..Default::default()
            });
            self.hud
                .draw_without_depth(&self.device, &self.queue, &mut pass);
        }
        vela::audit::mark("cpu:record");
        let commands = encoder.finish();
        vela::audit::mark("wgpu:finish");
        self.queue.submit([commands]);
        vela::audit::mark("wgpu:submit");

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
            "Garden [{}] {:5.1} FPS | wall {:4.2}ms | cpu {:4.2}ms | gpu {} | vis {}/{} cull {} sync {} upload {}B cpu tris {} | lights {}/{} | cache {}/{} | shd/pre/grd/ao/cnt/rays/lit/aa {}/{}/{}/{}/{}/{}/{}/{}",
            PRESETS[self.world.preset_index].name,
            sum.fps,
            sum.mean_ms,
            extract_ms,
            fmt_ms(tm.total_ms()),
            st.considered - st.culled,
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
            fmt_ms(tm.god_rays_ms),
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
        let pages = vela::gpu::lock_scene(&self.pipeline.scene_gpu)
            .pool
            .streamer
            .latest_stats;
        let _ = write!(
            out,
            "{} | {} crown LODs | {}/{} groups +{}KiB -{}pg | {} fading | Hi-Z {} {}/{}",
            mode,
            self.world.crown_levels(&self.view),
            pages.resident_groups,
            pages.total_groups,
            pages.uploaded_bytes_frame / 1024,
            pages.evicted_groups_frame,
            self.view.stats().fading,
            if hiz { "ON" } else { "OFF" },
            t.skipped,
            t.candidates
        );
        if let Some(set) = &self.extractor.cascades {
            let fading: u32 = self.extractor.static_lists[..set.count]
                .iter()
                .chain(&self.extractor.movable_lists[..set.count])
                .chain(&self.extractor.combined_lists[..set.count])
                .map(|list| list.fading)
                .sum();
            let updated = self.pipeline.movable_update_mask.count_ones();
            let _ = write!(
                out,
                " | {fading} sh.fade {updated}/{} upd | CSM m:",
                set.count
            );
            for slice in &set.slices[..set.count] {
                let _ = write!(out, " {:.0}", slice.raw_far);
            }
        }
    }

    pub fn build_hud(&mut self, width: u32, height: u32, extract_ms: f64) {
        self.hud.begin(width, height);
        let sum = self.frames.summary();
        let st = self.view.stats();
        let t = self.extractor.telemetry;
        let tm = t.timings;
        if !self.detailed_hud {
            self.hud_summary.clear();
            let _ = write!(
                self.hud_summary,
                "GARDEN  /  {}    {:.0} FPS    GPU {}    {} crown LODs    {} visible    I stats   H hide",
                PRESETS[self.world.preset_index].name,
                sum.fps,
                fmt_ms(tm.total_ms()),
                self.world.crown_levels(&self.view),
                st.considered - st.culled,
            );
            let text_width = self.hud_summary.len() as f32 * 8.;
            let scale = (width.saturating_sub(52) as f32 / text_width).min(1.25);
            self.hud
                .rect([14., 14., text_width * scale + 24., 30.], [15, 19, 17, 174]);
            self.hud
                .text([26., 24.], scale, [255, 239, 205, 255], &self.hud_summary);
            return;
        }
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
            st.considered - st.culled,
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
            "PASS MS  Shd:{}  Geo:{}  Grid:{}  GTAO:{}  Cnt:{}  Rays:{}  Lit:{}  AA:{}",
            fmt_ms(tm.shadows_ms),
            fmt_ms(bench::geometry_ms(&tm)),
            fmt_ms(tm.light_grid_ms),
            fmt_ms(tm.gtao_ms),
            fmt_ms(tm.contact_ms),
            fmt_ms(tm.god_rays_ms),
            fmt_ms(tm.lighting_ms),
            fmt_ms(tm.tonemap_ms),
        );
        let line4 = format!(
            "{} {} {} {} {} {} {} 8:AA:{}  VIEW: {}",
            on(STAGE_CSM, "1:CSM"),
            on(STAGE_SHADOW_CACHE, "2:CACHE"),
            on(STAGE_HDR, "3:HDR"),
            on(STAGE_GTAO, "4:GTAO"),
            on(STAGE_CONTACT_SHADOWS, "5:CNT"),
            on(STAGE_CLUSTERED_LIGHTS, "6:F+"),
            on(STAGE_GOD_RAYS, "7:RAYS"),
            if self.settings.hdr.edge_aa {
                "ON"
            } else {
                "OFF"
            },
            self.settings.debug_view.label(),
        );
        let line5 = "C geometry | G clusters | O Hi-Z | M shader | Tab view | T sun orbit | Q/E sun | WASD move | H HUD";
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
    let instance = w::Instance::new(vela::gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let info = adapter.get_info();
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let color = {
        let mut demo = GardenDemo::new(
            opts.clone(),
            &adapter,
            format,
            frame_width(),
            frame_height(),
        )?;
        let tex = demo.device.create_texture(&w::TextureDescriptor {
            label: Some("vela garden offscreen"),
            size: w::Extent3d {
                width: frame_width(),
                height: frame_height(),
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
                demo.draw(&view, frame_width(), frame_height())?;
                vela::audit::mark("cpu:after");
                vela::audit::pace(&demo.device, &demo.queue)?;
                vela::audit::mark("wait");
            }
            vela::audit::report(60);
            println!("{}", demo.status);
        }

        if let Some(path) = &opts.output {
            demo.draw(&view, frame_width(), frame_height())?;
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
    vela::audit::mark("start:main");
    let mut opts = parse_args()?;
    opts.camera_move |= vela::audit::mode().moving;
    if opts.software {
        return run_software(opts);
    }
    if opts.headless {
        return run_headless(opts);
    }
    window::run(opts)
}
