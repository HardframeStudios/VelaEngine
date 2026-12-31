//! cargo run --release --example garden
//! cargo run --release --example garden -- --headless --benchmark --frames 120 --output /tmp/garden.ppm
//! Endless woodland. Hold Space to ascend, release to land. P pauses the wind.
//! Start on the trail with live NPU weather; `--no-npu` restores the stock overlook.
//! `--position -1 -36 --altitude 0` starts by the stream. For the animated
//! weather and light transport preset run `cargo river` or `cargo river --target npu`.
//! `--maximized --render-height 900` caps the 3D view but not the HUD.
//! `--render-height auto` follows GPU timings (default for neural lighting windows).
//! `--render-height native` fixes full resolution. Z toggles the cap/auto vs native.
//! Add `--features showcase` for baked skylight and mapped surfaces.
//! `--features neural-outdoors` adds `--canopy FILE` and `--clouds FILE` (N).
//! `cargo npu sci --model MODEL.onnx` runs a supplied FP16 SCI graph (L).
//! `cargo run --release --example garden -- --froxels auto`
//! runs built-in volumetric lighting from the scene (N toggles native/ONNX).
//! `cargo npu garden` runs world-space weather (N).
//! Add `--transport` to pre-integrate lighting and mist instead of GPU shafts.
//! `--replace-gtao` trades screen-space AO for the starting grove's map
//! or the ambient visibility layers of `cargo npu garden --transport --replace-gtao`;
//! `--no-gtao` disables the screen-space pass independently of the map.
#[path = "garden_sim/bedrock.rs"]
pub mod bedrock;
#[path = "garden_sim/bench.rs"]
pub mod bench;
#[path = "garden_sim/budget.rs"]
pub mod budget;
#[path = "garden_sim/devtools.rs"]
pub mod devtools;
#[cfg(feature = "neural-outdoors")]
#[path = "garden_sim/exposure.rs"]
pub mod exposure;
#[path = "shared/feedback.rs"]
pub mod feedback;
#[path = "garden_sim/flora.rs"]
pub mod flora;
#[path = "garden_sim/headless.rs"]
pub mod headless;
pub use headless::{run_headless, run_software};
#[path = "garden_sim/horizon.rs"]
pub mod horizon;
#[path = "garden_sim/hud.rs"]
pub mod hud;
#[cfg(feature = "npu")]
#[path = "shared/neural_lighting.rs"]
pub mod neural_lighting;
#[cfg(feature = "neural-outdoors")]
#[path = "shared/outdoor_fields.rs"]
pub mod outdoor_fields;
#[cfg(any(
    feature = "ibl",
    all(feature = "textured-geometry", feature = "texture-rgba8")
))]
#[path = "shared/outdoors.rs"]
pub mod outdoors;
#[path = "garden_sim/report.rs"]
pub mod report;
#[path = "garden_sim/resolution.rs"]
pub mod resolution;
#[path = "garden_sim/shader_bench.rs"]
pub mod shader_bench;
#[path = "garden_sim/trail.rs"]
pub mod trail;
#[cfg(feature = "neural-outdoors")]
#[path = "shared/weather.rs"]
pub mod weather;
#[path = "garden_sim/window.rs"]
pub mod window;
#[path = "garden_sim/world.rs"]
pub mod world;

use anyhow::Result;
use std::{
    fmt::Write,
    time::{Duration, Instant},
};
use vela::{
    diagnostics::FrameWork,
    gpu::wgpu as w,
    hud::Hud,
    lighting::{
        GodRayConfig, LightingPipeline, LightingSettings, STAGE_CSM, STAGE_GOD_RAYS, STAGE_HDR,
        STAGE_HEIGHT_FOG, SceneLightingExtractor, gpu::Occlusion,
    },
    prelude::*,
};
use world::{GardenWorld, PRESETS, build_world_with, step_world, sun_from_angles};

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;
pub const ATMOSPHERE: u32 = STAGE_GOD_RAYS | STAGE_HEIGHT_FOG;

#[path = "garden_sim/options.rs"]
pub mod options;
pub use options::{Options, parse_args};

pub struct GardenDemo {
    #[cfg(feature = "neural-outdoors")]
    pub weather: Option<weather::Weather>,
    #[cfg(feature = "neural-outdoors")]
    pub exposure: Option<exposure::Effect>,
    pub opts: Options,
    pub device: w::Device,
    pub queue: w::Queue,
    pub pipeline: LightingPipeline,
    pub resolution: resolution::Resolution,
    #[cfg(feature = "neural-outdoors")]
    pub spare_fields: Option<vela::lighting::gpu_surface::SurfaceState>,
    #[cfg(feature = "neural-outdoors")]
    pub spare_ao: Option<u32>,
    pub extractor: SceneLightingExtractor,
    pub hud: Hud,
    pub world: GardenWorld,
    pub view: RenderList,
    pub settings: LightingSettings,
    pub cam_pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub paused: bool,
    pub detailed_hud: bool,
    pub overlay: hud::Overlay,
    pub keys: [bool; 10],
    pub hovering: bool,
    pub altitude: f32,
    pub destination: Option<Vec3>,
    pub last: Option<Instant>,
    pub time: Time,
    pub present_label: String,
    pub status: String,
    pub dt_bridge: vela::devtools::LiveBridge,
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
        let mut settings = LightingSettings {
            surface_grain: 0.94,
            fog: horizon::atmosphere(),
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
        settings.hdr.mip_blur = Some(horizon::BLUR);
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
        settings.csm.lod_scale = 1.5;
        settings.csm.lod_fade_scale = 0.0;
        settings.clustered_shadows = opts.clustered_shadows;
        settings.set_stage(STAGE_CSM, opts.shadows);
        settings.render_method = opts.render_method;
        settings.render_config.hybrid.quality = opts.hybrid_quality;
        settings.render_config.forward_plus.msaa_samples = opts.msaa_samples;
        let mut resolution = resolution::Resolution::new(opts.render_height.unwrap_or_default());
        if let Some(budget) = &mut resolution.budget {
            budget.timed_window = device.features().contains(w::Features::TIMESTAMP_QUERY);
            budget.resize([width, height], HEIGHT);
        }
        let [width, height] = resolution.extent([width, height]);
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
        let mut hud = Hud::new(&device, format);
        hud.glyphs.reserve(1536);
        let world = build_world_with(
            opts.scale,
            opts.lights,
            opts.clustered.then_some(opts.cluster_triangles),
        )?;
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
        #[cfg(feature = "neural-outdoors")]
        outdoor_fields::install(
            &mut pipeline,
            &queue,
            opts.canopy.as_deref().map(|path| (path, opts.scale as u32)),
            opts.clouds.as_deref(),
        )?;
        let cam_pos = opts.start + Vec3::Y * opts.altitude;
        #[cfg(feature = "neural-outdoors")]
        let weather =
            opts.weather
                .install(&mut pipeline, &queue, opts.scale as u32, cam_pos, world.sun)?;
        #[cfg(feature = "neural-outdoors")]
        let spare_ao = opts
            .ambient
            .configure(&mut settings, opts.canopy.is_some() || opts.weather.ambient)?;
        #[cfg(feature = "neural-outdoors")]
        if opts.replace_shafts {
            let Some(pass) = weather.as_ref().filter(|w| w.layout.transport) else {
                anyhow::bail!("--replace-shafts needs live light transport");
            };
            settings.set_stage(STAGE_GOD_RAYS, !pass.integrates_mist());
        }
        #[cfg(feature = "npu")]
        if let Some(target) = &opts.neural_lighting {
            // Garden drives extract/prepare manually with its own settings copy.
            pipeline.settings = settings;
            neural_lighting::install(&mut pipeline, target)?;
            settings = pipeline.settings;
        }
        let dt_bridge = vela::devtools::LiveBridge::start(
            90,
            opts.port,
            opts.headless,
            Duration::from_millis(250),
        )?;
        let paused = opts.frozen;
        let altitude = opts.altitude;
        let mut view = RenderList::new();
        view.lod_fade = opts.lod_fade;
        view.mesh_fade = Some(horizon::HANDOFF);
        view.table.force_rebuild = !opts.retained_table;

        #[cfg(feature = "neural-outdoors")]
        let exposure = opts
            .exposure
            .as_ref()
            .map(|source| {
                exposure::Effect::new(
                    &device,
                    &queue,
                    format,
                    pipeline.depth_view(),
                    source,
                    &opts,
                )
            })
            .transpose()?;
        Ok(Self {
            #[cfg(feature = "neural-outdoors")]
            exposure,
            #[cfg(feature = "neural-outdoors")]
            weather,
            opts,
            device,
            queue,
            pipeline,
            resolution,
            #[cfg(feature = "neural-outdoors")]
            spare_fields: None,
            #[cfg(feature = "neural-outdoors")]
            spare_ao,
            extractor: SceneLightingExtractor::new(),
            hud,
            world,
            view,
            settings,
            cam_pos,
            yaw: 0.,
            pitch: world::flight_pitch(altitude),
            paused,
            detailed_hud: false,
            overlay: hud::Overlay::default(),
            keys: [false; 10],
            hovering: altitude > 0.,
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
        #[cfg(feature = "neural-outdoors")]
        if scale != self.opts.scale && self.weather.take().is_some() {
            self.opts.weather = weather::Options::default();
            if self.pipeline.renderer.surface.is_some() {
                outdoor_fields::swap_ao(&mut self.settings, &mut self.spare_ao);
            }
            self.spare_ao = None;
            if self.opts.replace_shafts {
                self.settings.set_stage(STAGE_GOD_RAYS, true);
                self.opts.replace_shafts = false;
            }
            self.pipeline.renderer.set_surface_shader(None);
            println!("Weather cleared: planting preset changed");
        }
        #[cfg(feature = "neural-outdoors")]
        if scale != self.opts.scale && self.opts.canopy.take().is_some() {
            // A different planting invalidates the original atlas, not the sky.
            let enabled = self.pipeline.renderer.surface.is_some();
            if enabled {
                outdoor_fields::swap_ao(&mut self.settings, &mut self.spare_ao);
            }
            self.spare_ao = None;
            self.spare_fields = None;
            self.pipeline.renderer.set_surface_shader(None);
            outdoor_fields::install(
                &mut self.pipeline,
                &self.queue,
                None,
                self.opts.clouds.as_deref(),
            )?;
            if !enabled {
                self.spare_fields = self.pipeline.renderer.surface.take();
            }
        }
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
            if self.keys[..5].contains(&true) {
                self.destination = None;
                self.hovering = false;
            }
            if self.destination.is_some() {
                self.hovering = false;
            }
            if !self.hovering {
                self.altitude = (self.altitude + seconds * (k[4] * 14. - 7.)).clamp(0., 36.);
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
        let _ = world::stream(&mut self.world, self.cam_pos)?;
        if dt > 0.0 {
            self.time.tick += 1;
            step_world(&mut self.world, dt, self.opts.sun_move);
            if let Some(clouds) = &mut self.settings.fog.sunset {
                clouds.offset += Vec2::new(0.012, -0.003) * dt;
            }
        }
        self.update_camera()?;
        // The shaft pass integrates homogeneous mist. Above the canopy the
        // analytical atmosphere takes over as the observer leaves that layer.
        self.settings.god_rays.intensity =
            world::SHAFT_INTENSITY * (-0.125 * (self.cam_pos.y - 2.).max(0.)).exp();

        let cpu_start = Instant::now();
        self.world.scene.update_world();
        let scene_light = Light::from_scene(&self.world.scene);
        let sun_radius = DirectionalLight::primary_from_scene(&self.world.scene)
            .map_or(self.world.sun.source_radius, |(_, d)| d.source_radius);
        self.world.sun = vela::lighting::sun_from_light(scene_light, sun_radius);
        #[cfg(feature = "neural-outdoors")]
        if let Some(weather) = &mut self.weather {
            if self.opts.benchmark && self.time.frame == u64::from(self.opts.warmup) + 1 {
                weather.stats = weather::Stats::default();
            }
            let elapsed = if self.opts.benchmark && !self.opts.frozen {
                wall.as_secs_f64()
            } else {
                f64::from(dt)
            };
            weather.advance(&self.queue, self.cam_pos, self.world.sun, elapsed)?;
        }
        if self.opts.shader_mode != shader_bench::ShaderMode::Lighting {
            self.dt_bridge
                .inspector
                .diagnostics
                .record(wall, FrameWork::default());
            let extract_ms =
                shader_bench::draw_shader_mode(self, target, width, height, cpu_start)?;
            self.dt_bridge.inspector.diagnostics.work.cpu_ms = Some(extract_ms);
            devtools::publish(
                &mut self.dt_bridge,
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
        let display = [width, height];
        if self.resolution.enabled
            && let Some(budget) = &mut self.resolution.budget
        {
            budget.update(display, HEIGHT, &self.extractor.telemetry.timings);
        }
        let scene @ [width, height] = self.resolution.extent(display);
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
        self.pipeline.sync_shadow_cache(&mut self.extractor);
        self.extractor.extract(
            &self.world.scene,
            &self.view,
            self.world.sun,
            &self.settings,
            width,
            height,
        );
        self.pipeline.prepare(
            &self.queue,
            &self.view,
            &mut self.extractor,
            self.world.sun,
            self.settings,
            [width, height],
        )?;
        let extract_ms = cpu_start.elapsed().as_secs_f64() * 1000.0;

        let mut encoder = self.device.create_command_encoder(&Default::default());
        let resolve = self.resolution.prepare(
            &self.device,
            self.pipeline.renderer.surface_format,
            display,
            scene,
        )?;
        let resolved = resolve.map_or(target, |pass| &pass.color);
        let scene_target = resolved;
        #[cfg(feature = "neural-outdoors")]
        let scene_target = match self.exposure.as_mut().filter(|effect| effect.enabled) {
            Some(effect) => effect.prepare(&self.device, &self.pipeline),
            None => scene_target,
        };
        // Include both SCI and spatial resolve in GPU timing, in that order.
        if let Some(timers) = &mut self.pipeline.renderer.timers {
            timers.defer_finish = scene_target != target;
        }
        self.pipeline.encode(
            &mut encoder,
            scene_target,
            &mut self.extractor,
            self.world.scene.background,
        );
        #[cfg(feature = "neural-outdoors")]
        if let Some(effect) = self.exposure.as_mut().filter(|effect| effect.enabled) {
            effect.apply(
                &self.device,
                &self.queue,
                &mut encoder,
                resolved,
                &mut self.pipeline,
            )?;
        }
        if let Some(pass) = resolve {
            pass.draw(&mut encoder, target, &mut self.pipeline);
        }
        if let Some(timers) = &mut self.pipeline.renderer.timers
            && timers.defer_finish
        {
            timers.defer_finish = false;
            timers.finish(&mut encoder);
        }

        let work = FrameWork {
            cpu_ms: Some(extract_ms),
            gpu_ms: self.extractor.telemetry.timings.total_ms(),
            #[cfg(feature = "npu")]
            npu: self
                .pipeline
                .neural
                .as_deref()
                .and_then(vela::diagnostics::NpuStats::from_lighting),
            ..Default::default()
        };
        #[cfg(feature = "neural-outdoors")]
        let work = self
            .weather
            .as_ref()
            .map_or(work, |weather| weather.frame_work(work));
        let diagnostics = &mut self.dt_bridge.inspector.diagnostics;
        diagnostics.record(wall, work);
        let summary = diagnostics.frames.summary();
        if self.opts.hud {
            self.build_hud(
                display[0],
                display[1],
                hud::Readout {
                    summary,
                    cpu_ms: extract_ms,
                    gpu_ms: work.gpu_ms,
                    shader: None,
                },
            )?;
            self.hud
                .render_overlay(&mut encoder, &self.device, &self.queue, target);
        } else {
            self.overlay.idle();
        }
        self.queue.submit([encoder.finish()]);

        self.format_status(extract_ms, summary);
        devtools::publish(
            &mut self.dt_bridge,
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

    pub fn format_status(&mut self, extract_ms: f64, sum: vela::diagnostics::Summary) {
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
        #[cfg(feature = "neural-outdoors")]
        if let Some(weather) = &self.weather {
            status.push_str(" | ");
            status.push_str(weather.readout());
        }
        if let Some(game) = self
            .dt_bridge
            .inspector
            .diagnostics
            .hardware
            .latest
            .as_ref()
            .and_then(|s| s.process)
        {
            let _ = write!(status, " | RSS {} MiB", game.resident_bytes / (1024 * 1024));
            if let Some(cpu) = game.cpu_percent {
                let _ = write!(status, " | CPU {cpu:.0}%");
            }
            if let Some(gpu) = game.gpu_percent {
                let _ = write!(status, " | GPU {gpu:.0}%");
            }
        }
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
}

pub fn fmt_ms(v: Option<f64>) -> String {
    match v {
        Some(ms) => format!("{ms:.2}ms"),
        None => "--".into(),
    }
}

fn main() -> Result<()> {
    #[cfg(all(
        feature = "npu",
        feature = "neural-outdoors",
        not(target_arch = "wasm32")
    ))]
    if vela_npu::example_worker()? {
        return Ok(());
    }
    let opts = parse_args()?;
    #[cfg(feature = "neural-outdoors")]
    {
        if opts.exposure.is_some() {
            anyhow::ensure!(
                !opts.software && opts.shader_mode == shader_bench::ShaderMode::Lighting,
                "SCI requires the lighting renderer on GPU"
            );
            anyhow::ensure!(
                !opts.benchmark || opts.single,
                "SCI benchmarks require --single"
            );
        }
        if let Some(path) = &opts.dump_crowns {
            return world::dump_crowns(path, opts.scale);
        }
        if let Some(path) = &opts.dump_occluders {
            return world::dump_occluders(path, opts.scale);
        }
        if let Some(path) = &opts.dump_heights {
            return weather::dump_heights(path, 512, 128., world::height);
        }
        anyhow::ensure!(
            opts.weather.source.is_none() || !opts.benchmark || opts.single,
            "weather benchmarks require --single"
        );
        opts.weather.validate(
            opts.render_method,
            opts.software
                || opts.canopy.is_some()
                || opts.clouds.is_some()
                || opts.shader_mode != shader_bench::ShaderMode::Lighting,
        )?;
        anyhow::ensure!(
            (opts.canopy.is_none() && opts.clouds.is_none())
                || (!opts.software && matches!(opts.render_method.key(), "vis-prepass" | "hybrid")),
            "outdoor fields require --method vis-prepass or hybrid on GPU"
        );
    }
    if opts.software {
        return run_software(opts);
    }
    if opts.headless {
        return run_headless(opts);
    }
    window::run(opts)
}
