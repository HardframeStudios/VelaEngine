//! cargo run --release --example garden
//! cargo run --release --example garden -- --headless --benchmark --frames 120 --output /tmp/garden.ppm
//! UE-scale multi-stage lighting stress benchmark showcasing Stages 1-6:
//! CSM + texel snapping + tangential normal offset + 4-tap bilinear tent PCF,
//! Dual-state Static/Movable shadow caching, HDR direct/indirect split,
//! Cosine-domain GTAO + World Bent Normals, Early-out Contact Shadows,
//! and 64-lane Cooperative Forward+ Clustered Local Lights.

#[path = "garden_sim/devtools.rs"]
pub mod devtools;
#[path = "atom_sim/readback.rs"]
pub mod readback;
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
        LightingPipeline, LightingSettings, PassTimings, STAGE_BENT_NORMAL, STAGE_CLUSTERED_LIGHTS,
        STAGE_CONTACT_SHADOWS, STAGE_CSM, STAGE_GTAO, STAGE_HDR, STAGE_SHADOW_CACHE,
        SceneLightingExtractor, tag_contact_shadow_casters,
    },
    prelude::*,
};
use world::{GardenWorld, PRESETS, build_world, step_world, sun_from_angles};

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;
pub const CLEAR: Vec3 = Vec3::new(0.11, 0.20, 0.36);

#[derive(Clone, Debug)]
pub struct Options {
    pub scale: usize,
    pub lights: usize,
    pub cascades: usize,
    pub shadow_size: u32,
    pub vsync: bool,
    pub hud: bool,
    pub headless: bool,
    pub benchmark: bool,
    pub software: bool,
    pub frozen: bool,
    pub sun_move: bool,
    pub frames: Option<u32>,
    pub output: Option<String>,
    pub port: Option<u16>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            scale: 1,
            lights: 1024,
            cascades: 4,
            shadow_size: 2048,
            vsync: false,
            hud: true,
            headless: false,
            benchmark: false,
            software: false,
            frozen: false,
            sun_move: false,
            frames: None,
            output: None,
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
            "--output" => o.output = Some(it.next().context("--output requires path")?),
            "--port" => o.port = Some(it.next().context("--port requires port")?.parse()?),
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
        let features = adapter.features() & w::Features::TIMESTAMP_QUERY;
        let (device, queue) = pollster::block_on(adapter.request_device(&w::DeviceDescriptor {
            required_features: features,
            ..Default::default()
        }))?;
        let mut settings = LightingSettings::default();
        settings.csm.cascade_count = opts.cascades;
        settings.csm.shadow_size = opts.shadow_size;
        let pipeline =
            LightingPipeline::new(&device, &queue, format, width, height, opts.shadow_size);
        let hud = Hud::new(&device, format);
        let world = build_world(opts.scale, opts.lights)?;
        let dt_bridge = devtools::GardenDevtools::start(opts.port, opts.headless);
        let paused = opts.frozen;

        Ok(Self {
            opts,
            device,
            queue,
            pipeline,
            extractor: SceneLightingExtractor::new(),
            hud,
            world,
            view: RenderList::new(),
            settings,
            frames: FrameTimes::default(),
            cam_pos: Vec3::new(-12.6, 5.5, 17.6),
            yaw: -0.52,
            pitch: -0.12,
            paused,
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
        self.world = build_world(self.opts.scale, self.opts.lights)?;
        self.extractor.invalidate_static_shadows();
        Ok(())
    }

    pub fn move_camera(&mut self, forward: f32, right: f32, up: f32) {
        let (sy, cy) = self.yaw.sin_cos();
        let fwd = Vec3::new(-sy, 0.0, -cy);
        let rgt = Vec3::new(cy, 0.0, -sy);
        self.cam_pos += fwd * forward + rgt * right + Vec3::Y * up;
        self.cam_pos.y = self.cam_pos.y.max(1.8);
    }

    pub fn rotate_sun(&mut self, delta: f32) {
        self.world.sun_azimuth = (self.world.sun_azimuth + delta).rem_euclid(std::f32::consts::TAU);
        self.world.sun = sun_from_angles(self.world.sun_azimuth, self.world.sun_elevation);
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
        } else {
            wall.as_secs_f32().clamp(0.0, 0.05)
        };
        if dt > 0.0 {
            self.time.tick += 1;
            step_world(&mut self.world, dt, self.opts.sun_move);
        }
        self.update_camera()?;

        let cpu_start = Instant::now();
        self.world.scene.update_world();
        self.view
            .extract(&self.world.scene, self.world.camera, width, height)?;
        tag_contact_shadow_casters(&self.world.scene, &mut self.view);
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
        self.pipeline
            .encode(&mut encoder, target, &self.extractor, CLEAR);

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
        self.queue.submit([encoder.finish()]);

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
            "Garden [{}] {:5.1} FPS | wall {:4.2}ms | cpu {:4.2}ms | gpu {} | vis {}/{} tris {} | lights {}/{} | cache {}/{} | shd/pre/grd/ao/cnt/lit/ton {}/{}/{}/{}/{}/{}/{}",
            PRESETS[self.world.preset_index].name,
            sum.fps,
            sum.mean_ms,
            extract_ms,
            fmt_ms(tm.total_ms()),
            self.view.instances().len(),
            st.considered,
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
    }

    pub fn build_hud(&mut self, width: u32, height: u32, extract_ms: f64) {
        self.hud.begin(width, height);
        self.hud.rect([12.0, 12.0, 770.0, 122.0], [8, 12, 22, 200]);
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
            "VELA GARDEN BENCHMARK ({})   {:5.1} FPS  mean {:4.2}ms  p95 {:4.2}ms  GPU {}  CPU {:4.2}ms",
            PRESETS[self.world.preset_index].name,
            sum.fps,
            sum.mean_ms,
            sum.p95_ms,
            fmt_ms(tm.total_ms()),
            extract_ms,
        );
        let line2 = format!(
            "MESHES {} vis / {} tot  TRIS {}  SHD static {} mov {}  CACHE HIT {}/{}  LIGHTS {} vis / {}",
            self.view.instances().len(),
            st.considered,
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
        let line5 = "Keys: 1-6 stages | M view | WASD/Arrows move | Q/E sun | [/] lights | -/= meshes | V vsync";
        self.hud
            .text([22.0, 22.0], 1.25, [245, 250, 255, 255], &line1);
        self.hud
            .text([22.0, 42.0], 1.2, [190, 225, 255, 255], &line2);
        self.hud
            .text([22.0, 62.0], 1.2, [155, 245, 195, 255], &line3);
        self.hud
            .text([22.0, 82.0], 1.15, [255, 220, 145, 255], &line4);
        self.hud
            .text([22.0, 102.0], 1.1, [175, 190, 215, 255], line5);
    }
}

pub fn fmt_ms(v: Option<f64>) -> String {
    match v {
        Some(ms) => format!("{ms:.2}ms"),
        None => "--".into(),
    }
}

pub fn run_headless(opts: Options) -> Result<()> {
    let instance = w::Instance::default();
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

        if opts.benchmark {
            println!(
                "Vela Garden GPU Benchmark | Adapter: {} ({:?}) | {}x{} | Meshes: {} ({} static, {} movable) | Lights: {} | Shadow: {}x{}x{}",
                info.name,
                info.backend,
                WIDTH,
                HEIGHT,
                demo.world.stats.static_meshes + demo.world.stats.movable_meshes,
                demo.world.stats.static_meshes,
                demo.world.stats.movable_meshes,
                demo.world.stats.local_lights,
                opts.shadow_size,
                opts.shadow_size,
                opts.cascades,
            );
            println!(
                "{:<28} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>8} {:>8}",
                "Stage Config",
                "CPU ms",
                "Shd ms",
                "Pre ms",
                "Grd ms",
                "AO ms",
                "Cnt ms",
                "Lit ms",
                "Ton ms",
                "GPU ms",
                "GPU FPS",
                "Wall FPS"
            );
            let configs: [(&str, u32); 6] = [
                ("0: LDR No Shadows", 0),
                ("1: CSM Uncached (4x2K)", STAGE_CSM),
                ("1+2: CSM + Shadow Cache", STAGE_CSM | STAGE_SHADOW_CACHE),
                (
                    "1-3: + HDR + Prepass Split",
                    STAGE_CSM | STAGE_SHADOW_CACHE | STAGE_HDR,
                ),
                (
                    "1-5: + GTAO/Bent + Contact",
                    STAGE_CSM
                        | STAGE_SHADOW_CACHE
                        | STAGE_HDR
                        | STAGE_GTAO
                        | STAGE_BENT_NORMAL
                        | STAGE_CONTACT_SHADOWS,
                ),
                (
                    "1-6: FULL + 1024 F+ Lights",
                    STAGE_CSM
                        | STAGE_SHADOW_CACHE
                        | STAGE_HDR
                        | STAGE_GTAO
                        | STAGE_BENT_NORMAL
                        | STAGE_CONTACT_SHADOWS
                        | STAGE_CLUSTERED_LIGHTS,
                ),
            ];
            for (label, mask) in configs {
                demo.settings.stages = mask;
                demo.extractor.invalidate_static_shadows();
                let (cpu_avg, wall_fps, tm) = measure_config(&mut demo, &view, frames)?;
                let gpu_tot = tm.total_ms().unwrap_or(0.0);
                let fps = if gpu_tot > 0.01 {
                    1000.0 / gpu_tot
                } else {
                    0.0
                };
                println!(
                    "{:<28} {:>7.2} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7.2} {:>8.1} {:>8.1}",
                    label,
                    cpu_avg,
                    fmt_num(tm.shadows_ms),
                    fmt_num(tm.prepass_ms),
                    fmt_num(tm.light_grid_ms),
                    fmt_num(tm.gtao_ms),
                    fmt_num(tm.contact_ms),
                    fmt_num(tm.lighting_ms),
                    fmt_num(tm.tonemap_ms),
                    gpu_tot,
                    fps,
                    wall_fps,
                );
            }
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

pub fn measure_config(
    demo: &mut GardenDemo,
    view: &w::TextureView,
    frames: u32,
) -> Result<(f64, f64, PassTimings)> {
    // Warm up static shadow cache + shader pipelines at sustained GPU boost clock.
    for _ in 0..12 {
        demo.draw(view, WIDTH, HEIGHT)?;
        let _ = demo.device.poll(w::PollType::Poll);
    }
    let _ = demo.device.poll(w::PollType::wait_indefinitely());
    let mut last_seq = demo.pipeline.renderer.poll_timings().sample_seq;

    let mut cpu_sum = 0.0;
    let mut samples = 0u32;
    let mut acc = [0.0_f64; 7];
    let mut cnt = [0u32; 7];
    let mut record_sample = |tm: PassTimings| {
        if tm.sample_seq == last_seq || tm.total_ms().is_none() {
            return;
        }
        last_seq = tm.sample_seq;
        let vals = [
            tm.shadows_ms,
            tm.prepass_ms,
            tm.light_grid_ms,
            tm.gtao_ms,
            tm.contact_ms,
            tm.lighting_ms,
            tm.tonemap_ms,
        ];
        for (i, v) in vals.into_iter().enumerate() {
            if let Some(ms) = v {
                acc[i] += ms;
                cnt[i] += 1;
            }
        }
    };

    let n = frames.max(90);
    let wall_start = Instant::now();
    for _ in 0..n {
        cpu_sum += demo.draw(view, WIDTH, HEIGHT)?;
        let _ = demo.device.poll(w::PollType::Poll);
        record_sample(demo.extractor.telemetry.timings);
        samples += 1;
    }
    let _ = demo.device.poll(w::PollType::wait_indefinitely());
    record_sample(demo.pipeline.renderer.poll_timings());
    let wall_fps = samples as f64 / wall_start.elapsed().as_secs_f64().max(1e-9);
    let avg = |i: usize| (cnt[i] > 0).then(|| acc[i] / cnt[i] as f64);
    Ok((
        cpu_sum / samples.max(1) as f64,
        wall_fps,
        PassTimings {
            shadows_ms: avg(0),
            prepass_ms: avg(1),
            light_grid_ms: avg(2),
            gtao_ms: avg(3),
            contact_ms: avg(4),
            lighting_ms: avg(5),
            tonemap_ms: avg(6),
            sample_seq: last_seq,
        },
    ))
}

pub fn fmt_num(v: Option<f64>) -> String {
    match v {
        Some(ms) => format!("{ms:.2}"),
        None => "--".into(),
    }
}

pub fn run_software(opts: Options) -> Result<()> {
    let mut world = build_world(0, opts.lights.min(256))?;
    let mut view = RenderList::new();
    view.capture(&mut world.scene, world.camera, 640, 360)?;
    let mut canvas = Canvas::new(640, 360)?;
    let light = Light {
        direction: world.sun.direction,
        radiance: world.sun.radiance,
        sky: world.sun.sky,
        ground: world.sun.ground,
    };
    canvas.render(&view, light, CLEAR);
    let path = opts.output.as_deref().unwrap_or("garden_cpu.ppm");
    canvas.write_ppm(std::fs::File::create(path)?)?;
    println!("wrote {path} ({} visible meshes)", view.instances().len());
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
