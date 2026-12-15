//! Interactive & headless showcase for Vela's 5 volumetric & fog implementations:
//!   cargo run --release --example volumetrics
//!   cargo run --release --example volumetrics -- --headless --frames 16 --output /tmp/volumetrics.ppm
//!   cargo run --release --example volumetrics -- --headless --software --output /tmp/volumetrics_sw.ppm
//!   cargo run --release --example volumetrics -- --headless --benchmark --save
//!
//! Controls: 1-6 switch presets | [ / ] Mie droplet diameter (um) | V cycle DebugView | P pause | WASD move

#[path = "atom_sim/readback.rs"]
pub mod readback;
#[path = "garden_sim/report.rs"]
pub mod report;
#[path = "volumetrics_sim/bench.rs"]
pub mod bench;
#[path = "volumetrics_sim/devtools.rs"]
pub mod devtools;
#[path = "volumetrics_sim/scene.rs"]
pub mod scene;

use anyhow::{Context, Result};
use devtools::{VolumetricDevtoolsSnapshot, VolumetricsDevtools};
use scene::{PRESET_COUNT, PRESETS, VolumetricWorld, apply_preset, build_world, step_world};
use std::{
    fmt::Write,
    fs::File,
    io::BufWriter,
    sync::Arc,
    time::{Duration, Instant},
};
use vela::{
    diagnostics::FrameTimes,
    gpu::wgpu as w,
    hud::Hud,
    lighting::{DebugView, LightingPipeline, LightingSettings, simd_fog::VolumetricSimdIsa},
    prelude::*,
    simd_volumetric::SoftwareVolumetricScratch,
    software::ShadowMap,
    winit::{
        application::ApplicationHandler,
        dpi::LogicalSize,
        event::{ElementState, WindowEvent},
        event_loop::{ActiveEventLoop, EventLoop},
        keyboard::{KeyCode, PhysicalKey},
        window::{Window, WindowId},
    },
};

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;

#[derive(Clone, Debug)]
pub struct Options {
    pub preset: usize,
    pub droplet_um: f32,
    pub warmup: u32,
    pub frames: u32,
    pub headless: bool,
    pub software: bool,
    pub benchmark: bool,
    pub save: bool,
    pub json: Option<String>,
    pub output: Option<String>,
    pub port: Option<u16>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            preset: 5,
            droplet_um: 12.0,
            warmup: 16,
            frames: 60,
            headless: false,
            software: false,
            benchmark: false,
            save: false,
            json: None,
            output: None,
            port: None,
        }
    }
}

pub fn parse_args() -> Result<Options> {
    let mut opts = Options::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--headless" => opts.headless = true,
            "--software" => opts.software = true,
            "--benchmark" => {
                opts.benchmark = true;
                opts.headless = true;
            }
            "--save" => opts.save = true,
            "--preset" => {
                let v = it.next().context("--preset requires 1..6")?;
                let p: usize = v.parse().context("invalid --preset")?;
                opts.preset = p.saturating_sub(1).min(PRESET_COUNT - 1);
            }
            "--droplet" => {
                let v = it.next().context("--droplet requires micrometers")?;
                opts.droplet_um = v.parse::<f32>().context("invalid --droplet")?.clamp(1.5, 50.0);
            }
            "--frames" => {
                let v = it.next().context("--frames requires count")?;
                opts.frames = v.parse().context("invalid --frames")?;
            }
            "--warmup" => {
                let v = it.next().context("--warmup requires count")?;
                opts.warmup = v.parse().context("invalid --warmup")?;
            }
            "--output" => opts.output = Some(it.next().context("--output requires path")?),
            "--json" => opts.json = Some(it.next().context("--json requires path")?),
            "--port" => {
                let v = it.next().context("--port requires u16")?;
                opts.port = Some(v.parse().context("invalid --port")?);
            }
            other => anyhow::bail!("unknown option `{other}`"),
        }
    }
    Ok(opts)
}

fn run_software(opts: &Options) -> Result<()> {
    let mut world = build_world()?;
    let mut settings = LightingSettings::default();
    apply_preset(&mut settings, opts.preset, opts.droplet_um);
    let mut canvas = Canvas::new(WIDTH, HEIGHT)?;
    let mut shadow = ShadowMap::new(512)?;
    let mut scratch = SoftwareVolumetricScratch::new();

    // Render sun shadow map for software volumetric god-rays.
    let light_cam = world
        .scene
        .add("sw_sun_cam")
        .at(-42.0, 26.0, -52.0)
        .looking_at(Vec3::new(0.0, 4.0, -14.0), Vec3::Y)
        .with(Camera::orthographic(85.0, 1.0, 180.0))
        .id();
    world.scene.update_world();
    let mut light_list = RenderList::new();
    light_list.capture(&mut world.scene, light_cam, 512, 512)?;
    shadow.update(&light_list);

    let frames = opts.frames.clamp(1, 8);
    let mut total_ms = 0.0;
    for _ in 0..frames {
        step_world(&mut world, 1.0 / 60.0);
        let t0 = Instant::now();
        canvas.render_volumetric(
            &mut world.scene,
            world.camera,
            &settings,
            Some(&shadow),
            &mut scratch,
        )?;
        total_ms += t0.elapsed().as_secs_f64() * 1000.0;
    }
    println!(
        "Software SIMD ({}) volumetric render ({}): {:.2} ms/frame across {} frame(s)",
        VolumetricSimdIsa::active().label(),
        PRESETS[opts.preset].short_name,
        total_ms / f64::from(frames),
        frames
    );
    if let Some(path) = &opts.output {
        let f = File::create(path).with_context(|| format!("create {path}"))?;
        canvas.write_ppm(BufWriter::new(f))?;
        println!("Wrote {path}");
    }
    Ok(())
}

fn run_headless_gpu(opts: &Options) -> Result<()> {
    let instance = w::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .context("request GPU adapter")?;
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(vela::gpu::request_device(&adapter))?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = device.create_texture(&w::TextureDescriptor {
        label: Some("volumetrics headless target"),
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
    let target_view = target.create_view(&w::TextureViewDescriptor::default());

    let mut world = build_world()?;
    let mut pipeline = LightingPipeline::new(&device, &queue, format, WIDTH, HEIGHT, 2048);
    pipeline.renderer.occlusion = Some(vela::lighting::gpu::Occlusion::new(&device));

    if opts.benchmark {
        return bench::run_volumetrics_benchmark(bench::VolumetricBenchCtx {
            info: &info,
            device: &device,
            queue: &queue,
            pipeline: &mut pipeline,
            world: &mut world,
            target_view: &target_view,
            warmup: opts.warmup,
            frames: opts.frames,
            save: opts.save,
            json_path: opts.json.as_deref(),
        });
    }

    apply_preset(&mut pipeline.settings, opts.preset, opts.droplet_um);
    let frames = opts.frames.max(1);
    for _ in 0..frames {
        step_world(&mut world, 1.0 / 60.0);
        pipeline.render(&queue, &mut world.scene, world.camera, &target_view)?;
        device.poll(w::PollType::wait_indefinitely())?;
        let _ = pipeline.renderer.poll_timings();
    }
    let tm = pipeline.renderer.poll_timings();
    println!(
        "Headless GPU ({}) — {} | god_rays={:.2}ms froxel={:.2}ms lighting={:.2}ms total={:.2}ms",
        info.name,
        PRESETS[opts.preset].short_name,
        tm.god_rays_ms.unwrap_or(0.0),
        tm.froxel_fog_ms.unwrap_or(0.0),
        tm.lighting_ms.unwrap_or(0.0),
        tm.total_ms().unwrap_or(0.0),
    );
    if let Some(path) = &opts.output {
        let mut pixels = Vec::with_capacity((WIDTH * HEIGHT * 4) as usize);
        readback::read_texture(&device, &queue, &target, WIDTH, HEIGHT, &mut pixels)?;
        readback::write_ppm(path, WIDTH, HEIGHT, &pixels)?;
        println!("Wrote {path}");
    }
    Ok(())
}

struct InteractiveApp {
    opts: Options,
    window: Option<Arc<Window>>,
    surface: Option<w::Surface<'static>>,
    config: Option<w::SurfaceConfiguration>,
    device: Option<w::Device>,
    queue: Option<w::Queue>,
    pipeline: Option<LightingPipeline>,
    hud: Option<Hud>,
    world: VolumetricWorld,
    preset_idx: usize,
    droplet_um: f32,
    paused: bool,
    frames: FrameTimes<120>,
    time: Time,
    last: Instant,
    dt_bridge: VolumetricsDevtools,
    hud_text: String,
    cam_pos: Vec3,
    yaw: f32,
}

impl ApplicationHandler for InteractiveApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("Vela — Volumetric & Fog Showcase (1-6 presets, [/] Mie um, V debug)")
            .with_inner_size(LogicalSize::new(WIDTH, HEIGHT));
        let Ok(win) = event_loop.create_window(attrs) else {
            event_loop.exit();
            return;
        };
        let window = Arc::new(win);
        let instance = w::Instance::default();
        let Ok(surface) = instance.create_surface(window.clone()) else {
            event_loop.exit();
            return;
        };
        let Some(adapter) = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
            power_preference: w::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            ..Default::default()
        }))
        .ok() else {
            event_loop.exit();
            return;
        };
        let Ok((device, queue)) = pollster::block_on(vela::gpu::request_device(&adapter)) else {
            event_loop.exit();
            return;
        };
        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(w::TextureFormat::is_srgb)
            .unwrap_or(w::TextureFormat::Bgra8UnormSrgb);
        let config = w::SurfaceConfiguration {
            usage: w::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: w::PresentMode::AutoNoVsync,
            alpha_mode: caps
                .alpha_modes
                .first()
                .copied()
                .unwrap_or(w::CompositeAlphaMode::Opaque),
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);
        let mut pipeline =
            LightingPipeline::new(&device, &queue, format, config.width, config.height, 2048);
        pipeline.renderer.occlusion = Some(vela::lighting::gpu::Occlusion::new(&device));
        apply_preset(&mut pipeline.settings, self.preset_idx, self.droplet_um);
        let hud = Hud::new(&device, format);
        self.window = Some(window);
        self.surface = Some(surface);
        self.config = Some(config);
        self.device = Some(device);
        self.queue = Some(queue);
        self.pipeline = Some(pipeline);
        self.hud = Some(hud);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(sz) => {
                if sz.width > 0
                    && sz.height > 0
                    && let (Some(surf), Some(dev), Some(cfg)) =
                        (&self.surface, &self.device, &mut self.config)
                {
                    cfg.width = sz.width;
                    cfg.height = sz.height;
                    surf.configure(dev, cfg);
                }
            }
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                let PhysicalKey::Code(code) = event.physical_key else {
                    return;
                };
                let mut changed = false;
                match code {
                    KeyCode::Escape => event_loop.exit(),
                    KeyCode::Digit1 => {
                        self.preset_idx = 0;
                        changed = true;
                    }
                    KeyCode::Digit2 => {
                        self.preset_idx = 1;
                        changed = true;
                    }
                    KeyCode::Digit3 => {
                        self.preset_idx = 2;
                        changed = true;
                    }
                    KeyCode::Digit4 => {
                        self.preset_idx = 3;
                        changed = true;
                    }
                    KeyCode::Digit5 => {
                        self.preset_idx = 4;
                        changed = true;
                    }
                    KeyCode::Digit6 => {
                        self.preset_idx = 5;
                        changed = true;
                    }
                    KeyCode::BracketLeft => {
                        self.droplet_um = (self.droplet_um - 2.0).max(1.5);
                        changed = true;
                    }
                    KeyCode::BracketRight => {
                        self.droplet_um = (self.droplet_um + 2.0).min(50.0);
                        changed = true;
                    }
                    KeyCode::KeyV => {
                        if let Some(p) = &mut self.pipeline {
                            p.settings.debug_view = p.settings.debug_view.next();
                        }
                    }
                    KeyCode::KeyP => self.paused = !self.paused,
                    KeyCode::KeyW => self.cam_pos.z -= 2.0,
                    KeyCode::KeyS => self.cam_pos.z += 2.0,
                    KeyCode::KeyA => self.yaw += 0.1,
                    KeyCode::KeyD => self.yaw -= 0.1,
                    _ => {}
                }
                if changed && let Some(p) = &mut self.pipeline {
                    let dv = p.settings.debug_view;
                    apply_preset(&mut p.settings, self.preset_idx, self.droplet_um);
                    p.settings.debug_view = dv;
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = now.duration_since(self.last).as_secs_f32().clamp(0.0, 0.1);
                self.last = now;
                let step_once = self
                    .dt_bridge
                    .poll_command(&mut self.world.scene, &mut self.paused);
                if !self.paused || step_once {
                    step_world(&mut self.world, dt.max(1.0 / 60.0));
                }
                let look = self.cam_pos + Vec3::new(-self.yaw.sin(), -0.04, -self.yaw.cos()) * 20.0;
                if let Ok(xf) = self.world.scene.transform_mut(self.world.camera) {
                    xf.position = self.cam_pos;
                    xf.look_at(look, Vec3::Y);
                }
                self.world.scene.update_world();

                let (Some(surf), Some(dev), Some(queue), Some(pipeline), Some(hud), Some(cfg)) = (
                    &self.surface,
                    &self.device,
                    &self.queue,
                    &mut self.pipeline,
                    &mut self.hud,
                    &self.config,
                ) else {
                    return;
                };
                let Ok(frame_tex) = surf.get_current_texture() else {
                    return;
                };
                let view = frame_tex
                    .texture
                    .create_view(&w::TextureViewDescriptor::default());
                let t0 = Instant::now();
                if pipeline
                    .render(queue, &mut self.world.scene, self.world.camera, &view)
                    .is_ok()
                {
                    let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    self.frames.push(Duration::from_secs_f32(dt.max(1e-4)));
                    let tm = pipeline.renderer.poll_timings();
                    self.time.frame = self.time.frame.wrapping_add(1);
                    self.time.elapsed += Duration::from_secs_f32(dt);

                    self.hud_text.clear();
                    let _ = writeln!(
                        self.hud_text,
                        "{} | {:.0} FPS | CPU {:.2}ms | SIMD {}",
                        PRESETS[self.preset_idx].short_name,
                        self.frames.fps(),
                        cpu_ms,
                        VolumetricSimdIsa::active().label()
                    );
                    let _ = writeln!(
                        self.hud_text,
                        "GPU god_rays {:.2}ms | froxel {:.2}ms | lit {:.2}ms | tot {:.2}ms | Mie {:.1}um | LFV {} | {}",
                        tm.god_rays_ms.unwrap_or(0.0),
                        tm.froxel_fog_ms.unwrap_or(0.0),
                        tm.lighting_ms.unwrap_or(0.0),
                        tm.total_ms().unwrap_or(0.0),
                        self.droplet_um,
                        pipeline.extractor.telemetry.visible_fog_volumes,
                        if pipeline.settings.debug_view == DebugView::Lit {
                            "Lit"
                        } else {
                            pipeline.settings.debug_view.label()
                        }
                    );
                    let mut enc = dev.create_command_encoder(&Default::default());
                    hud.draw(dev, queue, &mut enc, &view, [cfg.width, cfg.height], &self.hud_text);
                    queue.submit([enc.finish()]);
                    self.dt_bridge.maybe_publish(&VolumetricDevtoolsSnapshot {
                        scene: &self.world.scene,
                        time: self.time,
                        camera: self.world.camera,
                        view: &pipeline.list,
                        settings: &pipeline.settings,
                        telemetry: pipeline.extractor.telemetry,
                        preset_label: PRESETS[self.preset_idx].short_name,
                        droplet_um: self.droplet_um,
                        fps: f64::from(self.frames.fps()),
                        cpu_ms,
                    });
                }
                frame_tex.present();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

fn main() -> Result<()> {
    let opts = parse_args()?;
    if opts.software {
        return run_software(&opts);
    }
    if opts.headless {
        return run_headless_gpu(&opts);
    }
    let world = build_world()?;
    let dt_bridge = VolumetricsDevtools::start(opts.port, false);
    let event_loop = EventLoop::new()?;
    let mut app = InteractiveApp {
        preset_idx: opts.preset,
        droplet_um: opts.droplet_um,
        opts,
        window: None,
        surface: None,
        config: None,
        device: None,
        queue: None,
        pipeline: None,
        hud: None,
        world,
        paused: false,
        frames: FrameTimes::default(),
        time: Time::default(),
        last: Instant::now(),
        dt_bridge,
        hud_text: String::with_capacity(256),
        cam_pos: Vec3::new(0.0, 5.2, 28.0),
        yaw: 0.0,
    };
    event_loop.run_app(&mut app)?;
    Ok(())
}
