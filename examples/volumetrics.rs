//! Interactive & headless showcase for Vela's 5 volumetric & fog implementations:
//!   cargo run --release --example volumetrics
//!   cargo run --release --example volumetrics -- --headless --frames 16 --output /tmp/volumetrics.ppm
//!   cargo run --release --example volumetrics -- --headless --software --output /tmp/volumetrics_sw.ppm
//!   cargo run --release --example volumetrics -- --headless --benchmark --save
//!
//!   cargo run --release --example volumetrics -- --post taa
//!   cargo run --release --features motion-vectors --example volumetrics -- --post vectors
//!   cargo run --release --features temporal-upscaling --example volumetrics -- --post upscale
//!   cargo run --release --features dynamic-resolution --example volumetrics -- --post dynamic
//!   cargo run --release --features ssr --example volumetrics -- --post ssr
//!   cargo run --release --example volumetrics -- --headless --post rain --output /tmp/volumetrics_post.ppm
//!   cargo run --release --example volumetrics -- --headless --benchmark --post bodycam --save
//!
//! Controls: 1-6 switch presets | [ / ] Mie droplet diameter (um) | V cycle DebugView | O cycle Post | P pause | WASD move

//! Add `--features showcase` for baked skylight and mapped surfaces.
#[path = "volumetrics_sim/bench.rs"]
pub mod bench;
#[path = "volumetrics_sim/devtools.rs"]
pub mod devtools;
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
#[path = "volumetrics_sim/scene.rs"]
pub mod scene;

use anyhow::{Context, Result};
use devtools::{VolumetricDevtoolsSnapshot, VolumetricsDevtools};
use scene::{
    PRESET_COUNT, PRESETS, VolumetricWorld, apply_preset, build_world, step_post_camera, step_world,
};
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
    post::PostSettings,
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

pub const DEFAULT_SIZE: [u32; 2] = [1280, 720];
#[path = "shared/frame_size.rs"]
pub mod frame_size;
pub fn frame_width() -> u32 {
    frame_size::size(DEFAULT_SIZE)[0]
}
pub fn frame_height() -> u32 {
    frame_size::size(DEFAULT_SIZE)[1]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostMode {
    Off,
    Clean,
    Bodycam,
    Rain,
    Underwater,
    Spatial,
    Taa,
    #[cfg(feature = "motion-vectors")]
    Vectors,
    #[cfg(feature = "temporal-upscaling")]
    Upscale,
    #[cfg(feature = "dynamic-resolution")]
    Dynamic,
    #[cfg(feature = "ssr")]
    Ssr,
}

pub const POST_PRESETS: &[PostMode] = &[
    PostMode::Clean,
    PostMode::Bodycam,
    PostMode::Rain,
    PostMode::Underwater,
    PostMode::Spatial,
    PostMode::Taa,
    #[cfg(feature = "motion-vectors")]
    PostMode::Vectors,
    #[cfg(feature = "temporal-upscaling")]
    PostMode::Upscale,
    #[cfg(feature = "dynamic-resolution")]
    PostMode::Dynamic,
    #[cfg(feature = "ssr")]
    PostMode::Ssr,
];

impl PostMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "spatial" => Some(Self::Spatial),
            "taa" => Some(Self::Taa),
            #[cfg(feature = "motion-vectors")]
            "vectors" => Some(Self::Vectors),
            #[cfg(feature = "temporal-upscaling")]
            "upscale" => Some(Self::Upscale),
            #[cfg(feature = "dynamic-resolution")]
            "dynamic" => Some(Self::Dynamic),
            #[cfg(feature = "ssr")]
            "ssr" => Some(Self::Ssr),
            "off" => Some(Self::Off),
            "clean" => Some(Self::Clean),
            "bodycam" => Some(Self::Bodycam),
            "rain" => Some(Self::Rain),
            "underwater" => Some(Self::Underwater),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Spatial => "Spatial",
            Self::Taa => "TAA",
            #[cfg(feature = "motion-vectors")]
            Self::Vectors => "TAA + vectors",
            #[cfg(feature = "temporal-upscaling")]
            Self::Upscale => "TAAU 67%",
            #[cfg(feature = "dynamic-resolution")]
            Self::Dynamic => "Dynamic 2.5ms",
            #[cfg(feature = "ssr")]
            Self::Ssr => "TAA + SSR",
            Self::Off => "Off",
            Self::Clean => "Clean",
            Self::Bodycam => "Bodycam",
            Self::Rain => "Rain",
            Self::Underwater => "Underwater",
        }
    }

    pub fn settings(self) -> Option<PostSettings> {
        match self {
            Self::Spatial | Self::Taa => {
                let mut s = PostSettings::linear();
                s.color.filmic = true;
                s.temporal.feedback = if self == Self::Spatial { 0. } else { 0.9 };
                Some(s)
            }
            #[cfg(feature = "motion-vectors")]
            Self::Vectors => {
                let mut s = Self::Taa.settings()?;
                s.temporal.motion_vectors = true;
                Some(s)
            }
            #[cfg(feature = "temporal-upscaling")]
            Self::Upscale => {
                let mut s = Self::Taa.settings()?;
                s.render_scale = 2. / 3.;
                Some(s)
            }
            #[cfg(feature = "dynamic-resolution")]
            Self::Dynamic => {
                let mut s = Self::Taa.settings()?;
                s.dynamic_resolution = Some(vela::post::DynamicResolution {
                    target_ms: 2.5,
                    ..Default::default()
                });
                Some(s)
            }
            #[cfg(feature = "ssr")]
            Self::Ssr => Self::Taa.settings(),
            Self::Off => None,
            Self::Clean => Some(PostSettings::default()),
            Self::Bodycam => Some(PostSettings::bodycam()),
            Self::Rain => Some(PostSettings::rain()),
            Self::Underwater => Some(PostSettings::underwater()),
        }
    }

    pub fn apply(self, pipeline: &mut LightingPipeline) {
        #[cfg(feature = "ssr")]
        pipeline
            .settings
            .set_stage(vela::lighting::STAGE_SSR, self == Self::Ssr);
        if let Some(settings) = self.settings() {
            pipeline.enable_post(settings);
        } else {
            pipeline.post = None;
        }
    }

    pub fn next(self) -> Self {
        let next = POST_PRESETS
            .iter()
            .position(|&mode| mode == self)
            .map_or(0, |i| i + 1);
        POST_PRESETS.get(next).copied().unwrap_or(Self::Off)
    }
}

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
    pub post: PostMode,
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
            post: PostMode::Off,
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
                opts.droplet_um = v
                    .parse::<f32>()
                    .context("invalid --droplet")?
                    .clamp(1.5, 50.0);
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
            "--post" => {
                let v = it.next().context(
                    "--post requires off|clean|bodycam|rain|underwater|spatial|taa|vectors|upscale|dynamic|ssr",
                )?;
                match v.as_str() {
                    "vectors" if !cfg!(feature = "motion-vectors") => {
                        anyhow::bail!("--post vectors requires --features motion-vectors")
                    }
                    "upscale" if !cfg!(feature = "temporal-upscaling") => {
                        anyhow::bail!("--post upscale requires --features temporal-upscaling")
                    }
                    "dynamic" if !cfg!(feature = "dynamic-resolution") => {
                        anyhow::bail!("--post dynamic requires --features dynamic-resolution")
                    }
                    "ssr" if !cfg!(feature = "ssr") => {
                        anyhow::bail!("--post ssr requires --features ssr")
                    }
                    _ => {}
                }
                opts.post = PostMode::parse(&v).with_context(|| {
                    format!("invalid --post `{v}` (expected off|clean|bodycam|rain|underwater|spatial|taa|vectors|upscale|dynamic|ssr)")
                })?;
            }
            other => anyhow::bail!("unknown option `{other}`"),
        }
    }
    anyhow::ensure!(opts.frames > 0, "--frames must be positive");
    Ok(opts)
}

fn run_software(opts: &Options) -> Result<()> {
    let mut world = build_world()?;
    let mut settings = LightingSettings::default();
    apply_preset(&mut settings, opts.preset, opts.droplet_um);
    let mut canvas = Canvas::new(frame_width(), frame_height())?;
    let mut shadow = ShadowMap::new(512)?;
    let mut scratch = SoftwareVolumetricScratch::new();

    // Render sun shadow map for software volumetric god-rays.
    let light_cam = world
        .scene
        .add("sw_sun_cam")
        .at(-42.0, 26.0, -52.0)
        .look_at(Vec3::new(0.0, 4.0, -14.0))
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

#[cfg(any(
    feature = "ibl",
    all(feature = "textured-geometry", feature = "texture-rgba8")
))]
pub fn sanctuary_lighting(pipe: &mut LightingPipeline, queue: &w::Queue) -> Result<()> {
    #[cfg(feature = "ibl")]
    outdoors::skylight(pipe, queue, scene::SUN, scene::SKY, scene::EARTH)?;
    #[cfg(all(feature = "textured-geometry", feature = "texture-rgba8"))]
    outdoors::relief::install(pipe, queue, 512, |u, v| {
        use outdoors::relief::{Sample, noise};
        // Polished basalt flags, with a brass fillet just inside the bevel.
        let edge = 0.5 - (u - 0.5).abs().max((v - 0.5).abs());
        let bevel = (edge * 85.).clamp(0., 1.);
        let vein = (noise(u, v, 3) - 0.5 + noise(u, v, 23) * 0.08).abs();
        let brass = (0.037..0.045).contains(&edge);
        let stone =
            Vec3::new(0.055, 0.113, 0.137) * (0.72 + noise(u, v, 9) * 0.5 + (-vein * 95.).exp());
        Sample {
            color: if brass {
                Vec3::new(0.87, 0.49, 0.11)
            } else {
                stone * bevel
            },
            height: bevel * 3. + noise(u, v, 81) * 0.36,
            roughness: if brass {
                0.2
            } else {
                0.24 + noise(u, v, 5) * 0.29
            },
        }
    })?;
    Ok(())
}

fn run_headless_gpu(opts: &Options) -> Result<()> {
    let instance = w::Instance::new(vela::gpu::instance_descriptor());
    let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .context("request GPU adapter")?;
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(vela::gpu::request_device(&adapter))?;
    vela::audit::mark("start:device");
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let target = device.create_texture(&w::TextureDescriptor {
        label: Some("volumetrics headless target"),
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
    let target_view = target.create_view(&w::TextureViewDescriptor::default());

    let mut world = build_world()?;
    vela::audit::mark("start:world");
    let mut pipeline =
        LightingPipeline::new(&device, &queue, format, frame_width(), frame_height(), 2048);
    vela::audit::mark("start:pipeline");
    #[cfg(any(
        feature = "ibl",
        all(feature = "textured-geometry", feature = "texture-rgba8")
    ))]
    sanctuary_lighting(&mut pipeline, &queue)?;
    pipeline.renderer.occlusion = Some(vela::lighting::gpu::Occlusion::new(&device));

    if opts.benchmark {
        let run = if opts.post != PostMode::Off {
            bench::run_post_benchmark
        } else {
            bench::run_volumetrics_benchmark
        };
        return run(bench::VolumetricBenchCtx {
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
    opts.post.apply(&mut pipeline);
    let frames = opts.frames.max(1);
    for _ in 0..frames {
        step_world(&mut world, 1.0 / 60.0);
        if vela::audit::mode().moving || (opts.post != PostMode::Off && !vela::audit::mode().on) {
            step_post_camera(&mut world, 0., 0.);
        }
        vela::audit::mark("cpu:sim");
        if opts.post != PostMode::Off {
            pipeline.post_delta_seconds = 1.0 / 60.0;
        }
        pipeline.render(&queue, &mut world.scene, world.camera, &target_view)?;
        vela::audit::mark("cpu:after");
        vela::audit::pace(&device, &queue)?;
        vela::audit::mark("wait");
        let _ = pipeline.renderer.poll_timings();
    }
    vela::audit::report(60);
    let tm = pipeline.renderer.poll_timings();
    println!(
        "Headless GPU ({}) — {} | Post {} | god_rays={:.2}ms froxel={:.2}ms lighting={:.2}ms lighting_chain={:.2}ms",
        info.name,
        PRESETS[opts.preset].short_name,
        opts.post.label(),
        tm.god_rays_ms.unwrap_or(0.0),
        tm.froxel_fog_ms.unwrap_or(0.0),
        tm.lighting_ms.unwrap_or(0.0),
        tm.total_ms().unwrap_or(0.0),
    );
    println!(
        "Scene {}x{} -> {}x{}",
        pipeline.renderer.screen.width,
        pipeline.renderer.screen.height,
        frame_width(),
        frame_height()
    );
    #[cfg(feature = "dynamic-resolution")]
    if let Some(ms) = pipeline
        .post
        .as_ref()
        .and_then(|post| post.resolution.last_ms)
    {
        println!("Last resolution feedback window: {ms:.2}ms");
    }
    if let Some(path) = &opts.output {
        readback::save(&device, &queue, &target, path)?;
    }
    Ok(())
}

struct InteractiveApp {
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
    post: PostMode,
    paused: bool,
    frames: FrameTimes<120>,
    time: Time,
    last: Instant,
    dt_bridge: VolumetricsDevtools,
    hud_text: String,
    /// CPU time of the previous `render_with`, shown by the next frame's HUD.
    cpu_ms: f64,
    cam_pos: Vec3,
    yaw: f32,
}

impl ApplicationHandler for InteractiveApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(
                "Vela — Volumetric & Fog Showcase (1-6 presets, [/] Mie um, V debug, O post)",
            )
            .with_inner_size(LogicalSize::new(frame_width(), frame_height()));
        let Ok(win) = event_loop.create_window(attrs) else {
            event_loop.exit();
            return;
        };
        let window = Arc::new(win);
        let instance = w::Instance::new(vela::gpu::instance_descriptor());
        let Ok(surface) = instance.create_surface(window.clone()) else {
            event_loop.exit();
            return;
        };
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
                power_preference: w::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                ..Default::default()
            }))
            .ok()
        else {
            event_loop.exit();
            return;
        };
        let Ok((device, queue)) = pollster::block_on(vela::gpu::request_device(&adapter)) else {
            event_loop.exit();
            return;
        };
        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let (Some(mut config), Some(format)) = (
            surface.get_default_config(&adapter, size.width.max(1), size.height.max(1)),
            caps.formats.iter().copied().find(w::TextureFormat::is_srgb),
        ) else {
            event_loop.exit();
            return;
        };
        config.format = format;
        config.present_mode = w::PresentMode::AutoNoVsync;
        surface.configure(&device, &config);
        let mut pipeline =
            LightingPipeline::new(&device, &queue, format, config.width, config.height, 2048);
        #[cfg(any(
            feature = "ibl",
            all(feature = "textured-geometry", feature = "texture-rgba8")
        ))]
        if let Err(error) = sanctuary_lighting(&mut pipeline, &queue) {
            eprintln!("Sanctuary lighting: {error:#}");
            event_loop.exit();
            return;
        }
        pipeline.renderer.occlusion = Some(vela::lighting::gpu::Occlusion::new(&device));
        apply_preset(&mut pipeline.settings, self.preset_idx, self.droplet_um);
        self.post.apply(&mut pipeline);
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
                    KeyCode::KeyO => {
                        self.post = self.post.next();
                        if let Some(p) = &mut self.pipeline {
                            self.post.apply(p);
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
                    self.post.apply(p);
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
                    step_world(&mut self.world, dt);
                }
                let look = self.cam_pos + Vec3::new(-self.yaw.sin(), -0.04, -self.yaw.cos()) * 20.0;
                if let Ok(xf) = self.world.scene.transform_mut(self.world.camera) {
                    xf.position = self.cam_pos;
                    xf.look_at(look, Vec3::Y);
                }
                self.world.scene.update_world();
                if self.post != PostMode::Off {
                    step_post_camera(&mut self.world, self.cam_pos.z - 28., self.yaw);
                }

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
                let frame_tex = match surf.get_current_texture() {
                    w::CurrentSurfaceTexture::Success(frame)
                    | w::CurrentSurfaceTexture::Suboptimal(frame) => frame,
                    w::CurrentSurfaceTexture::Outdated | w::CurrentSurfaceTexture::Lost => {
                        surf.configure(dev, cfg);
                        return;
                    }
                    w::CurrentSurfaceTexture::Timeout
                    | w::CurrentSurfaceTexture::Occluded
                    | w::CurrentSurfaceTexture::Validation => {
                        if let Some(win) = &self.window {
                            win.request_redraw();
                        }
                        return;
                    }
                };
                let view = frame_tex
                    .texture
                    .create_view(&w::TextureViewDescriptor::default());
                // The HUD reports the previous frame, so that it can be encoded
                // into this frame's command buffer: one submission, not two.
                let cpu_ms = self.cpu_ms;
                self.frames.record(Duration::from_secs_f32(dt.max(1e-4)));
                let fps = self.frames.summary().fps;
                let tm = pipeline.renderer.poll_timings();
                self.time.frame = self.time.frame.wrapping_add(1);
                self.time.elapsed += Duration::from_secs_f32(dt);

                let timing = ("pre-post", tm.total_ms().unwrap_or(0.0));
                #[cfg(feature = "dynamic-resolution")]
                let timing = pipeline
                    .post
                    .as_ref()
                    .and_then(|post| post.resolution.last_ms)
                    .map_or(timing, |ms| ("feedback", f64::from(ms)));
                self.hud_text.clear();
                let _ = writeln!(
                    self.hud_text,
                    "{} | Post {} | {}x{} | {:.0} FPS | CPU {:.2}ms | SIMD {} | Motion {} rows",
                    PRESETS[self.preset_idx].short_name,
                    self.post.label(),
                    pipeline.renderer.screen.width,
                    pipeline.renderer.screen.height,
                    fps,
                    cpu_ms,
                    VolumetricSimdIsa::active().label(),
                    pipeline.motion.transforms.len()
                );
                let _ = writeln!(
                    self.hud_text,
                    "GPU god_rays {:.2}ms | froxel {:.2}ms | lit {:.2}ms | {} {:.2}ms | Mie {:.1}um | LFV {} | {}",
                    tm.god_rays_ms.unwrap_or(0.0),
                    tm.froxel_fog_ms.unwrap_or(0.0),
                    tm.lighting_ms.unwrap_or(0.0),
                    timing.0,
                    timing.1,
                    self.droplet_um,
                    pipeline.extractor.telemetry.visible_fog_volumes,
                    if pipeline.settings.debug_view == DebugView::Lit {
                        "Lit"
                    } else {
                        pipeline.settings.debug_view.label()
                    }
                );
                hud.begin(cfg.width, cfg.height);
                let box_w = self
                    .hud_text
                    .lines()
                    .map(|line| line.chars().count() as f32 * 8.0)
                    .fold(0.0_f32, f32::max);
                hud.rect([12.0, 12.0, box_w + 20.0, 44.0], [8, 12, 22, 200]);
                hud.text([22.0, 22.0], 1.0, [235, 245, 255, 255], &self.hud_text);
                pipeline.post_delta_seconds = dt;
                let t0 = Instant::now();
                let rendered = pipeline.render_with(
                    queue,
                    &mut self.world.scene,
                    self.world.camera,
                    &view,
                    |enc| {
                        let mut pass = enc.begin_render_pass(&w::RenderPassDescriptor {
                            label: Some("volumetrics hud"),
                            color_attachments: &[Some(w::RenderPassColorAttachment {
                                view: &view,
                                depth_slice: None,
                                resolve_target: None,
                                ops: w::Operations {
                                    load: w::LoadOp::Load,
                                    store: w::StoreOp::Store,
                                },
                            })],
                            ..Default::default()
                        });
                        hud.draw_without_depth(dev, queue, &mut pass);
                    },
                );
                if rendered.is_ok() {
                    self.cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    self.dt_bridge.maybe_publish(
                        self.paused,
                        &VolumetricDevtoolsSnapshot {
                            scene: &self.world.scene,
                            time: self.time,
                            camera: self.world.camera,
                            view: &pipeline.list,
                            settings: &pipeline.settings,
                            telemetry: pipeline.extractor.telemetry,
                            preset_label: PRESETS[self.preset_idx].short_name,
                            post_label: self.post.label(),
                            droplet_um: self.droplet_um,
                            fps,
                            cpu_ms: self.cpu_ms,
                        },
                    );
                }
                queue.present(frame_tex);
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
    vela::audit::mark("start:main");
    let opts = parse_args()?;
    if opts.software {
        anyhow::ensure!(opts.post == PostMode::Off, "--post needs the GPU renderer");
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
        post: opts.post,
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
        cpu_ms: 0.0,
        cam_pos: Vec3::new(0.0, 5.2, 28.0),
        yaw: 0.0,
    };
    event_loop.run_app(&mut app)?;
    Ok(())
}
