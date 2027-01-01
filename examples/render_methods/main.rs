//! Flagship multi-scenario rendering-method comparison, quality parity (PSNR/SSIM/edge error),
//! and benchmark example for Vela Engine.
//!
//! Interactive:
//!   cargo run --release --example render_methods
//!
//! Headless benchmark:
//!   cargo run --release --example render_methods -- --benchmark --frames 60 --warmup 15
//!   cargo run --release --example render_methods -- --benchmark --res-sweep --json /tmp/render_methods.json

pub mod assets;
pub mod bench;
pub mod metrics;
#[path = "../shared/outdoor_fields.rs"]
pub mod outdoor_fields;
pub mod report;
pub mod scenes;

use anyhow::{Context, Result, bail, ensure};
use bench::{BenchConfig, GpuCtx, RES_SWEEP, create_offscreen_target, sum_opts};
use metrics::{ReadbackScratch, save_ppm_rgba};
use scenes::{BuiltScenario, ScenarioConfig, ScenarioId, build_scenario, set_orbit_camera};
use std::{fmt::Write, time::Duration};
use vela::{
    devtools::{Inspector, LiveBridge, LiveTarget},
    diagnostics::FrameTimes,
    gpu::{self, wgpu as w},
    hud::Hud,
    lighting::{HybridResolve, LightingPipeline, RenderMethod, RenderMethodConfig},
    prelude::*,
    preview::{FrameTick, WindowConfig, WindowHost, run_window_with},
    time::Instant,
    winit::{
        event::WindowEvent,
        event_loop::ActiveEventLoop,
        keyboard::{Key, NamedKey},
    },
};

pub const DEFAULT_RES: [u32; 2] = [1280, 720];
pub const DEFAULT_FRAMES: u32 = 60;
pub const DEFAULT_WARMUP: u32 = 15;
pub const DEFAULT_ROUNDS: u32 = 6;
pub const DEFAULT_LIGHTS: usize = 256;

/// Parsed CLI options for interactive, headless capture, benchmark, and switch stress modes.
#[derive(Clone, Debug)]
pub struct Options {
    pub headless: bool,
    pub benchmark: bool,
    pub switch_test: bool,
    pub scenarios: Vec<ScenarioId>,
    pub clouds: Option<String>,
    pub method: Option<RenderMethod>,
    pub resolution: [u32; 2],
    pub res_sweep: bool,
    pub lights: usize,
    pub frames: u32,
    pub frames_explicit: bool,
    pub warmup: u32,
    pub rounds: u32,
    pub moving: bool,
    pub output: Option<String>,
    pub json: Option<String>,
    pub vsync: bool,
    pub port: Option<u16>,
    pub show_help: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            headless: false,
            benchmark: false,
            switch_test: false,
            scenarios: ScenarioId::ALL.to_vec(),
            clouds: None,
            method: None,
            resolution: DEFAULT_RES,
            res_sweep: false,
            lights: DEFAULT_LIGHTS,
            frames: DEFAULT_FRAMES,
            frames_explicit: false,
            warmup: DEFAULT_WARMUP,
            rounds: DEFAULT_ROUNDS,
            moving: false,
            output: None,
            json: None,
            vsync: vela::gpu::DEFAULT_VSYNC,
            port: None,
            show_help: false,
        }
    }
}

/// Parse `WIDTHxHEIGHT` resolution flag (e.g. `1920x1080`).
pub fn parse_resolution(raw: &str) -> Result<[u32; 2]> {
    let lower = raw.trim().to_ascii_lowercase();
    let (w_str, h_str) = lower
        .split_once('x')
        .with_context(|| format!("--res expects WxH (got `{raw}`)"))?;
    let w: u32 = w_str
        .parse()
        .with_context(|| format!("invalid width in `{raw}`"))?;
    let h: u32 = h_str
        .parse()
        .with_context(|| format!("invalid height in `{raw}`"))?;
    ensure!(
        (64..=8192).contains(&w) && (64..=8192).contains(&h),
        "--res dimensions must be in 64..=8192 (got {w}x{h})"
    );
    Ok([w, h])
}

impl Options {
    pub fn parse() -> Result<Self> {
        let mut opts = Self::default();
        let mut args = std::env::args().skip(1);
        while let Some(arg) = args.next() {
            let mut value = |flag: &str| {
                args.next()
                    .with_context(|| format!("{flag} requires a value"))
            };
            match arg.as_str() {
                "-h" | "--help" => {
                    opts.show_help = true;
                    return Ok(opts);
                }
                "--headless" => opts.headless = true,
                "--benchmark" => {
                    opts.benchmark = true;
                    opts.headless = true;
                }
                "--switch-test" => {
                    opts.switch_test = true;
                    opts.headless = true;
                }
                "--scenario" => {
                    let raw = value("--scenario")?;
                    if raw.eq_ignore_ascii_case("all") {
                        opts.scenarios = ScenarioId::ALL.to_vec();
                    } else {
                        let id = ScenarioId::from_key(&raw).with_context(|| {
                            format!(
                                "unknown scenario `{raw}`; expected all|overdraw-foliage|virtual-terrain|many-lights|pbr-materials"
                            )
                        })?;
                        opts.scenarios = vec![id];
                    }
                }
                "--method" => {
                    let raw = value("--method")?;
                    let method = RenderMethod::from_key(&raw).with_context(|| {
                        let keys: Vec<&str> = RenderMethod::all_available()
                            .iter()
                            .map(|m| m.key())
                            .collect();
                        format!(
                            "unknown or uncompiled method `{raw}`; available: {}",
                            keys.join(", ")
                        )
                    })?;
                    opts.method = Some(method);
                }
                "--res" => opts.resolution = parse_resolution(&value("--res")?)?,
                "--res-sweep" => opts.res_sweep = true,
                "--lights" => {
                    opts.lights = value("--lights")?.parse::<usize>()?.min(2048);
                }
                "--frames" => {
                    opts.frames = value("--frames")?.parse()?;
                    opts.frames_explicit = true;
                }
                "--warmup" => opts.warmup = value("--warmup")?.parse()?,
                "--rounds" => opts.rounds = value("--rounds")?.parse::<u32>()?.max(1),
                "--moving" => opts.moving = true,
                "--clouds" => opts.clouds = Some(value("--clouds")?),
                "--output" => opts.output = Some(value("--output")?),
                "--json" => opts.json = Some(value("--json")?),
                "--vsync" => opts.vsync = true,
                "--no-vsync" => opts.vsync = false,
                "--port" => opts.port = Some(value("--port")?.parse()?),
                other => bail!("unknown option `{other}` (use --help)"),
            }
        }
        ensure!(opts.frames > 0, "--frames must be positive");
        if opts.clouds.is_some() {
            ensure!(
                opts.scenarios == [ScenarioId::OverdrawFoliage]
                    && !opts.switch_test
                    && opts.method.unwrap_or_default() == RenderMethod::Hybrid,
                "--clouds needs --scenario overdraw-foliage and --method hybrid"
            );
            opts.method.get_or_insert(RenderMethod::Hybrid);
        }
        Ok(opts)
    }
}

pub fn print_help() {
    println!("--clouds FILE: cached sky for --scenario overdraw-foliage (B toggles it)");
    let keys: Vec<&str> = RenderMethod::all_available()
        .iter()
        .map(|m| m.key())
        .collect();
    println!(
        "Vela Render Methods Showcase & Benchmark\n\
         \n\
         Options:\n\
           --headless                 Run offscreen without opening a window\n\
           --benchmark                Run multi-scenario x multi-method benchmark + switch test\n\
           --switch-test              Run frame-by-frame real-time switching stress test\n\
           --scenario <name>          all | overdraw-foliage | virtual-terrain | many-lights | pbr-materials\n\
           --method <key>             Filter/select method ({})\n\
           --res <WxH>                Viewport resolution (default 1280x720)\n\
           --res-sweep                Sweep 1280x720, 1920x1080, 2560x1440 in --benchmark\n\
           --lights <N>               Local light count for many-lights (default 256)\n\
           --frames <N>               Measured frames per variant (default 60)\n\
           --warmup <N>               Warmup frames per variant (default 15)\n\
           --rounds <N>               Turns the frames of a variant are split into (default 6)\n\
           --moving                   Orbit camera during benchmark\n\
           --output <path.ppm|.png>   Save headless rendered frame\n\
           --json <path.json>         Export structured benchmark JSON report\n\
           --vsync                    Enable VSync in interactive window\n\
           --port <N>                 DevTools HTTP/MCP port\n\
         \n\
         Interactive Keys:\n\
           1..2 / Tab / N             Select or cycle RenderMethod (Hybrid Exact / Forward+)\n\
           S                          Cycle benchmark scenario\n\
           R                          Cycle HybridResolve (Auto / Fragment / Compute)\n\
           H                          Toggle Hybrid solid HSR prepass\n\
           M                          Toggle Forward+ MSAA (1x / 4x)\n\
           Space                      Pause / resume camera orbit\n\
           U                          Toggle HUD overlay\n\
           Esc                        Quit",
        keys.join(", ")
    );
}

/// Cycle `HybridResolve` for the `R` interactive key.
pub const fn next_hybrid_resolve(r: HybridResolve) -> HybridResolve {
    match r {
        HybridResolve::Auto => HybridResolve::Fragment,
        HybridResolve::Fragment => HybridResolve::Compute,
        HybridResolve::Compute => HybridResolve::Auto,
    }
}

/// Short display label for a [`HybridResolve`] setting.
pub const fn hybrid_resolve_label(r: HybridResolve) -> &'static str {
    match r {
        HybridResolve::Auto => "auto",
        HybridResolve::Fragment => "fragment",
        HybridResolve::Compute => "compute",
    }
}

/// Step through [`RenderMethod::all_available()`] by `delta` (`+1` or `-1`).
pub fn cycle_method(current: RenderMethod, delta: isize) -> RenderMethod {
    let all = RenderMethod::all_available();
    let idx = all.iter().position(|&m| m == current).unwrap_or(0) as isize;
    let next = (idx + delta).rem_euclid(all.len().max(1) as isize) as usize;
    all[next]
}

/// Interactive window host wired with `Hud` and `LiveBridge` DevTools.
pub struct Demo {
    pub device: w::Device,
    pub queue: w::Queue,
    pub format: w::TextureFormat,
    pub size: [u32; 2],
    pub pipe: LightingPipeline,
    pub spare_clouds: Option<vela::lighting::gpu_surface::SurfaceState>,
    pub clouds_enabled: bool,
    pub hud: Hud,
    pub scenario: BuiltScenario,
    pub scenario_cfg: ScenarioConfig,
    pub method: RenderMethod,
    pub render_config: RenderMethodConfig,
    pub orbit_angle: f32,
    pub paused: bool,
    pub show_hud: bool,
    pub time: Time,
    pub frames: FrameTimes<120>,
    pub hud_buf: String,
    pub devtools: LiveBridge,
}

impl Demo {
    pub fn new(
        adapter: &w::Adapter,
        format: w::TextureFormat,
        size: [u32; 2],
        opts: &Options,
    ) -> Result<Self> {
        let (device, queue) = gpu::block_on(gpu::request_device(adapter))?;
        let mut pipe = LightingPipeline::new(&device, &queue, format, size[0], size[1], 2048);
        let scenario_cfg = ScenarioConfig {
            local_lights: opts.lights,
            ..Default::default()
        };
        let initial_scenario = opts
            .scenarios
            .first()
            .copied()
            .unwrap_or(ScenarioId::OverdrawFoliage);
        let scenario = build_scenario(initial_scenario, scenario_cfg, &mut pipe, &queue)?;
        outdoor_fields::install(&mut pipe, &queue, None, opts.clouds.as_deref())?;
        let method = opts.method.unwrap_or_default();
        let render_config = RenderMethodConfig::default();
        pipe.settings.render_method = method;
        pipe.settings.render_config = render_config;

        let mut hud = Hud::new(&device, format);
        hud.glyphs.reserve(2048);
        let mut devtools =
            LiveBridge::start(90, opts.port, opts.headless, Duration::from_millis(250))?;
        devtools.pause_on_edit = false;

        Ok(Self {
            device,
            queue,
            format,
            size,
            pipe,
            spare_clouds: None,
            clouds_enabled: opts.clouds.is_some(),
            hud,
            orbit_angle: scenario.orbit.initial_angle,
            scenario,
            scenario_cfg,
            method,
            render_config,
            paused: false,
            show_hud: true,
            time: Time::default(),
            frames: FrameTimes::default(),
            hud_buf: String::with_capacity(512),
            devtools,
        })
    }

    pub fn set_method(&mut self, method: RenderMethod) {
        self.method = method;
        self.pipe.settings.render_method = method;
        self.pipe.settings.render_config = self.render_config;
    }

    pub fn switch_scenario(&mut self, next_id: ScenarioId) -> Result<()> {
        let mut pipe = LightingPipeline::new(
            &self.device,
            &self.queue,
            self.format,
            self.size[0],
            self.size[1],
            2048,
        );
        let scenario = build_scenario(next_id, self.scenario_cfg, &mut pipe, &self.queue)?;
        pipe.settings.render_method = self.method;
        pipe.settings.render_config = self.render_config;
        self.orbit_angle = scenario.orbit.initial_angle;
        // Same device, layout and target format; only the group
        // references the old renderer's screen textures.
        if let Some(state) = self.pipe.renderer.surface.take() {
            self.spare_clouds = Some(state);
        }
        if next_id == ScenarioId::OverdrawFoliage
            && self.clouds_enabled
            && let Some(mut state) = self.spare_clouds.take()
        {
            state.group = None;
            pipe.renderer.surface = Some(state);
        }
        self.scenario = scenario;
        self.pipe = pipe;
        Ok(())
    }

    pub fn draw_frame(&mut self, target: &w::TextureView, dt: Duration) -> Result<()> {
        let (step, _) = self
            .devtools
            .poll_command(&mut self.scenario.scene, &mut self.paused);
        self.frames.record(dt);
        self.time.delta = dt;
        self.time.elapsed += dt;
        self.time.frame += 1;

        if !self.paused || step {
            self.orbit_angle += self.scenario.orbit.speed * dt.as_secs_f32();
            set_orbit_camera(
                &mut self.scenario.scene,
                self.scenario.camera,
                &self.scenario.orbit,
                self.orbit_angle,
            )?;
        }

        self.pipe.settings.render_method = self.method;
        self.pipe.settings.render_config = self.render_config;

        let fps = self.frames.summary().fps;
        let timings = self.pipe.extractor.telemetry.timings;
        let gpu_ms = timings.total_ms();
        let stats = self.pipe.renderer.render_stats;
        let show_hud = self.show_hud;
        let hud = &mut self.hud;
        let hud_buf = &mut self.hud_buf;
        let device = &self.device;
        let queue = &self.queue;
        let sc_label = self.scenario.id.label();
        let method = self.method;
        let cfg = self.render_config;
        let paused = self.paused;
        let mesh_count = self.scenario.mesh_count;
        let tri_count = self.scenario.triangle_count;
        let light_count = self.scenario.local_light_count;

        self.pipe.render_with(
            queue,
            &mut self.scenario.scene,
            self.scenario.camera,
            target,
            |encoder| {
                if !show_hud {
                    return;
                }
                let sz = target.texture().size();
                hud.begin(sz.width, sz.height);
                let panel_w = (sz.width.saturating_sub(24)).min(1060) as f32;
                hud.rect([12.0, 10.0, panel_w, 102.0], [10, 14, 22, 210]);

                hud_buf.clear();
                let _ = write!(
                    hud_buf,
                    "Scenario: {sc_label} | Method: {} [{}] | {fps:.0} FPS | GPU {} | {}x{}",
                    method.label(),
                    method.key(),
                    gpu_ms.map_or_else(|| "--".into(), |m| format!("{m:.2}ms")),
                    sz.width,
                    sz.height,
                );
                hud.text([22.0, 18.0], 1.0, [245, 240, 228, 255], hud_buf);

                let shd = sum_opts([timings.shadows_ms, timings.local_shadows_ms]);
                let pre = sum_opts([
                    timings.prepass_ms,
                    timings.prepass_late_ms,
                    timings.occlusion_early_ms,
                    timings.pyramid_ms,
                    timings.occlusion_late_ms,
                ]);
                let rays = sum_opts([timings.god_rays_ms, timings.froxel_fog_ms]);
                let aa = sum_opts([timings.tonemap_ms, timings.mip_blur_ms, timings.post_ms]);
                hud_buf.clear();
                let fmt = |o: Option<f64>| o.map_or_else(|| "--".into(), |v| format!("{v:.2}"));
                let _ = write!(
                    hud_buf,
                    "GPU Stages (ms): Shd {}  Pre {}  Grid {}  AO {}  Cnt {}  Rays {}  Lit {}  AA {}",
                    fmt(shd),
                    fmt(pre),
                    fmt(timings.light_grid_ms),
                    fmt(timings.gtao_ms),
                    fmt(timings.contact_ms),
                    fmt(rays),
                    fmt(timings.lighting_ms),
                    fmt(aa),
                );
                hud.text([22.0, 36.0], 1.0, [160, 224, 245, 255], hud_buf);

                hud_buf.clear();
                let _ = write!(
                    hud_buf,
                    "Est B/px: {} | Resolve: {} | HSR: {} | MSAA: {}x | Meshes: {} | Tris: {} | Lights: {} | Orbit: {}",
                    stats.gbuffer_bytes_per_px,
                    hybrid_resolve_label(cfg.hybrid.resolve),
                    if cfg.hybrid.enable_solid_hsr {
                        "ON"
                    } else {
                        "OFF"
                    },
                    cfg.forward_plus.msaa_samples,
                    mesh_count,
                    tri_count,
                    light_count,
                    if paused { "PAUSED" } else { "ON" },
                );
                hud.text([22.0, 54.0], 1.0, [215, 218, 224, 255], hud_buf);

                let mut x_cursor = 22.0_f32;
                for (idx, &m) in RenderMethod::all_available().iter().enumerate() {
                    hud_buf.clear();
                    let _ = write!(hud_buf, "[{}] {}  ", idx + 1, m.key());
                    let color = if m == method {
                        [255, 214, 96, 255]
                    } else {
                        [150, 158, 170, 255]
                    };
                    hud.text([x_cursor, 72.0], 1.0, color, hud_buf);
                    x_cursor += hud_buf.len() as f32 * 8.0;
                }

                hud.text(
                    [22.0, 90.0],
                    1.0,
                    [170, 176, 188, 255],
                    "Keys: 1-2/Tab/N Method | S Scenario | R Resolve | H HSR | M MSAA 1x/4x | Space Orbit | U HUD | Esc Quit",
                );
                hud.render_overlay(encoder, device, queue, target);
            },
        )?;

        let live_target = LiveTarget {
            scene: &self.scenario.scene,
            time: self.time,
            camera: self.scenario.camera,
            view: &self.pipe.list,
            paused: self.paused,
        };
        let wall_ms = dt.as_secs_f64() * 1000.0;
        let vis_lights = self.pipe.extractor.telemetry.visible_local_lights;
        self.devtools.publish(&live_target, |frame| {
            frame.sample.wall_ms = wall_ms;
            frame.sample.render_ms = gpu_ms.unwrap_or_default();
            frame
                .metric("Application", "Vela Render Methods")
                .metric("Scenario", self.scenario.id.key())
                .metric("Render method", self.method.label())
                .metric("Render method key", self.method.key())
                .metric(
                    "Hybrid resolve",
                    hybrid_resolve_label(self.render_config.hybrid.resolve),
                )
                .metric(
                    "Hybrid solid HSR",
                    self.render_config.hybrid.enable_solid_hsr,
                )
                .metric("Used tile compute", stats.used_tile_compute)
                .metric("Used solid HSR", stats.used_solid_hsr)
                .metric(
                    "Forward+ MSAA",
                    self.render_config.forward_plus.msaa_samples,
                )
                .metric("Est G-buffer B/px", stats.gbuffer_bytes_per_px)
                .metric("Meshes", self.scenario.mesh_count)
                .metric("Triangles", self.scenario.triangle_count)
                .metric("Visible local lights", vis_lights)
                .metric("GPU Total (ms)", gpu_ms)
                .metric("GPU Prepass (ms)", timings.prepass_ms)
                .metric("GPU Lighting (ms)", timings.lighting_ms)
                .metric("GPU Shadows (ms)", timings.shadows_ms)
                .metric("GPU LightGrid (ms)", timings.light_grid_ms)
                .metric("GPU GTAO (ms)", timings.gtao_ms)
                .metric("GPU Contact (ms)", timings.contact_ms)
                .metric("GPU Tonemap (ms)", timings.tonemap_ms);
        });
        Ok(())
    }
}

impl WindowHost for Demo {
    fn device(&self) -> &w::Device {
        &self.device
    }

    fn queue(&self) -> &w::Queue {
        &self.queue
    }

    fn inspector(&mut self) -> Option<&mut Inspector> {
        Some(&mut self.devtools.inspector)
    }

    fn draw(&mut self, tick: FrameTick<'_>) -> Result<()> {
        self.size = tick.size;
        self.draw_frame(tick.target, tick.dt)
    }

    fn resize(&mut self, size: [u32; 2]) {
        self.size = size;
    }

    fn event(&mut self, events: &ActiveEventLoop, event: WindowEvent, _: [u32; 2]) -> Result<()> {
        let WindowEvent::KeyboardInput { event, .. } = event else {
            return Ok(());
        };
        if !event.state.is_pressed() || event.repeat {
            return Ok(());
        }
        match event.logical_key.as_ref() {
            Key::Named(NamedKey::Escape) => events.exit(),
            Key::Named(NamedKey::Space) => self.paused = !self.paused,
            Key::Named(NamedKey::Tab) => self.set_method(cycle_method(self.method, 1)),
            Key::Character("u" | "U") => self.show_hud = !self.show_hud,
            Key::Character("b" | "B") if self.scenario.id == ScenarioId::OverdrawFoliage => {
                std::mem::swap(&mut self.spare_clouds, &mut self.pipe.renderer.surface);
                self.clouds_enabled = self.pipe.renderer.surface.is_some();
            }
            Key::Character("n" | "N") => self.set_method(cycle_method(self.method, 1)),
            Key::Character("s" | "S") => self.switch_scenario(self.scenario.id.next())?,
            Key::Character("r" | "R") => {
                self.render_config.hybrid.resolve =
                    next_hybrid_resolve(self.render_config.hybrid.resolve);
                self.pipe.settings.render_config = self.render_config;
            }
            Key::Character("h" | "H") => {
                self.render_config.hybrid.enable_solid_hsr =
                    !self.render_config.hybrid.enable_solid_hsr;
                self.pipe.settings.render_config = self.render_config;
            }
            Key::Character("m" | "M") => {
                self.render_config.forward_plus.msaa_samples =
                    if self.render_config.forward_plus.msaa_samples == 4 {
                        1
                    } else {
                        4
                    };
                self.pipe.settings.render_config = self.render_config;
            }
            Key::Character(ch) if ch.len() == 1 => {
                if let Some(byte) = ch.as_bytes().first().copied()
                    && (b'1'..=b'9').contains(&byte)
                {
                    let idx = (byte - b'1') as usize;
                    if let Some(&picked) = RenderMethod::all_available().get(idx) {
                        self.set_method(picked);
                    }
                }
            }
            _ => (),
        }
        Ok(())
    }
}

/// Acquire a high-performance wgpu adapter + device + queue for headless runs.
pub fn request_headless_gpu() -> Result<(w::Adapter, w::Device, w::Queue)> {
    let instance = w::Instance::new(gpu::instance_descriptor());
    let adapter = gpu::block_on(instance.request_adapter(&w::RequestAdapterOptions {
        power_preference: w::PowerPreference::HighPerformance,
        ..Default::default()
    }))?;
    let (device, queue) = gpu::block_on(gpu::request_device(&adapter))?;
    Ok((adapter, device, queue))
}

/// Render a single headless scenario/method and optionally save `--output <path.ppm|.png>`.
pub fn run_headless_single(gpu: GpuCtx<'_>, opts: &Options) -> Result<()> {
    let scenario_id = opts
        .scenarios
        .first()
        .copied()
        .unwrap_or(ScenarioId::OverdrawFoliage);
    let method = opts.method.unwrap_or_default();
    let scenario_cfg = ScenarioConfig {
        local_lights: opts.lights,
        ..Default::default()
    };
    let mut pipe = LightingPipeline::new(
        gpu.device,
        gpu.queue,
        gpu.format,
        opts.resolution[0],
        opts.resolution[1],
        2048,
    );
    pipe.renderer.temporal_jitter = false;
    let mut built = build_scenario(scenario_id, scenario_cfg, &mut pipe, gpu.queue)?;
    outdoor_fields::install(&mut pipe, gpu.queue, None, opts.clouds.as_deref())?;
    pipe.settings.render_method = method;

    let (tex, view) = create_offscreen_target(gpu.device, gpu.format, opts.resolution);
    let frames = if opts.frames_explicit {
        opts.frames
    } else {
        10
    };
    let mut angle = built.orbit.initial_angle;
    let mut last_ms = 0.0_f64;

    for _ in 0..frames {
        if opts.moving {
            angle += built.orbit.speed * (1.0 / 60.0);
            set_orbit_camera(&mut built.scene, built.camera, &built.orbit, angle)?;
        }
        let t0 = Instant::now();
        pipe.render(gpu.queue, &mut built.scene, built.camera, &view)?;
        gpu.device.poll(w::PollType::wait_indefinitely())?;
        last_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }

    let timings = pipe.renderer.poll_timings();
    println!(
        "Rendered `{}` with `{}` ({}x{}, {} frames): last {:.2} ms, GPU {:?} ms",
        scenario_id.key(),
        method.key(),
        opts.resolution[0],
        opts.resolution[1],
        frames,
        last_ms,
        timings.total_ms(),
    );

    if let Some(path) = &opts.output {
        if path.ends_with(".ppm") {
            let mut scratch = ReadbackScratch::default();
            let mut rgba = Vec::new();
            let (w, h) = scratch.read_rgba8(gpu.device, gpu.queue, &tex, &mut rgba)?;
            save_ppm_rgba(path, w, h, &rgba)?;
        } else {
            vela::devtools::readback::save_image(gpu.device, gpu.queue, &tex, path)?;
        }
        println!("Saved headless frame to `{path}`.");
    }
    Ok(())
}

pub fn main() -> Result<()> {
    let opts = Options::parse()?;
    if opts.show_help {
        print_help();
        return Ok(());
    }

    if !opts.headless && opts.output.is_none() {
        let config = WindowConfig {
            title: "Vela / Render Methods Showcase".into(),
            size: opts.resolution,
            vsync: opts.vsync,
            frames: opts.frames_explicit.then_some(opts.frames),
            ..Default::default()
        };
        return run_window_with(config, move |adapter, format, size| {
            Demo::new(adapter, format, size, &opts)
        });
    }

    let (adapter, device, queue) = request_headless_gpu()?;
    let format = w::TextureFormat::Rgba8UnormSrgb;
    let gpu_ctx = GpuCtx {
        device: &device,
        queue: &queue,
        format,
    };

    if opts.benchmark {
        let resolutions = if opts.res_sweep {
            RES_SWEEP.to_vec()
        } else {
            vec![opts.resolution]
        };
        let bench_cfg = BenchConfig {
            scenarios: opts.scenarios,
            resolutions,
            clouds: opts.clouds,
            method_filter: opts.method,
            scenario_cfg: ScenarioConfig {
                local_lights: opts.lights,
                ..Default::default()
            },
            warmup: opts.warmup,
            frames: opts.frames,
            rounds: opts.rounds,
            moving: opts.moving,
            run_switch_test: true,
            json_path: opts.json,
        };
        bench::run_suite(&adapter, gpu_ctx, &bench_cfg)?;
        return Ok(());
    }

    if opts.switch_test {
        let scenario = opts
            .scenarios
            .first()
            .copied()
            .unwrap_or(ScenarioId::OverdrawFoliage);
        let res = bench::run_switch_stress_test(
            gpu_ctx,
            scenario,
            ScenarioConfig {
                local_lights: opts.lights,
                ..Default::default()
            },
            opts.resolution,
        )?;
        report::print_switch_result(&res);
        return Ok(());
    }

    run_headless_single(gpu_ctx, &opts)
}
