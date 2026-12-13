//! Shared visual GPU window + live HUD runner for desktop examples.
#[path = "readback.rs"]
pub mod readback;

use anyhow::{Context, Result};
use std::{
    fmt::Write,
    sync::Arc,
    time::{Duration, Instant},
};
use vela::{
    diagnostics::FrameTimes,
    gpu::{self, wgpu as w},
    hud::Hud,
    prelude::*,
    winit::{
        application::ApplicationHandler,
        dpi::PhysicalSize,
        event::WindowEvent,
        event_loop::{ActiveEventLoop, EventLoop},
        keyboard::{Key, NamedKey},
        window::{Window, WindowId},
    },
};

pub struct GuiConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub shadow_size: u32,
    pub clear: Vec3,
    pub frames: Option<u32>,
    pub capture_path: Option<String>,
}

pub struct FrameInfo {
    pub light: Light,
    pub hud_lines: String,
}

pub trait GuiScene {
    fn step(&mut self, dt: Duration, width: u32, height: u32, paused: bool) -> Result<FrameInfo>;
    fn view(&self) -> &RenderList;
    fn shadows(&self) -> Option<&RenderList> {
        None
    }
}

pub fn pick_present_mode(modes: &[w::PresentMode]) -> w::PresentMode {
    for pref in [
        w::PresentMode::Immediate,
        w::PresentMode::Mailbox,
        w::PresentMode::AutoNoVsync,
    ] {
        if modes.contains(&pref) {
            return pref;
        }
    }
    w::PresentMode::Fifo
}

struct Session<S: GuiScene> {
    cfg: GuiConfig,
    scene: S,
    window: Arc<Window>,
    surface: w::Surface<'static>,
    config: w::SurfaceConfiguration,
    device: w::Device,
    queue: w::Queue,
    depth: w::TextureView,
    renderer: gpu::Renderer,
    hud: Hud,
    timer: Option<gpu::PassTimer>,
    gpu_ms: Option<f64>,
    frames: FrameTimes,
    last: Option<Instant>,
    paused: bool,
    show_hud: bool,
    capture_next: bool,
    rendered: u32,
    status: String,
}

impl<S: GuiScene> Session<S> {
    fn new(events: &ActiveEventLoop, cfg: GuiConfig, scene: S) -> Result<Self> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_inner_size(PhysicalSize::new(cfg.width, cfg.height))
                    .with_title(format!(
                        "Vela · {} | Space: pause | H: HUD | Esc: quit",
                        cfg.title
                    )),
            )?,
        );
        let instance = w::Instance::new(w::InstanceDescriptor::new_with_display_handle(Box::new(
            events.owned_display_handle(),
        )));
        let surface = instance.create_surface(window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            power_preference: w::PowerPreference::HighPerformance,
            ..Default::default()
        }))?;
        let req = adapter.features() & w::Features::TIMESTAMP_QUERY;
        let (device, queue) = pollster::block_on(adapter.request_device(&w::DeviceDescriptor {
            required_features: req,
            ..Default::default()
        }))?;
        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .context("no surface config")?;
        config.format = caps
            .formats
            .iter()
            .copied()
            .find(w::TextureFormat::is_srgb)
            .context("sRGB surface needed")?;
        config.present_mode = pick_present_mode(&caps.present_modes);
        surface.configure(&device, &config);
        let depth = gpu::depth_texture(&device, config.width, config.height);
        let renderer = gpu::Renderer::new(&device, config.format, cfg.shadow_size.max(1));
        let hud = Hud::new(&device, config.format);
        let timer = gpu::PassTimer::new(&device, &queue);
        window.request_redraw();
        Ok(Self {
            cfg,
            scene,
            window,
            surface,
            config,
            device,
            queue,
            depth,
            renderer,
            hud,
            timer,
            gpu_ms: None,
            frames: FrameTimes::default(),
            last: None,
            paused: false,
            show_hud: true,
            capture_next: false,
            rendered: 0,
            status: String::new(),
        })
    }

    fn resize(&mut self) {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.device, &self.config);
        self.depth = gpu::depth_texture(&self.device, size.width, size.height);
        self.window.request_redraw();
    }

    fn draw(&mut self, events: &ActiveEventLoop) -> Result<()> {
        use w::CurrentSurfaceTexture::*;
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        let frame = match self.surface.get_current_texture() {
            Success(f) | Suboptimal(f) => f,
            Outdated | Lost => {
                self.resize();
                return Ok(());
            }
            Timeout | Occluded => {
                self.window.request_redraw();
                return Ok(());
            }
            Validation => anyhow::bail!("surface validation failed"),
        };
        let now = Instant::now();
        let elapsed = self.last.replace(now).map(|p| now - p);
        if let Some(dt) = elapsed {
            self.frames.record(dt);
        }
        let dt = elapsed.unwrap_or_else(|| Duration::from_secs_f64(1.0 / 60.0));
        let info = self
            .scene
            .step(dt, self.config.width, self.config.height, self.paused)?;
        if let Some(ms) = self.timer.as_mut().and_then(gpu::PassTimer::take_ms) {
            self.gpu_ms = Some(ms);
        }
        self.renderer.prepare(
            &self.queue,
            self.scene.view(),
            info.light,
            self.scene.shadows(),
        )?;
        self.build_hud(&info.hud_lines)?;

        let target = frame.texture.create_view(&Default::default());
        let mut encoder = self.device.create_command_encoder(&Default::default());
        self.renderer.draw_shadows(&mut encoder);
        {
            let ts = self.timer.as_ref().and_then(gpu::PassTimer::writes);
            let mut pass =
                gpu::begin_pass_fast(&mut encoder, &target, &self.depth, self.cfg.clear, ts);
            self.renderer.draw(&mut pass);
            if self.show_hud {
                self.hud.draw(&self.device, &self.queue, &mut pass);
            }
        }
        if let Some(timer) = &mut self.timer {
            timer.resolve(&mut encoder);
        }
        self.queue.submit([encoder.finish()]);
        self.window.pre_present_notify();
        self.queue.present(frame);

        if self.capture_next {
            self.capture_next = false;
            let path = self
                .cfg
                .capture_path
                .clone()
                .unwrap_or_else(|| "capture.ppm".into());
            self.capture_offscreen(info.light, &path)?;
        }

        self.rendered += 1;
        if self.cfg.frames == Some(self.rendered) {
            events.exit();
        } else {
            self.window.request_redraw();
        }
        Ok(())
    }

    fn capture_offscreen(&mut self, light: Light, path: &str) -> Result<()> {
        let (width, height) = (self.config.width, self.config.height);
        let format = w::TextureFormat::Rgba8UnormSrgb;
        let tex = self.device.create_texture(&w::TextureDescriptor {
            label: Some("gui capture"),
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
        let view = tex.create_view(&Default::default());
        let depth = gpu::depth_texture(&self.device, width, height);
        let mut off = gpu::Renderer::new(&self.device, format, self.cfg.shadow_size.max(1));
        off.prepare(&self.queue, self.scene.view(), light, self.scene.shadows())?;
        let mut enc = self.device.create_command_encoder(&Default::default());
        off.draw_shadows(&mut enc);
        off.draw(&mut gpu::begin_pass(
            &mut enc,
            &view,
            &depth,
            self.cfg.clear,
        ));
        self.queue.submit([enc.finish()]);
        readback::save(&self.device, &self.queue, &tex, path)
    }

    fn build_hud(&mut self, extra: &str) -> std::fmt::Result {
        if !self.show_hud {
            return Ok(());
        }
        let s = self.frames.summary();
        let gpu_str = self
            .gpu_ms
            .map_or_else(|| "n/a".into(), |m| format!("{m:.2} ms"));
        self.status.clear();
        writeln!(
            self.status,
            "{:6.1} FPS   {:5.2} ms   P95 {:5.2}   GPU {gpu_str}",
            s.fps, s.mean_ms, s.p95_ms
        )?;
        write!(self.status, "{extra}")?;
        let lines = self.status.lines().count().max(2) as f32;
        let (w_px, h_px) = (self.config.width, self.config.height);
        let scale = if w_px >= 1200 && h_px >= 680 {
            2.0
        } else {
            1.0
        };
        let h_box = (44.0 + lines * 11.5) * scale;
        let hud = &mut self.hud;
        hud.begin(w_px, h_px);
        let cyan = [56, 224, 255, 255];
        hud.rect([8.0, 8.0, 390.0 * scale, h_box], [2, 6, 16, 212]);
        hud.rect([8.0, 8.0, 2.5 * scale, h_box], cyan);
        let x = 8.0 + 9.0 * scale;
        hud.text(
            [x, 8.0 + 7.0 * scale],
            scale,
            cyan,
            &format!("VELA / {}", self.cfg.title.to_ascii_uppercase()),
        );
        for (i, ms) in self.frames.history().enumerate() {
            let bh = (ms as f32 * 0.9).round().clamp(1.0, 18.0);
            hud.rect(
                [
                    x + (i as f32 * 2.5).floor() * scale,
                    8.0 + (34.0 - bh) * scale,
                    2.0 * scale,
                    bh * scale,
                ],
                if ms > 16.67 {
                    [255, 148, 42, 255]
                } else {
                    cyan
                },
            );
        }
        hud.text(
            [x, 8.0 + 40.0 * scale],
            scale,
            [218, 242, 255, 255],
            &self.status,
        );
        Ok(())
    }
}

struct Host<S: GuiScene> {
    initial: Option<(GuiConfig, S)>,
    session: Option<Session<S>>,
    error: Option<anyhow::Error>,
}

impl<S: GuiScene> ApplicationHandler for Host<S> {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        let Some((cfg, scene)) = self.initial.take() else {
            return;
        };
        match Session::new(events, cfg, scene) {
            Ok(s) => self.session = Some(s),
            Err(e) => {
                self.error = Some(e);
                events.exit();
            }
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(s) = &mut self.session else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Resized(_) => s.resize(),
            WindowEvent::KeyboardInput { event, .. }
                if event.state.is_pressed() && !event.repeat =>
            {
                match event.logical_key {
                    Key::Named(NamedKey::Escape) => events.exit(),
                    Key::Named(NamedKey::Space) => s.paused = !s.paused,
                    Key::Character(c) => match c.to_ascii_lowercase().as_str() {
                        "h" => s.show_hud = !s.show_hud,
                        "c" => s.capture_next = true,
                        _ => {}
                    },
                    _ => {}
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = s.draw(events) {
                    self.error = Some(e);
                    events.exit();
                }
            }
            _ => {}
        }
    }
}

pub fn run<S: GuiScene + 'static>(cfg: GuiConfig, scene: S) -> Result<()> {
    let mut host = Host {
        initial: Some((cfg, scene)),
        session: None,
        error: None,
    };
    EventLoop::new()?.run_app(&mut host)?;
    match host.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}
