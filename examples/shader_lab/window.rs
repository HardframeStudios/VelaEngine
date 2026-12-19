//! Interactive uncapped-FPS desktop window for `examples/shaders.rs`.

use crate::{HEIGHT, Options, ShaderLab, ViewMode, WIDTH, controls::Action};
use anyhow::{Context, Result};
use std::{sync::Arc, time::Instant};
use vela::{
    gpu::{pick_present_mode, wgpu as w},
    winit::{
        application::ApplicationHandler,
        dpi::PhysicalSize,
        event::{MouseButton, MouseScrollDelta, WindowEvent},
        event_loop::{ActiveEventLoop, EventLoop},
        keyboard::{Key, NamedKey},
        window::{Window, WindowId},
    },
};

pub struct Session {
    pub window: Arc<Window>,
    pub surface: w::Surface<'static>,
    pub config: w::SurfaceConfiguration,
    pub modes: Vec<w::PresentMode>,
    pub lab: ShaderLab,
    pub report: Instant,
    pub rendered: u32,
    pub pacer: vela::pacing::FramePacer,
}

impl Session {
    pub fn new(events: &ActiveEventLoop, opts: Options) -> Result<Self> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_inner_size(PhysicalSize::new(WIDTH, HEIGHT))
                    .with_title("Aurelia  /  Vela Shader Lab"),
            )?,
        );
        let mut descriptor =
            w::InstanceDescriptor::new_with_display_handle(Box::new(events.owned_display_handle()));
        descriptor.flags = vela::gpu::instance_flags();
        let instance = w::Instance::new(descriptor);
        let surface = instance.create_surface(window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            power_preference: w::PowerPreference::HighPerformance,
            ..Default::default()
        }))?;
        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .context("no surface config")?;
        #[cfg(feature = "devtools-capture")]
        {
            config.usage |= caps.usages & w::TextureUsages::COPY_SRC;
        }
        config.format = caps
            .formats
            .iter()
            .copied()
            .find(w::TextureFormat::is_srgb)
            .context("sRGB surface needed")?;
        config.present_mode = pick_present_mode(&caps.present_modes, opts.vsync);
        let mut lab = ShaderLab::new(opts, &adapter, config.format, config.width, config.height)?;
        lab.present_label = format!("{:?}", config.present_mode);
        surface.configure(&lab.device, &config);
        window.request_redraw();
        Ok(Self {
            window,
            surface,
            config,
            modes: caps.present_modes,
            lab,
            report: Instant::now(),
            rendered: 0,
            pacer: vela::pacing::FramePacer::new(),
        })
    }

    pub fn resize(&mut self) {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.lab.device, &self.config);
        self.lab.resize(size.width, size.height);
        self.window.request_redraw();
    }

    pub fn draw(&mut self, events: &ActiveEventLoop) -> Result<()> {
        use w::CurrentSurfaceTexture::*;
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        let frame = match self.surface.get_current_texture() {
            Success(frame) | Suboptimal(frame) => frame,
            Outdated | Lost => {
                self.resize();
                return Ok(());
            }
            Timeout | Occluded => {
                self.pacer.starved(&self.window);
                return Ok(());
            }
            Validation => anyhow::bail!("surface validation failed"),
        };
        let view = frame.texture.create_view(&Default::default());
        self.lab
            .draw(&view, self.config.width, self.config.height, false)?;
        self.window.pre_present_notify();
        #[cfg(feature = "devtools-capture")]
        self.lab.dt_bridge.inspector.capture_surface(
            &self.lab.device,
            &self.lab.queue,
            &frame.texture,
        );
        self.lab.queue.present(frame);
        self.rendered += 1;
        let done = self.lab.opts.frames == Some(self.rendered);
        if self.report.elapsed().as_secs() >= 3 || done {
            println!("{}", self.lab.status);
            self.report = Instant::now();
        }
        if done {
            events.exit();
        } else {
            self.pacer.presented(&self.window, self.lab.opts.vsync);
        }
        Ok(())
    }

    pub fn key(&mut self, events: &ActiveEventLoop, key: Key, repeat: bool) {
        let d = &mut self.lab;
        match key {
            Key::Named(NamedKey::Escape) => events.exit(),
            Key::Named(NamedKey::ArrowLeft) => {
                d.camera_override = false;
                d.gallery.orbit -= 0.08;
            }
            Key::Named(NamedKey::ArrowRight) => {
                d.camera_override = false;
                d.gallery.orbit += 0.08;
            }
            Key::Named(NamedKey::ArrowUp) => {
                d.zoom(1.0);
            }
            Key::Named(NamedKey::ArrowDown) => {
                d.zoom(-1.0);
            }
            _ if repeat => {}
            Key::Named(NamedKey::Space) => d.activate(Action::Pause),
            Key::Character(c) => match c.to_ascii_lowercase().as_str() {
                "1" => d.activate(Action::Mode(ViewMode::Split)),
                "2" => d.activate(Action::Mode(ViewMode::Glsl)),
                "3" => d.activate(Action::Mode(ViewMode::Tsl)),
                #[cfg(any(feature = "texture-rgba8", feature = "ktx2"))]
                "5" if d.renderer_textured.is_some() => {
                    d.activate(Action::Mode(ViewMode::Textures))
                }
                "4" => d.activate(Action::Mode(ViewMode::Diff)),
                "d" => d.activate(Action::Mode(if d.opts.mode == ViewMode::Diff {
                    ViewMode::Split
                } else {
                    ViewMode::Diff
                })),
                "r" => d.activate(Action::Reset),
                "p" => d.activate(Action::Pause),
                "h" => d.opts.hud = !d.opts.hud,
                "v" => {
                    d.opts.vsync = !d.opts.vsync;
                    self.config.present_mode = pick_present_mode(&self.modes, d.opts.vsync);
                    d.present_label = format!("{:?}", self.config.present_mode);
                    self.surface.configure(&d.device, &self.config);
                }
                _ => {}
            },
            _ => {}
        }
    }
}

pub struct Host {
    pub initial: Option<Options>,
    pub session: Option<Session>,
    pub error: Option<anyhow::Error>,
}

impl ApplicationHandler for Host {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        let Some(opts) = self.initial.take() else {
            return;
        };
        match Session::new(events, opts) {
            Ok(session) => self.session = Some(session),
            Err(e) => {
                self.error = Some(e);
                events.exit();
            }
        }
    }

    // Uncapped frames come from here: a compositor paces `request_redraw` to the display.
    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        if let Some(s) = &mut self.session
            && s.pacer.about_to_wait(events, s.lab.opts.vsync)
            && let Err(e) = s.draw(events)
        {
            self.error = Some(e);
            events.exit();
        }
    }

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(s) = &mut self.session else {
            return;
        };
        let redraw = matches!(event, WindowEvent::RedrawRequested);
        // Native winit → UI bridge; the HUD resolves dock clicks each frame.
        s.pacer.window_event(&event);
        s.lab.controls.actions.window_event(&event);
        match event {
            WindowEvent::CursorMoved { position, .. } => {
                s.lab.move_pointer(position.x as f32, position.y as f32)
            }
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state,
                ..
            } => {
                if state.is_pressed() {
                    s.lab.press();
                } else {
                    s.lab.controls.drag = None;
                }
            }
            WindowEvent::CursorLeft { .. } | WindowEvent::Focused(false) => {
                s.lab.controls.pointer = None;
                s.lab.controls.drag = None;
            }
            WindowEvent::MouseWheel { delta, .. } => s.lab.zoom(match delta {
                MouseScrollDelta::LineDelta(_, y) => y,
                MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0,
            }),
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Resized(_) => s.resize(),
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } if event.state.is_pressed() => s.key(events, event.logical_key, event.repeat),
            WindowEvent::RedrawRequested => {
                if let Err(e) = s.draw(events) {
                    self.error = Some(e);
                    events.exit();
                }
            }
            _ => return,
        }
        if !redraw {
            s.window.set_cursor(s.lab.cursor());
        }
    }
}

pub fn run(opts: Options) -> Result<()> {
    let mut host = Host {
        initial: Some(opts),
        session: None,
        error: None,
    };
    EventLoop::new()?.run_app(&mut host)?;
    if let Some(e) = host.error {
        return Err(e);
    }
    Ok(())
}
