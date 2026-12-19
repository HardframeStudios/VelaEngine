//! Desktop presentation and controls for the ring observatory.
use super::{HEIGHT, Options, Survey, WIDTH, observatory::Command};
use anyhow::{Context, Result};
use std::sync::Arc;
use vela::{
    gpu::{pick_present_mode, wgpu as w},
    winit::{
        application::ApplicationHandler,
        dpi::{PhysicalPosition, PhysicalSize},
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
    pub demo: Survey,
    pub cursor: Option<PhysicalPosition<f64>>,
    pub dragging: bool,
    pub pacer: vela::pacing::FramePacer,
}

impl Session {
    pub fn new(events: &ActiveEventLoop, opts: Options) -> Result<Self> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_inner_size(PhysicalSize::new(WIDTH, HEIGHT))
                    .with_title("Vela / Saturn   |   Drag Orbit   Scroll Zoom   1 2 Cameras   A Tour   +/- Rate   K Velocity   Space Pause   H HUD"),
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
        let demo = Survey::new(opts, &adapter, config.format)?;
        surface.configure(&demo.manager.device, &config);
        window.request_redraw();
        Ok(Self {
            window,
            surface,
            config,
            demo,
            cursor: None,
            dragging: false,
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
        self.surface
            .configure(&self.demo.manager.device, &self.config);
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
        self.demo.draw(Some(&view))?;
        // Dock clicks take the same path as their keyboard shortcuts.
        if let Some(command) = self.demo.observatory.overlay.command.take() {
            command.apply(&mut self.demo.opts.flight);
            self.demo.observatory.overlay.feedback.click();
        }
        self.window.pre_present_notify();
        #[cfg(feature = "devtools-capture")]
        self.demo.inspector.capture_surface(
            &self.demo.manager.device,
            &self.demo.manager.queue,
            &frame.texture,
        );
        self.demo.manager.queue.present(frame);
        let done = self.demo.time.frame >= self.demo.opts.frames;
        if done {
            events.exit();
        } else {
            self.pacer.presented(&self.window, self.demo.opts.vsync);
        }
        Ok(())
    }

    pub fn key(&mut self, events: &ActiveEventLoop, key: Key, repeat: bool) {
        let f = &mut self.demo.opts.flight;
        let command = match key {
            Key::Named(NamedKey::Escape) => {
                events.exit();
                return;
            }
            Key::Named(NamedKey::ArrowLeft) => return f.navigate(-0.04, 0., 0.),
            Key::Named(NamedKey::ArrowRight) => return f.navigate(0.04, 0., 0.),
            Key::Named(NamedKey::ArrowUp) => return f.navigate(0., 0., 0.08),
            Key::Named(NamedKey::ArrowDown) => return f.navigate(0., 0., -0.08),
            _ if repeat => return,
            Key::Named(NamedKey::Space) => Command::Pause,
            Key::Character(c) => match c.to_ascii_lowercase().as_str() {
                "1" => Command::Camera(0),
                "2" => Command::Camera(1),
                "a" => Command::Tour,
                "h" => {
                    f.hud = !f.hud;
                    return;
                }
                "k" => Command::Velocity,
                "=" | "+" => Command::Faster,
                "-" => Command::Slower,
                _ => return,
            },
            _ => return,
        };
        command.apply(f);
        self.demo.observatory.overlay.feedback.click();
    }

    /// Map a window pixel into the letterboxed `WIDTH × HEIGHT` HUD space
    /// that `Observatory::draw` uses for its viewport.
    pub fn hud_point(&self, p: PhysicalPosition<f64>) -> PhysicalPosition<f64> {
        let (w, h) = (f64::from(self.config.width), f64::from(self.config.height));
        let (fw, fh) = (f64::from(WIDTH), f64::from(HEIGHT));
        let scale = (w / fw).min(h / fh).max(f64::EPSILON);
        PhysicalPosition::new(
            (p.x - (w - (fw * scale).min(w)) * 0.5) / scale,
            (p.y - (h - (fh * scale).min(h)) * 0.5) / scale,
        )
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
            && s.pacer.about_to_wait(events, s.demo.opts.vsync)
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
        s.pacer.window_event(&event);
        // The HUD bridge sees every event, with the cursor in HUD space.
        let hud_event = match event {
            WindowEvent::CursorMoved {
                device_id,
                position,
            } => Some(WindowEvent::CursorMoved {
                device_id,
                position: s.hud_point(position),
            }),
            _ => None,
        };
        s.demo
            .observatory
            .overlay
            .actions
            .window_event(hud_event.as_ref().unwrap_or(&event));
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Resized(_) => s.resize(),
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state,
                ..
            } => {
                // A press on a dock button is a click, not an orbit drag.
                let over_dock =
                    s.demo.opts.flight.hud && s.demo.observatory.overlay.dock.hover.is_some();
                s.dragging = state.is_pressed() && !over_dock;
            }
            WindowEvent::Focused(false) | WindowEvent::CursorLeft { .. } => {
                s.dragging = false;
                s.cursor = None;
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(old) = s.cursor.replace(position)
                    && s.dragging
                {
                    let scale = std::f32::consts::PI / s.config.height as f32;
                    s.demo.opts.flight.navigate(
                        (old.x - position.x) as f32 * scale,
                        (position.y - old.y) as f32 * scale,
                        0.,
                    );
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let amount = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y * 0.13,
                    MouseScrollDelta::PixelDelta(p) => {
                        (p.y / s.window.scale_factor()) as f32 * 0.003
                    }
                };
                s.demo.opts.flight.navigate(0., 0., amount);
            }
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
            _ => {}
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
