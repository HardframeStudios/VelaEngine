use super::{Chamber, Options, SIZE};
use anyhow::{Context, Result, bail};
use std::{sync::Arc, time::Instant};
use vela::{
    glam::{Vec2, Vec3},
    gpu::{self, wgpu as w},
    winit::{
        application::ApplicationHandler,
        dpi::PhysicalSize,
        event::{MouseButton, MouseScrollDelta, WindowEvent},
        event_loop::{ActiveEventLoop, EventLoop},
        keyboard::{KeyCode, PhysicalKey},
        window::{Window, WindowId},
    },
};

struct Session {
    window: Arc<Window>,
    surface: w::Surface<'static>,
    config: w::SurfaceConfiguration,
    demo: Chamber,
    last: Instant,
    cursor: Option<Vec2>,
    drag: Option<MouseButton>,
}

impl Session {
    fn new(events: &ActiveEventLoop, options: Options) -> Result<Self> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_title("Vela / Afterlight   ·   Magnetic bubble chamber")
                    .with_inner_size(PhysicalSize::new(SIZE[0], SIZE[1])),
            )?,
        );
        let mut descriptor =
            w::InstanceDescriptor::new_with_display_handle(Box::new(events.owned_display_handle()));
        descriptor.flags = gpu::instance_flags();
        let instance = w::Instance::new(descriptor);
        let surface = instance.create_surface(window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        }))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .context("no surface configuration")?;
        config.format = surface
            .get_capabilities(&adapter)
            .formats
            .into_iter()
            .find(w::TextureFormat::is_srgb)
            .context("sRGB surface needed")?;
        let demo = Chamber::new(
            &adapter,
            config.format,
            [config.width, config.height],
            options,
        )?;
        surface.configure(&demo.renderer.device, &config);
        window.request_redraw();
        Ok(Self {
            window,
            surface,
            config,
            demo,
            last: Instant::now(),
            cursor: None,
            drag: None,
        })
    }
    fn event(&mut self, events: &ActiveEventLoop, event: WindowEvent) -> Result<()> {
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                self.config.width = size.width;
                self.config.height = size.height;
                self.surface
                    .configure(&self.demo.renderer.device, &self.config);
                self.window.request_redraw();
            }
            WindowEvent::MouseInput {
                state,
                button: button @ (MouseButton::Left | MouseButton::Right),
                ..
            } => {
                if state.is_pressed() {
                    self.drag = Some(button);
                } else if self.drag == Some(button) {
                    self.drag = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let pos = Vec2::new(position.x as f32, position.y as f32);
                if let (Some(last), Some(button)) = (self.cursor.replace(pos), self.drag) {
                    let angles = super::orbit::drag(pos - last, self.config.height, button);
                    self.demo.orbit(angles, 0.)?;
                }
            }
            WindowEvent::CursorLeft { .. } | WindowEvent::Focused(false) => {
                self.cursor = None;
                self.drag = None;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let amount = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y * 0.1,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.002,
                };
                self.demo.orbit(Vec3::ZERO, -amount)?;
            }
            WindowEvent::KeyboardInput { event, .. } if event.state.is_pressed() => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if code == KeyCode::Escape {
                        events.exit();
                    } else if !event.repeat
                        || matches!(
                            code,
                            KeyCode::ArrowUp
                                | KeyCode::ArrowDown
                                | KeyCode::ArrowLeft
                                | KeyCode::ArrowRight
                                | KeyCode::Equal
                                | KeyCode::Minus
                        )
                    {
                        self.demo.key(code)?;
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                use w::CurrentSurfaceTexture::*;
                let size = self.window.inner_size();
                if size.width == 0 || size.height == 0 {
                    return Ok(());
                }
                match self.surface.get_current_texture() {
                    Success(frame) | Suboptimal(frame) => {
                        let now = Instant::now();
                        self.demo.draw(
                            &frame.texture.create_view(&Default::default()),
                            now - self.last,
                        )?;
                        self.last = now;
                        self.window.pre_present_notify();
                        self.demo.renderer.queue.present(frame);
                        if self.demo.opts.frames.map(u64::from) == Some(self.demo.clock.frame) {
                            events.exit();
                        }
                    }
                    Lost | Outdated => self
                        .surface
                        .configure(&self.demo.renderer.device, &self.config),
                    Timeout | Occluded => (),
                    Validation => bail!("surface validation failed"),
                }
                self.window.request_redraw();
            }
            _ => (),
        }
        Ok(())
    }
}

struct Host {
    options: Option<Options>,
    session: Option<Session>,
    error: Option<anyhow::Error>,
}
impl ApplicationHandler for Host {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if let Some(options) = self.options.take() {
            match Session::new(events, options) {
                Ok(session) => self.session = Some(session),
                Err(e) => {
                    self.error = Some(e);
                    events.exit();
                }
            }
        }
    }
    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        if let Some(session) = &mut self.session
            && let Err(e) = session.event(events, event)
        {
            self.error = Some(e);
            events.exit();
        }
    }
}

pub(super) fn run(options: Options) -> Result<()> {
    let mut host = Host {
        options: Some(options),
        session: None,
        error: None,
    };
    EventLoop::new()?.run_app(&mut host)?;
    host.error.map_or(Ok(()), Err)
}
