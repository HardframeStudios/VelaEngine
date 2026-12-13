use super::{Demo, HEIGHT, Ocean, Options, Result, WIDTH, gpu, w};
use anyhow::Context;
use std::{sync::Arc, time::Instant};
use vela::winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{Key, NamedKey},
    window::{Window, WindowId},
};

struct Session {
    window: Arc<Window>,
    surface: w::Surface<'static>,
    config: w::SurfaceConfiguration,
    demo: Demo,
    report: Instant,
    rendered: u32,
}
impl Session {
    fn new(events: &ActiveEventLoop, opts: Options, ocean: Ocean) -> Result<Self> {
        let window=Arc::new(events.create_window(Window::default_attributes()
            .with_inner_size(PhysicalSize::new(WIDTH,HEIGHT))
            .with_title("Vela / Reef | Space: pause | Arrows: camera | L: LOD | S: shadows | H: HUD | R: reload"))?);
        let instance = w::Instance::new(w::InstanceDescriptor::new_with_display_handle(Box::new(
            events.owned_display_handle(),
        )));
        let surface = instance.create_surface(window.clone())?;
        let adapter = pollster::block_on(instance.request_adapter(&w::RequestAdapterOptions {
            compatible_surface: Some(&surface),
            ..Default::default()
        }))?;
        let size = window.inner_size();
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .context("no surface config")?;
        config.format = surface
            .get_capabilities(&adapter)
            .formats
            .into_iter()
            .find(|f| f.is_srgb())
            .context("sRGB surface needed")?;
        let demo = Demo::new(
            opts,
            ocean,
            &adapter,
            config.format,
            config.width,
            config.height,
        )?;
        surface.configure(&demo.device, &config);
        window.request_redraw();
        Ok(Self {
            window,
            surface,
            config,
            demo,
            report: Instant::now(),
            rendered: 0,
        })
    }
    fn resize(&mut self) {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        self.config.width = size.width;
        self.config.height = size.height;
        self.surface.configure(&self.demo.device, &self.config);
        self.demo.depth = gpu::depth_texture(&self.demo.device, size.width, size.height);
        self.window.request_redraw();
    }
    fn draw(&mut self, events: &ActiveEventLoop) -> Result<()> {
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
                self.window.request_redraw();
                return Ok(());
            }
            Validation => anyhow::bail!("surface validation failed"),
        };
        let view = frame.texture.create_view(&Default::default());
        self.demo
            .draw(&view, self.config.width, self.config.height, false)?;
        self.window.pre_present_notify();
        self.demo.queue.present(frame);
        self.rendered += 1;
        let done = self.demo.opts.frames == Some(self.rendered);
        if self.report.elapsed().as_secs() >= 2 || done {
            println!("{}", self.demo.status);
            self.report = Instant::now();
        }
        if done {
            events.exit();
        } else {
            self.window.request_redraw();
        }
        Ok(())
    }
    fn key(&mut self, events: &ActiveEventLoop, key: Key, repeat: bool) {
        let d = &mut self.demo;
        match key {
            Key::Named(NamedKey::Escape) => events.exit(),
            Key::Named(NamedKey::ArrowLeft) => d.orbit -= 0.08,
            Key::Named(NamedKey::ArrowRight) => d.orbit += 0.08,
            Key::Named(NamedKey::ArrowUp) => d.zoom = (d.zoom - 1.).max(3.),
            Key::Named(NamedKey::ArrowDown) => d.zoom = (d.zoom + 1.).min(42.),
            _ if repeat => (),
            Key::Named(NamedKey::Space) => d.paused = !d.paused,
            Key::Character(c) => match c.to_ascii_lowercase().as_str() {
                "l" => d.opts.lod = !d.opts.lod,
                "s" => d.opts.shadows = !d.opts.shadows,
                "h" => d.opts.hud = !d.opts.hud,
                "r" => match Ocean::new(&d.opts) {
                    Ok(ocean) => {
                        d.ocean = ocean;
                        d.last = None;
                    }
                    Err(e) => eprintln!("reload rejected; retaining current scene: {e}"),
                },
                _ => (),
            },
            _ => (),
        }
    }
}
struct Host {
    initial: Option<(Options, Ocean)>,
    session: Option<Session>,
    error: Option<anyhow::Error>,
}
impl ApplicationHandler for Host {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        let Some((opts, ocean)) = self.initial.take() else {
            return;
        };
        match Session::new(events, opts, ocean) {
            Ok(session) => self.session = Some(session),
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
            WindowEvent::KeyboardInput { event, .. } if event.state.is_pressed() => {
                s.key(events, event.logical_key, event.repeat)
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = s.draw(events) {
                    self.error = Some(e);
                    events.exit();
                }
            }
            _ => (),
        }
    }
}
pub fn run(opts: Options, ocean: Ocean) -> Result<()> {
    let mut host = Host {
        initial: Some((opts, ocean)),
        session: None,
        error: None,
    };
    EventLoop::new()?.run_app(&mut host)?;
    if let Some(e) = host.error {
        return Err(e);
    }
    Ok(())
}
