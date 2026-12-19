//! Interactive uncapped-FPS desktop window for `examples/atom.rs`.
use super::{AtomDemo, HEIGHT, Options, WIDTH, hud::Command};
use anyhow::{Context, Result};
use std::{sync::Arc, time::Instant};
use vela::{
    gpu::{self, pick_present_mode, wgpu as w},
    winit::{
        application::ApplicationHandler,
        dpi::PhysicalSize,
        event::WindowEvent,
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
    pub demo: AtomDemo,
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
                    .with_title(
                        format!("Vela · {} | Arrows: orbit/zoom | 1-4 or [/]: atoms | C: cloud | V: VSync | Space: pause", opts.element.isotope),
                    ),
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
        let mut demo = AtomDemo::new(opts, &adapter, config.format, config.width, config.height)?;
        demo.present_label = format!("{:?}", config.present_mode);
        surface.configure(&demo.device, &config);
        window.request_redraw();
        Ok(Self {
            window,
            surface,
            config,
            modes: caps.present_modes,
            demo,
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
        self.surface.configure(&self.demo.device, &self.config);
        self.demo.depth = gpu::depth_texture(&self.demo.device, size.width, size.height);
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
        self.demo
            .draw(&view, self.config.width, self.config.height, false)?;
        if let Some(command) = self.demo.overlay.command.take() {
            apply(&mut self.demo, command);
        }
        self.window.pre_present_notify();
        #[cfg(feature = "devtools-capture")]
        self.demo.dt_bridge.inspector.capture_surface(
            &self.demo.device,
            &self.demo.queue,
            &frame.texture,
        );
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
            self.pacer.presented(&self.window, self.demo.opts.vsync);
        }
        Ok(())
    }

    pub fn key(&mut self, events: &ActiveEventLoop, key: Key, repeat: bool) {
        let d = &mut self.demo;
        match key {
            Key::Named(NamedKey::Escape) => events.exit(),
            Key::Named(NamedKey::ArrowLeft) => {
                d.camera_override = false;
                d.orbit -= 0.08;
            }
            Key::Named(NamedKey::ArrowRight) => {
                d.camera_override = false;
                d.orbit += 0.08;
            }
            Key::Named(NamedKey::ArrowUp) => {
                d.camera_override = false;
                d.zoom = (d.zoom * 0.90).max(0.65 * d.opts.element.sigma_angstrom);
            }
            Key::Named(NamedKey::ArrowDown) => {
                d.camera_override = false;
                d.zoom = (d.zoom * 1.11).min(440.0);
            }
            _ if repeat => {}
            Key::Named(NamedKey::Space) => apply(d, Command::Pause),
            Key::Character(c) => match c.to_ascii_lowercase().as_str() {
                "c" => apply(d, Command::Cloud),
                "h" => d.opts.hud = !d.opts.hud,
                "v" => {
                    d.opts.vsync = !d.opts.vsync;
                    self.config.present_mode = pick_present_mode(&self.modes, d.opts.vsync);
                    d.present_label = format!("{:?}", self.config.present_mode);
                    self.surface.configure(&d.device, &self.config);
                }
                "[" => d.set_atom_count((d.opts.atoms / 2).max(1)),
                "]" => d.set_atom_count(d.opts.atoms * 2),
                "1" => apply(d, Command::Atoms(1)),
                "2" => apply(d, Command::Atoms(64)),
                "3" => apply(d, Command::Atoms(1024)),
                "4" => apply(d, Command::Atoms(4096)),
                _ => {}
            },
            _ => {}
        }
    }
}

/// Shared by keyboard shortcuts and the HUD dock.
pub fn apply(d: &mut AtomDemo, command: Command) {
    d.overlay.feedback.click();
    match command {
        Command::Pause => d.toggle_pause(),
        Command::Cloud if d.opts.atoms > 1 => {
            d.opts.density_only = !d.opts.density_only;
            d.set_cloud(d.worker.current());
        }
        Command::Cloud => {}
        Command::Atoms(n) => d.set_atom_count(n),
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
        s.demo.overlay.actions.window_event(&event);
        match event {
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
