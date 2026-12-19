//! Interactive uncapped-FPS desktop window for `examples/garden.rs`.

use super::{GardenDemo, HEIGHT, Options, WIDTH, hud::Command};
use anyhow::{Context, Result};
use std::{sync::Arc, time::Instant};
use vela::{
    gpu::{pick_present_mode, wgpu as w},
    lighting::{
        STAGE_BENT_NORMAL, STAGE_CLUSTERED_LIGHTS, STAGE_CONTACT_SHADOWS, STAGE_CSM, STAGE_GTAO,
        STAGE_HDR, STAGE_SHADOW_CACHE,
    },
    winit::{
        application::ApplicationHandler,
        dpi::PhysicalSize,
        event::{DeviceEvent, DeviceId, WindowEvent},
        event_loop::{ActiveEventLoop, EventLoop},
        keyboard::{Key, NamedKey},
        window::{CursorGrabMode, Window, WindowId},
    },
};

pub struct Session {
    pub window: Arc<Window>,
    pub surface: w::Surface<'static>,
    pub config: w::SurfaceConfiguration,
    pub modes: Vec<w::PresentMode>,
    pub demo: GardenDemo,
    pub report: Instant,
    pub rendered: u32,
    pub pacer: vela::pacing::FramePacer,
    pub captured: bool,
    pub drag_distance: Option<f32>,
    pub cursor: Option<(f32, f32)>,
}

impl Session {
    pub fn new(events: &ActiveEventLoop, opts: Options) -> Result<Self> {
        let window = Arc::new(
            events.create_window(
                Window::default_attributes()
                    .with_inner_size(PhysicalSize::new(WIDTH, HEIGHT))
                    .with_title(
                        "Vela · Garden · Wildwood | WASD move | Space fly | Click to capture mouse | Esc release | Q/E sun | H HUD",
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
        let mut demo = GardenDemo::new(opts, &adapter, config.format, config.width, config.height)?;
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
            captured: false,
            drag_distance: None,
            cursor: None,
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
        self.window.request_redraw();
    }

    pub fn draw(&mut self, events: &ActiveEventLoop) -> Result<()> {
        use w::CurrentSurfaceTexture::*;
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        // VSYNC can reconfigure the surface, which requires no outstanding frame.
        if let Some(command) = self.demo.overlay.command.take() {
            self.apply(command)?;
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
        self.demo.overlay.captured = self.captured;
        self.demo
            .draw(&view, self.config.width, self.config.height)?;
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

    pub fn capture(&mut self) {
        // Wayland offers Locked, X11 offers Confined with raw device motion.
        match self
            .window
            .set_cursor_grab(CursorGrabMode::Locked)
            .or_else(|_| self.window.set_cursor_grab(CursorGrabMode::Confined))
        {
            Ok(()) => {
                self.window.set_cursor_visible(false);
                self.captured = true;
            }
            Err(err) => eprintln!("Mouse capture unavailable ({err}), drag to look."),
        }
    }

    pub fn release(&mut self) {
        if self.captured {
            if let Err(err) = self.window.set_cursor_grab(CursorGrabMode::None) {
                eprintln!("Mouse release failed: {err}");
            }
            self.window.set_cursor_visible(true);
        }
        self.captured = false;
        self.drag_distance = None;
        self.cursor = None;
        self.demo.keys.fill(false);
        self.demo.destination = None;
    }

    pub fn mouse_button(&mut self, pressed: bool) {
        if self.captured {
            if pressed {
                self.demo.walk_to_sight();
            }
        } else if pressed {
            // A press on a dock button is a click, not a look drag.
            let over_dock = self.demo.opts.hud
                && self.demo.overlay.actions.cursor.is_some_and(|p| {
                    vela::ui::hit_test(&self.demo.overlay.dock.buttons, p.to_array()).is_some()
                });
            if over_dock {
                return;
            }
            self.drag_distance = Some(0.);
        } else if self.drag_distance.take().is_some_and(|d| d < 6.) {
            self.capture();
        }
    }

    /// The single command path shared by keys and dock clicks.
    pub fn apply(&mut self, command: Command) -> Result<()> {
        self.demo.overlay.feedback.click();
        let d = &mut self.demo;
        match command {
            Command::Pause => d.paused = !d.paused,
            Command::Orbit => d.opts.sun_move = !d.opts.sun_move,
            Command::View => d.settings.debug_view = d.settings.debug_view.next(),
            Command::Geometry => d.toggle_geometry()?,
            Command::Clusters => {
                use vela::lighting::DebugView;
                d.settings.debug_view = if d.settings.debug_view == DebugView::GeometryClusters {
                    DebugView::Lit
                } else {
                    DebugView::GeometryClusters
                };
            }
            Command::Occlusion => {
                d.opts.occlusion = !d.opts.occlusion;
                d.set_occlusion(d.opts.occlusion);
            }
            Command::Shader => d.opts.shader_mode = d.opts.shader_mode.next(),
            Command::Vsync => {
                d.opts.vsync = !d.opts.vsync;
                self.config.present_mode = pick_present_mode(&self.modes, d.opts.vsync);
                d.present_label = format!("{:?}", self.config.present_mode);
                self.surface.configure(&d.device, &self.config);
            }
            Command::Stats => {
                d.detailed_hud = !d.detailed_hud;
                d.opts.hud = true;
            }
            Command::Stage(1) => {
                d.settings.toggle_stage(STAGE_CSM);
            }
            Command::Stage(2) => {
                d.settings.toggle_stage(STAGE_SHADOW_CACHE);
            }
            Command::Stage(3) => {
                d.settings.toggle_stage(STAGE_HDR);
            }
            Command::Stage(4) => {
                let on = d.settings.toggle_stage(STAGE_GTAO);
                d.settings.set_stage(STAGE_BENT_NORMAL, on);
            }
            Command::Stage(5) => {
                d.settings.toggle_stage(STAGE_CONTACT_SHADOWS);
            }
            Command::Stage(6) => {
                d.settings.toggle_stage(STAGE_CLUSTERED_LIGHTS);
            }
            Command::Stage(7) => {
                d.settings.toggle_stage(vela::lighting::STAGE_GOD_RAYS);
            }
            Command::Stage(8) => d.settings.hdr.edge_aa = !d.settings.hdr.edge_aa,
            Command::Stage(_) => {}
        }
        Ok(())
    }

    pub fn key(&mut self, events: &ActiveEventLoop, key: Key, repeat: bool) {
        let mut command = None;
        match key {
            Key::Named(NamedKey::Escape) if repeat => {}
            Key::Named(NamedKey::Escape) if self.captured => self.release(),
            Key::Named(NamedKey::Escape) => events.exit(),
            Key::Named(NamedKey::Tab) if !repeat => command = Some(Command::View),
            Key::Character(c) => {
                let text = c.to_ascii_lowercase();
                match text.as_str() {
                    "q" => self.demo.rotate_sun(-0.08),
                    "e" => self.demo.rotate_sun(0.08),
                    _ if repeat => {}
                    "p" => command = Some(Command::Pause),
                    "t" => command = Some(Command::Orbit),
                    "i" => command = Some(Command::Stats),
                    "c" => command = Some(Command::Geometry),
                    "o" => command = Some(Command::Occlusion),
                    "g" => command = Some(Command::Clusters),
                    "m" => command = Some(Command::Shader),
                    "h" => self.demo.opts.hud = !self.demo.opts.hud,
                    "b" => println!("{}", self.demo.status),
                    "v" => command = Some(Command::Vsync),
                    "1" => command = Some(Command::Stage(1)),
                    "2" => command = Some(Command::Stage(2)),
                    "3" => command = Some(Command::Stage(3)),
                    "4" => command = Some(Command::Stage(4)),
                    "5" => command = Some(Command::Stage(5)),
                    "6" => command = Some(Command::Stage(6)),
                    "7" => command = Some(Command::Stage(7)),
                    "8" => command = Some(Command::Stage(8)),
                    "[" => {
                        let next = if self.demo.opts.lights > 64 {
                            (self.demo.opts.lights / 2).max(64)
                        } else {
                            0
                        };
                        let _ = self.demo.rebuild_world(self.demo.opts.scale, next);
                    }
                    "]" => {
                        let next = if self.demo.opts.lights == 0 {
                            0
                        } else {
                            (self.demo.opts.lights * 2).min(4096)
                        };
                        let _ = self.demo.rebuild_world(self.demo.opts.scale, next);
                    }
                    "-" => {
                        let next = self.demo.opts.scale.saturating_sub(1);
                        let _ = self.demo.rebuild_world(next, self.demo.opts.lights);
                    }
                    "=" => {
                        let next = (self.demo.opts.scale + 1).min(2);
                        let _ = self.demo.rebuild_world(next, self.demo.opts.lights);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        if let Some(command) = command
            && let Err(err) = self.apply(command)
        {
            eprintln!("Command failed: {err}");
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

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if let Some(s) = &mut self.session
            && s.captured
            && let DeviceEvent::MouseMotion { delta: (x, y) } = event
            && x.abs() <= 400.
            && y.abs() <= 400.
        {
            s.demo.turn(x as f32 * 0.0022, y as f32 * 0.0022);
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
            WindowEvent::Focused(false) => s.release(),
            WindowEvent::MouseInput {
                button: vela::winit::event::MouseButton::Left,
                state,
                ..
            } => s.mouse_button(state.is_pressed()),
            WindowEvent::CursorMoved { position, .. } => {
                let (x, y) = (position.x as f32, position.y as f32);
                if let Some((u, v)) = s.cursor.replace((x, y))
                    && let Some(distance) = &mut s.drag_distance
                {
                    let (dx, dy) = (x - u, y - v);
                    *distance += dx.abs() + dy.abs();
                    if *distance >= 6. {
                        s.demo.turn(dx * 0.0042, dy * 0.0042);
                    }
                }
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } => {
                use vela::winit::keyboard::{KeyCode::*, PhysicalKey};
                if let PhysicalKey::Code(code) = event.physical_key
                    && let Some(i) = [
                        KeyW, KeyS, KeyA, KeyD, Space, ArrowLeft, ArrowRight, ArrowUp, ArrowDown,
                        ShiftLeft,
                    ]
                    .iter()
                    .position(|k| *k == code)
                {
                    s.demo.keys[i] = event.state.is_pressed();
                    return;
                }
                if !event.state.is_pressed() {
                    return;
                }
                if matches!(event.physical_key, PhysicalKey::Code(KeyM)) && !event.repeat {
                    s.demo.opts.shader_mode = s.demo.opts.shader_mode.next();
                    return;
                }
                s.key(events, event.logical_key, event.repeat)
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
