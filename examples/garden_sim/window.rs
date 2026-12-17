//! Interactive uncapped-FPS desktop window for `examples/garden.rs`.

use super::{GardenDemo, HEIGHT, Options, WIDTH};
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
            .draw(&view, self.config.width, self.config.height)?;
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
            self.drag_distance = Some(0.);
        } else if self.drag_distance.take().is_some_and(|d| d < 6.) {
            self.capture();
        }
    }

    pub fn key(&mut self, events: &ActiveEventLoop, key: Key, repeat: bool) {
        let d = &mut self.demo;
        match key {
            Key::Named(NamedKey::Escape) if repeat => {}
            Key::Named(NamedKey::Escape) if self.captured => self.release(),
            Key::Named(NamedKey::Escape) => events.exit(),
            Key::Named(NamedKey::Tab) if !repeat => {
                d.settings.debug_view = d.settings.debug_view.next();
            }
            Key::Character(c) => match c.to_ascii_lowercase().as_str() {
                "p" if !repeat => d.paused = !d.paused,
                "q" => d.rotate_sun(-0.08),
                "e" => d.rotate_sun(0.08),
                _ if repeat => {}
                "1" => {
                    d.settings.toggle_stage(STAGE_CSM);
                }
                "2" => {
                    d.settings.toggle_stage(STAGE_SHADOW_CACHE);
                }
                "3" => {
                    d.settings.toggle_stage(STAGE_HDR);
                }
                "4" => {
                    let on = d.settings.toggle_stage(STAGE_GTAO);
                    d.settings.set_stage(STAGE_BENT_NORMAL, on);
                }
                "5" => {
                    d.settings.toggle_stage(STAGE_CONTACT_SHADOWS);
                }
                "6" => {
                    d.settings.toggle_stage(STAGE_CLUSTERED_LIGHTS);
                }
                "7" => {
                    d.settings.toggle_stage(vela::lighting::STAGE_GOD_RAYS);
                }
                "8" => d.settings.hdr.edge_aa = !d.settings.hdr.edge_aa,
                "i" => {
                    d.detailed_hud = !d.detailed_hud;
                    d.opts.hud = true;
                }
                "c" => {
                    if let Err(err) = d.toggle_geometry() {
                        eprintln!("Geometry switch failed: {err}");
                    }
                }
                "o" => {
                    d.opts.occlusion = !d.opts.occlusion;
                    d.set_occlusion(d.opts.occlusion);
                }
                "t" => d.opts.sun_move = !d.opts.sun_move,
                "g" => {
                    use vela::lighting::DebugView;
                    d.settings.debug_view = if d.settings.debug_view == DebugView::GeometryClusters
                    {
                        DebugView::Lit
                    } else {
                        DebugView::GeometryClusters
                    };
                }
                "m" => d.opts.shader_mode = d.opts.shader_mode.next(),
                "h" => d.opts.hud = !d.opts.hud,
                "b" => println!("{}", d.status),
                "v" => {
                    d.opts.vsync = !d.opts.vsync;
                    self.config.present_mode = pick_present_mode(&self.modes, d.opts.vsync);
                    d.present_label = format!("{:?}", self.config.present_mode);
                    self.surface.configure(&d.device, &self.config);
                }
                "[" => {
                    let next = if d.opts.lights > 64 {
                        (d.opts.lights / 2).max(64)
                    } else {
                        0
                    };
                    let _ = d.rebuild_world(d.opts.scale, next);
                }
                "]" => {
                    let next = if d.opts.lights == 0 {
                        0
                    } else {
                        (d.opts.lights * 2).min(4096)
                    };
                    let _ = d.rebuild_world(d.opts.scale, next);
                }
                "-" => {
                    let next = d.opts.scale.saturating_sub(1);
                    let _ = d.rebuild_world(next, d.opts.lights);
                }
                "=" => {
                    let next = (d.opts.scale + 1).min(2);
                    let _ = d.rebuild_world(next, d.opts.lights);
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

    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(s) = &mut self.session else {
            return;
        };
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
