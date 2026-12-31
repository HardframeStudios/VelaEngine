//! Interactive uncapped-FPS desktop window for `examples/garden.rs`.

use super::{GardenDemo, HEIGHT, Options, WIDTH, hud::Command};
use anyhow::Result;
use std::{sync::Arc, time::Instant};
use vela::{
    devtools::Inspector,
    gpu::wgpu as w,
    lighting::{
        STAGE_BENT_NORMAL, STAGE_CLUSTERED_LIGHTS, STAGE_CONTACT_SHADOWS, STAGE_CSM, STAGE_GTAO,
        STAGE_HDR, STAGE_SHADOW_CACHE,
    },
    preview::{FrameTick, WindowConfig, WindowHost, run_window_with},
    winit::{
        event::{DeviceEvent, WindowEvent},
        event_loop::ActiveEventLoop,
        keyboard::{Key, KeyCode, NamedKey, PhysicalKey},
        window::{CursorGrabMode, Window},
    },
};

struct GardenHost {
    window: Option<Arc<Window>>,
    demo: GardenDemo,
    report: Instant,
    rendered: u32,
    captured: bool,
    drag_distance: Option<f32>,
    cursor: Option<(f32, f32)>,
    vsync_req: Option<bool>,
}

impl GardenHost {
    fn capture(&mut self) {
        let Some(window) = &self.window else {
            return;
        };
        match window
            .set_cursor_grab(CursorGrabMode::Locked)
            .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined))
        {
            Ok(()) => {
                window.set_cursor_visible(false);
                self.captured = true;
            }
            Err(err) => eprintln!("Mouse capture unavailable ({err}), drag to look."),
        }
    }

    fn release(&mut self) {
        if self.captured
            && let Some(window) = &self.window
        {
            if let Err(err) = window.set_cursor_grab(CursorGrabMode::None) {
                eprintln!("Mouse release failed: {err}");
            }
            window.set_cursor_visible(true);
        }
        self.captured = false;
        self.drag_distance = None;
        self.cursor = None;
        self.demo.keys.fill(false);
        self.demo.destination = None;
    }

    fn mouse_button(&mut self, pressed: bool) {
        if self.captured {
            if pressed {
                self.demo.walk_to_sight();
            }
        } else if pressed {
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

    fn apply(&mut self, command: Command) -> Result<()> {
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
            #[cfg(feature = "neural-outdoors")]
            Command::Exposure => {
                if let Some(effect) = &mut d.exposure {
                    effect.enabled = !effect.enabled;
                    println!("SCI: {}", if effect.enabled { "on" } else { "off" });
                }
            }
            Command::Vsync => {
                d.opts.vsync = !d.opts.vsync;
                self.vsync_req = Some(d.opts.vsync);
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
                #[cfg(feature = "neural-outdoors")]
                if d.weather
                    .as_ref()
                    .is_some_and(crate::weather::Weather::integrates_mist)
                {
                    d.opts.replace_shafts =
                        !d.settings.stage_enabled(vela::lighting::STAGE_GOD_RAYS);
                }
            }
            Command::Stage(8) => d.settings.hdr.edge_aa = !d.settings.hdr.edge_aa,
            Command::Stage(_) => {}
        }
        Ok(())
    }

    fn key(&mut self, events: &ActiveEventLoop, key: Key, repeat: bool) {
        let mut command = None;
        match key {
            Key::Named(NamedKey::Escape) if repeat => {}
            Key::Named(NamedKey::Escape) if self.captured => self.release(),
            Key::Named(NamedKey::Escape) => events.exit(),
            Key::Named(NamedKey::Tab) if !repeat => command = Some(Command::View),
            Key::Character(c) => match c.to_ascii_lowercase().as_str() {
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
                "r" => {
                    let next = self.demo.pipeline.settings.render_method.next();
                    self.demo.pipeline.settings.render_method = next;
                }
                #[cfg(feature = "neural-outdoors")]
                "n" => {
                    std::mem::swap(
                        &mut self.demo.spare_fields,
                        &mut self.demo.pipeline.renderer.surface,
                    );
                    crate::outdoor_fields::swap_ao(
                        &mut self.demo.settings,
                        &mut self.demo.spare_ao,
                    );
                }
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
                        64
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
            },
            _ => {}
        }
        if let Some(command) = command
            && let Err(err) = self.apply(command)
        {
            eprintln!("Command failed: {err}");
        }
    }
}

impl WindowHost for GardenHost {
    fn device(&self) -> &w::Device {
        &self.demo.device
    }
    fn queue(&self) -> &w::Queue {
        &self.demo.queue
    }
    fn inspector(&mut self) -> Option<&mut Inspector> {
        Some(&mut self.demo.dt_bridge.inspector)
    }
    fn on_window_ready(&mut self, window: &Arc<Window>) {
        self.window = Some(window.clone());
    }
    fn on_present_mode(&mut self, mode: w::PresentMode) {
        self.demo.present_label = format!("{mode:?}");
    }
    fn take_vsync_request(&mut self) -> Option<bool> {
        self.vsync_req.take()
    }
    fn draw(&mut self, tick: FrameTick<'_>) -> Result<()> {
        if let Some(command) = self.demo.overlay.command.take() {
            self.apply(command)?;
        }
        self.demo.overlay.captured = self.captured;
        self.demo.draw(tick.target, tick.size[0], tick.size[1])?;
        self.rendered += 1;
        let done = self.demo.opts.frames == Some(self.rendered);
        if self.report.elapsed().as_secs() >= 2 || done {
            let [width, height] = tick.size;
            let [w, h] = if self.demo.opts.shader_mode == crate::shader_bench::ShaderMode::Lighting
            {
                self.demo.resolution.extent(tick.size)
            } else {
                tick.size
            };
            println!(
                "{} | scene {w}x{h} -> {width}x{height} | P95 {:.2}ms",
                self.demo.status,
                self.demo
                    .dt_bridge
                    .inspector
                    .diagnostics
                    .frames
                    .summary()
                    .p95_ms
            );
            self.report = Instant::now();
        }
        Ok(())
    }
    fn should_exit(&self) -> bool {
        self.demo.opts.frames == Some(self.rendered)
    }
    fn device_event(&mut self, event: DeviceEvent) {
        if self.captured
            && let DeviceEvent::MouseMotion { delta: (x, y) } = event
            && x.abs() <= 400.
            && y.abs() <= 400.
        {
            self.demo.turn(x as f32 * 0.0022, y as f32 * 0.0022);
        }
    }
    fn event(
        &mut self,
        events: &ActiveEventLoop,
        event: WindowEvent,
        _size: [u32; 2],
    ) -> Result<()> {
        self.demo.overlay.actions.window_event(&event);
        match event {
            WindowEvent::Focused(false) => self.release(),
            WindowEvent::MouseInput {
                button: vela::winit::event::MouseButton::Left,
                state,
                ..
            } => self.mouse_button(state.is_pressed()),
            WindowEvent::CursorMoved { position, .. } => {
                let (x, y) = (position.x as f32, position.y as f32);
                if let Some((u, v)) = self.cursor.replace((x, y))
                    && let Some(distance) = &mut self.drag_distance
                {
                    let (dx, dy) = (x - u, y - v);
                    *distance += dx.abs() + dy.abs();
                    if *distance >= 6. {
                        self.demo.turn(dx * 0.0042, dy * 0.0042);
                    }
                }
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } => {
                use KeyCode::*;
                if let PhysicalKey::Code(code) = event.physical_key
                    && let Some(i) = [
                        KeyW, KeyS, KeyA, KeyD, Space, ArrowLeft, ArrowRight, ArrowUp, ArrowDown,
                        ShiftLeft,
                    ]
                    .iter()
                    .position(|k| *k == code)
                {
                    self.demo.keys[i] = event.state.is_pressed();
                    return Ok(());
                }
                if !event.state.is_pressed() {
                    return Ok(());
                }
                #[cfg(feature = "npu")]
                if !event.repeat
                    && event.physical_key == PhysicalKey::Code(KeyN)
                    && let Some(pass) = &mut self.demo.pipeline.neural
                {
                    pass.paused = !pass.paused;
                    return Ok(());
                }
                #[cfg(feature = "neural-outdoors")]
                if !event.repeat
                    && let Some(weather) = &mut self.demo.weather
                    && weather.key(
                        event.physical_key,
                        &mut self.demo.pipeline,
                        &self.demo.queue,
                    )
                {
                    if matches!(event.physical_key, PhysicalKey::Code(KeyN)) {
                        crate::outdoor_fields::swap_ao(
                            &mut self.demo.settings,
                            &mut self.demo.spare_ao,
                        );
                    }
                    if self.demo.opts.replace_shafts {
                        self.demo
                            .settings
                            .set_stage(vela::lighting::STAGE_GOD_RAYS, !weather.integrates_mist());
                    }
                    return Ok(());
                }
                #[cfg(feature = "neural-outdoors")]
                if matches!(event.physical_key, PhysicalKey::Code(KeyL))
                    && !event.repeat
                    && self.demo.exposure.is_some()
                {
                    return self.apply(Command::Exposure);
                }
                if matches!(event.physical_key, PhysicalKey::Code(KeyZ)) && !event.repeat {
                    self.demo.resolution.enabled = !self.demo.resolution.enabled;
                    return Ok(());
                }
                if matches!(event.physical_key, PhysicalKey::Code(KeyM)) && !event.repeat {
                    self.demo.opts.shader_mode = self.demo.opts.shader_mode.next();
                    return Ok(());
                }
                self.key(events, event.logical_key, event.repeat);
            }
            _ => {}
        }
        Ok(())
    }
}

pub fn run(opts: Options) -> Result<()> {
    let title = "Vela · Garden · Wildwood | WASD move | Space fly | Click to capture mouse | Esc release | Q/E sun | H HUD";
    #[cfg(feature = "neural-outdoors")]
    let title = if opts.weather.source.is_some() {
        crate::weather::TITLE
    } else {
        title
    };
    let cfg = WindowConfig {
        title: format!("{title} | Z resolution"),
        maximized: opts.maximized,
        size: [WIDTH, HEIGHT],
        vsync: opts.vsync,
        frames: opts.frames,
        ..Default::default()
    };
    run_window_with(cfg, move |adapter, format, size| {
        Ok(GardenHost {
            window: None,
            demo: GardenDemo::new(opts, adapter, format, size[0], size[1])?,
            report: Instant::now(),
            rendered: 0,
            captured: false,
            drag_distance: None,
            cursor: None,
            vsync_req: None,
        })
    })
}
