//! Desktop presentation and controls for the ring observatory.
use super::{HEIGHT, Options, Survey, WIDTH, observatory::Command};
use anyhow::Result;
use std::sync::Arc;
use vela::{
    devtools::Inspector,
    gpu::wgpu as w,
    preview::{FrameTick, WindowConfig, WindowHost, run_window_with},
    winit::{
        dpi::PhysicalPosition,
        event::{MouseButton, MouseScrollDelta, WindowEvent},
        event_loop::ActiveEventLoop,
        keyboard::{Key, NamedKey},
        window::Window,
    },
};

struct RingsHost {
    demo: Survey,
    cursor: Option<PhysicalPosition<f64>>,
    dragging: bool,
    scale_factor: f64,
}

impl RingsHost {
    fn hud_point(size: [u32; 2], p: PhysicalPosition<f64>) -> PhysicalPosition<f64> {
        let (w, h) = (f64::from(size[0]), f64::from(size[1]));
        let (fw, fh) = (f64::from(WIDTH), f64::from(HEIGHT));
        let scale = (w / fw).min(h / fh).max(f64::EPSILON);
        PhysicalPosition::new(
            (p.x - (w - (fw * scale).min(w)) * 0.5) / scale,
            (p.y - (h - (fh * scale).min(h)) * 0.5) / scale,
        )
    }
}

impl WindowHost for RingsHost {
    fn device(&self) -> &w::Device {
        &self.demo.manager.device
    }
    fn queue(&self) -> &w::Queue {
        &self.demo.manager.queue
    }
    fn inspector(&mut self) -> Option<&mut Inspector> {
        Some(&mut self.demo.inspector)
    }
    fn on_window_ready(&mut self, window: &Arc<Window>) {
        self.scale_factor = window.scale_factor();
    }
    fn draw(&mut self, tick: FrameTick<'_>) -> Result<()> {
        self.demo.draw(Some(tick.target))?;
        if let Some(command) = self.demo.observatory.overlay.command.take() {
            command.apply(&mut self.demo.opts.flight);
            self.demo.observatory.overlay.feedback.click();
        }
        Ok(())
    }
    fn should_exit(&self) -> bool {
        self.demo.time.frame >= self.demo.opts.frames
    }
    fn event(
        &mut self,
        events: &ActiveEventLoop,
        event: WindowEvent,
        size: [u32; 2],
    ) -> Result<()> {
        let hud_event = match &event {
            WindowEvent::CursorMoved {
                device_id,
                position,
            } => Some(WindowEvent::CursorMoved {
                device_id: *device_id,
                position: Self::hud_point(size, *position),
            }),
            _ => None,
        };
        self.demo
            .observatory
            .overlay
            .actions
            .window_event(hud_event.as_ref().unwrap_or(&event));
        match event {
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.scale_factor = scale_factor;
            }
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state,
                ..
            } => {
                let over_dock =
                    self.demo.opts.flight.hud && self.demo.observatory.overlay.dock.hover.is_some();
                self.dragging = state.is_pressed() && !over_dock;
            }
            WindowEvent::Focused(false) | WindowEvent::CursorLeft { .. } => {
                self.dragging = false;
                self.cursor = None;
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some(old) = self.cursor.replace(position)
                    && self.dragging
                {
                    let scale = std::f32::consts::PI / size[1].max(1) as f32;
                    self.demo.opts.flight.navigate(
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
                        (p.y / self.scale_factor.max(0.5)) as f32 * 0.003
                    }
                };
                self.demo.opts.flight.navigate(0., 0., amount);
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } if event.state.is_pressed() => {
                let f = &mut self.demo.opts.flight;
                let command = match event.logical_key {
                    Key::Named(NamedKey::Escape) => {
                        events.exit();
                        return Ok(());
                    }
                    Key::Named(NamedKey::ArrowLeft) => {
                        f.navigate(-0.04, 0., 0.);
                        return Ok(());
                    }
                    Key::Named(NamedKey::ArrowRight) => {
                        f.navigate(0.04, 0., 0.);
                        return Ok(());
                    }
                    Key::Named(NamedKey::ArrowUp) => {
                        f.navigate(0., 0., 0.08);
                        return Ok(());
                    }
                    Key::Named(NamedKey::ArrowDown) => {
                        f.navigate(0., 0., -0.08);
                        return Ok(());
                    }
                    _ if event.repeat => return Ok(()),
                    Key::Named(NamedKey::Space) => Command::Pause,
                    Key::Character(c) => match c.to_ascii_lowercase().as_str() {
                        "1" => Command::Camera(0),
                        "2" => Command::Camera(1),
                        "a" => Command::Tour,
                        "h" => {
                            f.hud = !f.hud;
                            return Ok(());
                        }
                        "k" => Command::Velocity,
                        "=" | "+" => Command::Faster,
                        "-" => Command::Slower,
                        _ => return Ok(()),
                    },
                    _ => return Ok(()),
                };
                command.apply(f);
                self.demo.observatory.overlay.feedback.click();
            }
            _ => {}
        }
        Ok(())
    }
}

pub fn run(opts: Options) -> Result<()> {
    let cfg = WindowConfig {
        title: "Vela / Saturn   |   Drag Orbit   Scroll Zoom   1 2 Cameras   A Tour   +/- Rate   K Velocity   Space Pause   H HUD".into(),
        size: [WIDTH, HEIGHT],
        vsync: opts.vsync,
        frames: u32::try_from(opts.frames).ok(),
        ..Default::default()
    };
    run_window_with(cfg, move |adapter, format, _size| {
        Ok(RingsHost {
            demo: Survey::new(opts, adapter, format)?,
            cursor: None,
            dragging: false,
            scale_factor: 1.0,
        })
    })
}
