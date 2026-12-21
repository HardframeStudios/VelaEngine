//! Interactive uncapped-FPS desktop window for `examples/shaders.rs`.

use crate::{HEIGHT, Options, ShaderLab, ViewMode, WIDTH, controls::Action};
use anyhow::Result;
use std::time::Instant;
use vela::{
    devtools::Inspector,
    gpu::wgpu as w,
    preview::{FrameTick, WindowConfig, WindowHost, run_window_with},
    winit::{
        event::{MouseButton, MouseScrollDelta, WindowEvent},
        event_loop::ActiveEventLoop,
        keyboard::{Key, NamedKey},
        window::CursorIcon,
    },
};

struct ShaderLabHost {
    lab: ShaderLab,
    report: Instant,
    rendered: u32,
    vsync_req: Option<bool>,
}

impl WindowHost for ShaderLabHost {
    fn device(&self) -> &w::Device {
        &self.lab.device
    }
    fn queue(&self) -> &w::Queue {
        &self.lab.queue
    }
    fn inspector(&mut self) -> Option<&mut Inspector> {
        Some(&mut self.lab.dt_bridge.inspector)
    }
    fn on_present_mode(&mut self, mode: w::PresentMode) {
        self.lab.present_label = format!("{mode:?}");
    }
    fn resize(&mut self, size: [u32; 2]) {
        self.lab.resize(size[0], size[1]);
    }
    fn cursor_icon(&self) -> Option<CursorIcon> {
        Some(self.lab.cursor())
    }
    fn take_vsync_request(&mut self) -> Option<bool> {
        self.vsync_req.take()
    }
    fn draw(&mut self, tick: FrameTick<'_>) -> Result<()> {
        self.lab
            .draw(tick.target, tick.size[0], tick.size[1], false)?;
        self.rendered += 1;
        let done = self.lab.opts.frames == Some(self.rendered);
        if self.report.elapsed().as_secs() >= 3 || done {
            println!("{}", self.lab.status);
            self.report = Instant::now();
        }
        Ok(())
    }
    fn should_exit(&self) -> bool {
        self.lab.opts.frames == Some(self.rendered)
    }
    fn event(
        &mut self,
        events: &ActiveEventLoop,
        event: WindowEvent,
        _size: [u32; 2],
    ) -> Result<()> {
        self.lab.controls.actions.window_event(&event);
        match event {
            WindowEvent::CursorMoved { position, .. } => {
                self.lab.move_pointer(position.x as f32, position.y as f32);
            }
            WindowEvent::MouseInput {
                button: MouseButton::Left,
                state,
                ..
            } => {
                if state.is_pressed() {
                    self.lab.press();
                } else {
                    self.lab.controls.drag = None;
                }
            }
            WindowEvent::CursorLeft { .. } | WindowEvent::Focused(false) => {
                self.lab.controls.pointer = None;
                self.lab.controls.drag = None;
            }
            WindowEvent::MouseWheel { delta, .. } => self.lab.zoom(match delta {
                MouseScrollDelta::LineDelta(_, y) => y,
                MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0,
            }),
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } if event.state.is_pressed() => {
                let d = &mut self.lab;
                match event.logical_key {
                    Key::Named(NamedKey::Escape) => events.exit(),
                    Key::Named(NamedKey::ArrowLeft) => {
                        d.camera_override = false;
                        d.gallery.orbit -= 0.08;
                    }
                    Key::Named(NamedKey::ArrowRight) => {
                        d.camera_override = false;
                        d.gallery.orbit += 0.08;
                    }
                    Key::Named(NamedKey::ArrowUp) => d.zoom(1.0),
                    Key::Named(NamedKey::ArrowDown) => d.zoom(-1.0),
                    _ if event.repeat => {}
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
                            self.vsync_req = Some(d.opts.vsync);
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }
            _ => {}
        }
        Ok(())
    }
}

pub fn run(opts: Options) -> Result<()> {
    let cfg = WindowConfig {
        title: "Vela · Shader Lab (GLSL vs TSL) | 1:Split 2:GLSL 3:TSL 4:Diff 5:Tex | Space:Pause | V:VSync | H:HUD".into(),
        size: [WIDTH, HEIGHT],
        vsync: opts.vsync,
        frames: opts.frames,
        ..Default::default()
    };
    run_window_with(cfg, move |adapter, format, size| {
        Ok(ShaderLabHost {
            lab: ShaderLab::new(opts, adapter, format, size[0], size[1])?,
            report: Instant::now(),
            rendered: 0,
            vsync_req: None,
        })
    })
}
