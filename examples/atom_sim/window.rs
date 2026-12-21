//! Interactive uncapped-FPS desktop window for `examples/atom.rs`.
use super::{AtomDemo, HEIGHT, Options, WIDTH, hud::Command};
use anyhow::Result;
use std::time::Instant;
use vela::{
    devtools::Inspector,
    gpu::{self, wgpu as w},
    preview::{FrameTick, WindowConfig, WindowHost, run_window_with},
    winit::{
        event::WindowEvent,
        event_loop::ActiveEventLoop,
        keyboard::{Key, NamedKey},
    },
};

struct AtomHost {
    demo: AtomDemo,
    report: Instant,
    rendered: u32,
    vsync_req: Option<bool>,
}

impl WindowHost for AtomHost {
    fn device(&self) -> &w::Device {
        &self.demo.device
    }
    fn queue(&self) -> &w::Queue {
        &self.demo.queue
    }
    fn inspector(&mut self) -> Option<&mut Inspector> {
        Some(&mut self.demo.dt_bridge.inspector)
    }
    fn on_present_mode(&mut self, mode: w::PresentMode) {
        self.demo.present_label = format!("{mode:?}");
    }
    fn resize(&mut self, size: [u32; 2]) {
        self.demo.depth = gpu::depth_texture(&self.demo.device, size[0], size[1]);
    }
    fn draw(&mut self, tick: FrameTick<'_>) -> Result<()> {
        self.demo
            .draw(tick.target, tick.size[0], tick.size[1], false)?;
        if let Some(command) = self.demo.overlay.command.take() {
            apply(&mut self.demo, command);
        }
        self.rendered += 1;
        let done = self.demo.opts.frames.is_some_and(|n| self.rendered >= n);
        if self.report.elapsed().as_secs() >= 2 || done {
            println!("{}", self.demo.status);
            self.report = Instant::now();
        }
        Ok(())
    }
    fn should_exit(&self) -> bool {
        self.demo.opts.frames.is_some_and(|n| self.rendered >= n)
    }
    fn take_vsync_request(&mut self) -> Option<bool> {
        self.vsync_req.take()
    }
    fn event(
        &mut self,
        events: &ActiveEventLoop,
        event: WindowEvent,
        _size: [u32; 2],
    ) -> Result<()> {
        self.demo.overlay.actions.window_event(&event);
        if let WindowEvent::KeyboardInput {
            event,
            is_synthetic: false,
            ..
        } = event
            && event.state.is_pressed()
        {
            let d = &mut self.demo;
            match event.logical_key {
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
                _ if event.repeat => {}
                Key::Named(NamedKey::Space) => apply(d, Command::Pause),
                Key::Character(c) => match c.to_ascii_lowercase().as_str() {
                    "c" => apply(d, Command::Cloud),
                    "h" => d.opts.hud = !d.opts.hud,
                    "v" => {
                        d.opts.vsync = !d.opts.vsync;
                        self.vsync_req = Some(d.opts.vsync);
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
        Ok(())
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

pub fn run(opts: Options) -> Result<()> {
    let cfg = WindowConfig {
        title: format!(
            "Vela · {} | Arrows: orbit/zoom | 1-4 or [/]: atoms | C: cloud | V: VSync | Space: pause",
            opts.element.isotope
        ),
        size: [WIDTH, HEIGHT],
        vsync: opts.vsync,
        frames: opts.frames,
        ..Default::default()
    };
    run_window_with(cfg, move |adapter, format, size| {
        Ok(AtomHost {
            demo: AtomDemo::new(opts, adapter, format, size[0], size[1])?,
            report: Instant::now(),
            rendered: 0,
            vsync_req: None,
        })
    })
}
