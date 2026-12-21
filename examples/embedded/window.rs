//! A native surface is just another destination for the shared Demo.
use super::{Demo, Options, SIZE};
use anyhow::Result;
use vela::{
    devtools::Inspector,
    gpu::wgpu as w,
    preview::{FrameTick, WindowConfig, WindowHost, run_window_with},
    winit::{event::WindowEvent, event_loop::ActiveEventLoop},
};

struct EmbeddedHost {
    demo: Demo,
    limit: Option<u64>,
}

impl WindowHost for EmbeddedHost {
    fn device(&self) -> &w::Device {
        &self.demo.renderer.device
    }
    fn queue(&self) -> &w::Queue {
        &self.demo.renderer.queue
    }
    fn inspector(&mut self) -> Option<&mut Inspector> {
        Some(&mut self.demo.inspector)
    }
    fn draw(&mut self, tick: FrameTick<'_>) -> Result<()> {
        self.demo.render(tick.target, None)
    }
    fn event(
        &mut self,
        events: &ActiveEventLoop,
        event: WindowEvent,
        _size: [u32; 2],
    ) -> Result<()> {
        if let WindowEvent::KeyboardInput { event, .. } = event
            && event.state.is_pressed()
            && matches!(
                event.logical_key,
                vela::winit::keyboard::Key::Named(vela::winit::keyboard::NamedKey::Escape)
            )
        {
            events.exit();
        }
        Ok(())
    }
    fn should_exit(&self) -> bool {
        self.limit.is_some_and(|limit| self.demo.frame >= limit)
    }
}

pub fn run(options: Options) -> Result<()> {
    let cfg = WindowConfig {
        title: "Vela / Embedded".into(),
        size: SIZE,
        vsync: true,
        frames: options.frames,
        ..Default::default()
    };
    let limit = options.frames.map(u64::from);
    run_window_with(cfg, move |adapter, format, size| {
        Ok(EmbeddedHost {
            demo: Demo::new(adapter, format, size)?,
            limit,
        })
    })
}
