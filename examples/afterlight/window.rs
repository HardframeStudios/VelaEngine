//! Thin adapter connecting `Chamber`/`Input`/`Options` examples to `vela::preview::run_window_with`.
use super::{Chamber, Input, Options, SIZE, TITLE};
use anyhow::Result;
use vela::{
    devtools::Inspector,
    gpu::wgpu as w,
    preview::{FrameTick, WindowConfig, WindowHost, run_window_with},
    winit::{event::WindowEvent, event_loop::ActiveEventLoop},
};

struct Adapter {
    demo: Chamber,
    input: Input,
}

impl WindowHost for Adapter {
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
        self.demo.draw(tick.target, tick.dt)
    }
    fn event(
        &mut self,
        events: &ActiveEventLoop,
        event: WindowEvent,
        size: [u32; 2],
    ) -> Result<()> {
        self.input.handle(&mut self.demo, events, event, size[1])
    }
    fn should_exit(&self) -> bool {
        self.demo.opts.frames.map(u64::from) == Some(self.demo.clock.frame)
    }
}

pub(super) fn run(options: Options) -> Result<()> {
    let cfg = WindowConfig {
        title: TITLE.into(),
        size: SIZE,
        vsync: options.vsync,
        frames: options.frames,
        ..Default::default()
    };
    run_window_with(cfg, move |adapter, format, size| {
        Ok(Adapter {
            demo: Chamber::new(adapter, format, size, options)?,
            input: Input::default(),
        })
    })
}
