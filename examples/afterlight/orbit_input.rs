use vela::{
    input::{OrbitEvent, OrbitInput},
    winit::{event::WindowEvent, event_loop::ActiveEventLoop},
};

#[derive(Default)]
pub(super) struct Input(OrbitInput);

impl Input {
    pub(super) fn handle(
        &mut self,
        demo: &mut super::Chamber,
        events: &ActiveEventLoop,
        event: WindowEvent,
        height: u32,
    ) -> anyhow::Result<()> {
        match self.0.handle(&event, height) {
            Some(OrbitEvent::Orbit { angles, zoom }) => demo.orbit(angles, zoom)?,
            Some(OrbitEvent::Key(code)) => demo.key(code)?,
            Some(OrbitEvent::Exit) => events.exit(),
            None => (),
        }
        Ok(())
    }
}
