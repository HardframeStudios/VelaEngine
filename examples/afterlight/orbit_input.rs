use super::orbit::drag;
use vela::glam::{Vec2, Vec3};
use vela::winit::{
    event::{MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::ActiveEventLoop,
    keyboard::{KeyCode, PhysicalKey},
};
#[derive(Default)]
pub(super) struct Input {
    cursor: Option<Vec2>,
    drag: Option<MouseButton>,
}
impl Input {
    pub(super) fn handle(
        &mut self,
        demo: &mut super::Chamber,
        events: &ActiveEventLoop,
        event: WindowEvent,
        height: u32,
    ) -> anyhow::Result<()> {
        match event {
            WindowEvent::MouseInput {
                state,
                button: button @ (MouseButton::Left | MouseButton::Right),
                ..
            } => {
                if state.is_pressed() {
                    self.drag = Some(button);
                } else if self.drag == Some(button) {
                    self.drag = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let pos = Vec2::new(position.x as f32, position.y as f32);
                if let (Some(last), Some(button)) = (self.cursor.replace(pos), self.drag) {
                    let angles = drag(pos - last, height, button);
                    demo.orbit(angles, 0.)?;
                }
            }
            WindowEvent::CursorLeft { .. } | WindowEvent::Focused(false) => {
                self.cursor = None;
                self.drag = None;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let amount = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y * 0.1,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 * 0.002,
                };
                demo.orbit(Vec3::ZERO, -amount)?;
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic: false,
                ..
            } if event.state.is_pressed() => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if code == KeyCode::Escape {
                        events.exit();
                    } else if !event.repeat
                        || matches!(
                            code,
                            KeyCode::ArrowUp
                                | KeyCode::ArrowDown
                                | KeyCode::ArrowLeft
                                | KeyCode::ArrowRight
                                | KeyCode::Equal
                                | KeyCode::Minus
                        )
                    {
                        demo.key(code)?;
                    }
                }
            }
            _ => (),
        }
        Ok(())
    }
}
