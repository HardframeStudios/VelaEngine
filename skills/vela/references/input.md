# Input: `Actions<A>`, Mouse Look, Gamepad & UI

Features: `input` (`Actions`, `Control`, `State`), `desktop` (`KeyCode`, `MouseButton`, `window_event`), `gamepad` (`gilrs`), `ui`+`input` (`ui_input`). In a browser `vela_web::Event::feed` takes the place of `window_event` ([web](web.md)).

## Invariants

- **No `vela::input::Input` struct** — use `Actions<A>` with your `Copy + Eq` action enum `A`.
- **Mouse-look double-count:** `actions.window_event` converts `WindowEvent::CursorMoved` deltas into `Control::MotionX/Y`; if you feed `DeviceEvent::MouseMotion` while grabbed, **skip** forwarding `CursorMoved` to `window_event`.
- **Clamping rules:** relative `Control::{MotionX, MotionY, WheelX, WheelY}` accumulate **unbounded** `(raw + val) * scale` (no `[-1, 1]` clamp, no `dead_zone`) and zero in `end_frame()`. Non-relative controls clamp `raw` to `[-1, 1]`, apply `dead_zone`, then `* scale`. Read `actions.state(look_x).value` (not clamped `direction()`).
- **FixedUpdate latching:** latch `pressed` edges per rendered frame, consume once via `std::mem::take` in `FixedUpdate`, call `actions.end_frame()` **once per rendered frame** after UI and gameplay.

```rust
// Control::{ Key(u32), Mouse(u32), MotionX, MotionY, WheelX, WheelY, PadButton(usize,u16), PadAxis(usize,u16) }
// State   { value: f32, pressed: bool, released: bool, #[cfg(ui)] pointer_pressed, pointer_released, pressed_at, released_at } // .down() = value != 0.
use vela::{prelude::*, winit::{event::MouseButton, keyboard::KeyCode}};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Act { X, Y, Use, LookX, LookY, Click, Prev, Next, Accept }
let mut actions = Actions::default();
actions
    .bind(Act::X, KeyCode::KeyD).axis(Act::X, KeyCode::KeyA, -1., 0.)
    .bind(Act::Y, KeyCode::KeyS).axis(Act::Y, KeyCode::KeyW, -1., 0.)
    .bind(Act::Use, KeyCode::KeyE).bind(Act::Click, MouseButton::Left)
    .axis(Act::LookX, Control::MotionX, 1., 0.).axis(Act::LookY, Control::MotionY, 1., 0.)
    .bind(Act::Prev, KeyCode::ArrowUp).bind(Act::Next, KeyCode::ArrowDown).bind(Act::Accept, KeyCode::Enter);
// Gamepad (`gamepad`): create `Gilrs::new().ok()` ONCE; drain `pad.next_event()` into `actions.gamepad_event(&ev)`.
// UI first: feed `actions.ui_input(Act::Click, Act::Prev, Act::Next, Act::Accept)`, suppress gameplay click if UI captures, then `actions.end_frame()`.
```

## Orbit Camera Rig (`vela::input::{OrbitRig, OrbitInput, OrbitEvent}`)

`OrbitRig` stores spherical camera state (`yaw`, `pitch`, `distance`, `target`, clamp bounds) with `eye()`, `transform()`, `drag(dx, dy)`, `zoom(scroll)`, and `orbit_step(dt)` without duplicating spherical trig per scene. On desktop (`desktop` feature), `OrbitInput` tracks mouse drag/wheel state from `WindowEvent` and returns `OrbitEvent::{None, Moved, Reset}`.

- **Distinct scroll units for UI (`ui`+`input`):** `Actions` accumulates `MouseScrollDelta::LineDelta` in `actions.wheel_lines` and `PixelDelta` in `actions.wheel_pixels` separately (also injectable via `feed_wheel_lines` / `feed_wheel_pixels`), forwarding them to `UiInput::{scroll_lines, scroll_pixels}` (reset in `end_frame()` / `cancel()`). `vela::ui::kit::scroll_y` multiplies `scroll_lines` by logical `line_height` and divides `scroll_pixels` by `Surface::zoom`.
