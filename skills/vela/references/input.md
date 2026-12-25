# Input: `Actions<A>`, Mouse Look, Gamepad & Orbit Rig

Features: `input` (`Actions`, `Control`, `State`, `OrbitRig`), `desktop` (`KeyCode`, `MouseButton`, `window_event`, `OrbitInput`, `OrbitEvent`), `gamepad` (`vela::input::gamepad::Gilrs`), `ui`+`input` (`ui_input`). In browsers `vela_web::Event::feed` replaces `window_event`.

## Invariants

- **No `vela::input::Input` struct:** use `Actions<A>` with your `Copy + Eq` action enum `A`.
- **Mouse-look double-count:** `actions.window_event` converts `WindowEvent::CursorMoved` deltas into `Control::MotionX/Y`; when feeding `DeviceEvent::MouseMotion` while grabbed, skip forwarding `CursorMoved` to `window_event`.
- **Clamping rules:** relative `Control::{MotionX, MotionY, WheelX, WheelY}` accumulate **unbounded** `(raw + val) * scale` (no `[-1, 1]` clamp, no `dead_zone`) and reset in `end_frame()`. Non-relative controls clamp `raw` to `[-1, 1]`, apply `dead_zone`, then multiply by `scale`. Read `actions.state(look_x).value` (not clamped `direction()`).
- **FixedUpdate latching & borrows:** latch `pressed` edges per rendered frame, consume once via `std::mem::take` in `FixedUpdate`, and call `actions.end_frame()` once per rendered frame after UI and gameplay. `actions.ui_input(...)` returns `UiInput<'_>` borrowing `actions` — drop it before calling `actions.end_frame()`.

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
// Gamepad (`gamepad`, `use vela::input::gamepad::Gilrs;`): create `Gilrs::new().ok()` once;
// drain `while let Some(ev) = pad.next_event() { actions.gamepad_event(ev); }` (takes Event by value).
// UI first: pass `actions.ui_input(Act::Click, Act::Prev, Act::Next, Act::Accept)`, suppress gameplay click if UI captures, then `actions.end_frame()`.
```

## Orbit Camera Rig (`vela::input::{OrbitRig, OrbitInput, OrbitEvent}`)

- **`OrbitRig`** is a **stateless unit struct** for axis-free trackball/arcball orbiting (no world-up pole):
  - `OrbitRig::drag(delta: Vec2, height: u32, roll: bool) -> Vec3` (1 viewport height = `π` rad).
  - `OrbitRig::apply(camera: &mut Transform, pivot: Vec3, angles: Vec3, zoom: f32, min_dist: f32, max_dist: f32)` rotates `camera` and its offset around `pivot` and clamps radius.
- **`OrbitInput` (`desktop`):** `{ pub cursor: Option<Vec2>, pub drag: Option<MouseButton> }` — call `orbit.handle(&event, height) -> Option<OrbitEvent>` where `OrbitEvent` is `Orbit { angles: Vec3, zoom: f32 } | Key(KeyCode) | Exit`.
- **Distinct scroll units (`ui`+`input`):** `Actions` accumulates `LineDelta` in `actions.wheel_lines` and `PixelDelta` in `actions.wheel_pixels` separately (injectable via `feed_wheel_lines`/`feed_wheel_pixels`) and forwards both to `UiInput::{scroll_lines, scroll_pixels}` (reset on `end_frame()`/`cancel()`). `kit::scroll_y` multiplies `scroll_lines` by logical `line_height` and divides `scroll_pixels` by `Surface::zoom`.
