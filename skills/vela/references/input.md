# Input: `Actions<A>`, Mouse Look, Gamepad & Orbit Rig

Features:
- `input`: `Actions`, `Control`, `State`, `OrbitRig`, `wheel_lines`/`wheel_pixels`, `feed_wheel_lines`/`feed_wheel_pixels` (`prelude`: `Actions`, `Control`).
- `input`+`desktop` (non-wasm/iOS; Android requires `android-preview`): `window_event`, `keyboard_input`, `OrbitInput`, `OrbitEvent` (keys/buttons from `vela::winit::{keyboard::KeyCode, event::MouseButton}`).
- `gamepad` (implies `input`, same platform gate): `vela::input::gamepad::{Axis, Button, Event, EventType, Gilrs}` (bind `(pad_id, Button::..)` / `(pad_id, Axis::..)`).
- `input`+`ui`: `ui_input`. In browsers, `vela_web::Event::feed` replaces `window_event`.

## Invariants

- **Mouse-look double-count:** `actions.window_event` turns `WindowEvent::CursorMoved` deltas into `Control::MotionX/Y`; when feeding `DeviceEvent::MouseMotion` while grabbed, skip forwarding `CursorMoved` to `window_event`.
- **Clamping & dead-zone:** `axis(act, ctrl, scale, dead_zone)` silently ignores bindings if `!scale.is_finite()` or `!(0.0..1.0).contains(&dead_zone)`. Relative controls (`MotionX/Y`, `WheelX/Y`) accumulate `raw` (clamped only to finite `f32`), skip `dead_zone`, scale by `scale`, and reset in `end_frame()`.
  Non-relative controls clamp `raw` to `[-1, 1]`, apply `dead_zone` rescaling `((|r| - dz).max(0) / (1 - dz)) * sign * scale`. Read `actions.state(look_x).value` (not `direction()`, which clamps vector length to `<= 1.0`).
- **Frame lifecycle & borrows:** latch `pressed` edges per rendered frame, consume once via `std::mem::take` in `FixedUpdate`, and call `actions.end_frame()` once per rendered frame after UI and gameplay.
  `actions.ui_input(...)` borrows `actions` — drop it before `end_frame()`. Call `actions.cancel()` on focus loss (clears held state and wheel deltas); use `unbind`/`remap`/`disconnect(pad)` for dynamic bindings.
- **Distinct scroll units (`input`):** `Actions` accumulates `LineDelta` in `wheel_lines` and `PixelDelta` in `wheel_pixels` separately (injectable via `feed_wheel_lines`/`feed_wheel_pixels`, reset by `end_frame()`/`cancel()`). With `ui`+`input`, `ui_input` forwards both to `UiInput::{scroll_lines, scroll_pixels}`.

```rust
// Control::{ Key(u32), Mouse(u32), MotionX, MotionY, WheelX, WheelY, PadButton(usize, u16), PadAxis(usize, u16) }
// State { value: f32, pressed: bool, released: bool, /* ui: */ pointer_pressed, pointer_released, pressed_at, released_at } // .down() = value != 0.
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

- **`OrbitRig`** (stateless unit struct, axis-free arcball):
  - `OrbitRig::drag(delta: Vec2, height: u32, roll: bool) -> Vec3` (1 viewport height = `π` rad).
  - `OrbitRig::apply(camera: &mut Transform, pivot: Vec3, angles: Vec3, zoom: f32, min_dist: f32, max_dist: f32)` rotates around `pivot` and scales radius by `exp(zoom)` clamped to `[min_dist, max_dist]`.
- **`OrbitInput` (`input`+`desktop`):** `{ pub cursor: Option<Vec2>, pub drag: Option<MouseButton> }` — `orbit.handle(&event, height) -> Option<OrbitEvent>` (`Orbit { angles: Vec3, zoom: f32 } | Key(KeyCode) | Exit`; LMB orbits, RMB rolls, wheel zooms, Esc returns `Exit`; key repeats filtered except arrows/`Equal`/`Minus`).
