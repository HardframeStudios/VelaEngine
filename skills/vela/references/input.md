# Input

Features on `vela`: `input` (`Actions`, `Control`, `State`); `desktop` adds `vela::winit` (`KeyCode`, `MouseButton`, `window_event`); `gamepad` = `input` + `gilrs`; `ui` + `input` adds `ui_input`. Downstream `#[cfg(feature = "gamepad")]` checks your crate, not vela's: omit it or forward your feature.

```rust
use vela::prelude::*;
use vela::winit::{event::MouseButton, keyboard::KeyCode};
#[derive(Clone, Copy, PartialEq, Eq)]
enum Act { X, Y, Use, Click, Prev, Next, Accept }
let mut actions = Actions::default();
actions
    .bind(Act::X, KeyCode::KeyD).axis(Act::X, KeyCode::KeyA, -1., 0.)
    .bind(Act::Y, KeyCode::KeyS).axis(Act::Y, KeyCode::KeyW, -1., 0.)
    .bind(Act::Use, KeyCode::KeyE).bind(Act::Click, MouseButton::Left)
    .bind(Act::Prev, KeyCode::ArrowUp).bind(Act::Next, KeyCode::ArrowDown)
    .bind(Act::Accept, KeyCode::Enter);
```

```rust
// vela feature "gamepad": create Gilrs once, never per frame.
use vela::input::gamepad::{Axis, Button, Gilrs};
let mut pad = Gilrs::new().ok();
actions
    .axis(Act::X, (0, Axis::LeftStickX), 1., 0.15)
    .axis(Act::Y, (0, Axis::LeftStickY), -1., 0.15)
    .bind(Act::Use, (0, Button::South));
if let Some(pad) = pad.as_mut() { // each frame
    while let Some(e) = pad.next_event() { actions.gamepad_event(e); }
}
```

- **Frame:** feed events; each frame read `actions.direction(x, y)` (clamp 1), `actions.state(id)` (`State { value, pressed, released, .. }`, `down()`), `actions.ui_input(Click, Prev, Next, Accept)`, then `actions.end_frame()` once after all consumers (never in FixedUpdate). Edges latch until then (a tap may set both `pressed`/`released`; consume via `mem::take`/`|=`); relative controls and pointer transitions clear, absolute holds remain.
- **Bindings:** `bind` = `axis(id, ctrl, 1., 0.)`; `axis` needs finite scale and `0 <= dead_zone < 1` (invalid ignored). Bindings compose, negative scale inverts, opposites cancel. `Control::{Key(u32), Mouse(u32), MotionX/Y, WheelX/Y, PadButton(usize,u16), PadAxis(usize,u16)}`; `feed(ctrl, val)` drives them. `remap` clears old sources (waits next sample); `unbind`; `disconnect(pad)`; these recompose bindings and append `Cancel` only when the composed persistent pointer-down state changes. `cancel()` clears transitions, cursor and states without a click.
- **Events/gamepad:** call `window_event(&event)` once per incoming event; it handles physical non-synthetic non-repeat keys, mouse, `CursorMoved` (first sets `cursor`; later MotionX/Y), wheel, `CursorLeft`, `Focused(false)`→`cancel()` (sets `UiInput.cancel` until `end_frame`). Scale cursor to virtual resolution first (`examples/audio/window.rs`). `gamepad_event` handles `ButtonChanged`/`AxisChanged`/`Disconnected` only (ignores press/release; off on wasm/mobile).
- **UI:** `ui_input` → `UiInput { pointer, transitions, pressed, released, navigate, accept, cancel, .. }` (`pointer` from `actions.cursor`; `navigate = next.pressed - previous.pressed`). UI consumes actions first; ignore UI clicks with `vela::ui::hit_test(&ui.buttons, point)` after layout. Release inside captured control commits; remap/unbind/disconnect → `Cancel` only when composed persistent pointer-down changes; focus loss clears transitions and sets `UiInput.cancel`. Don't bind `MotionX/Y` to UI pointer.

Tests/examples: `tests/cpu/gameplay.rs`, `examples/gameplay.rs`, `examples/studio.rs`.
