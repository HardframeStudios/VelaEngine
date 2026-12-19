# UI: kit views, charts, text editing & input

**Returning `impl View` from borrowed state?** See [editor lifetimes, large conditional panels, physical hit testing and interaction checks](editors.md). Keep the `Surface` and each `Editor`, not the temporary view.

Features: `ui` → base `Ui<M>`, borrowed-slice `Element` (`row/column/menu/text/button`), `UiInput`, `Painter`; no `Surface`/`Editor`/charts. `ui-kit` (= `ui` + kit) → composable `View` components, `Surface`, `Editor`, `Input`, `Command`, `Event`, `Palette`, `Paint`; `ui-charts` (= `ui-kit` + charts; default includes) → `bars`/`waveform`/`sparkline`/`chart`. `Hud` construction/begin/draw is [hud.md](hud.md); window pointer/grab is [desktop.md](desktop.md); action mapping is [input.md](input.md).

```rust
use vela::ui::{Painter, Rect, UiInput, kit::*};
#[derive(Clone, Copy, PartialEq, Eq)] enum Msg { Mute, Gain }
fn mixer(muted: bool, gain: f32) -> impl View<Msg> {
    card((heading("Audio"), switch("Mute", muted, Msg::Mute),
          slider(gain, Msg::Gain).disabled(muted))).gap(12.)
}
fn frame(s: &mut Surface<Msg>, hud: &mut impl Painter, bounds: Rect,
         input: UiInput<'_>, muted: &mut bool, gain: &mut f32) {
    match s.show(hud, bounds, input, mixer(*muted, *gain)) {
        Some(Event::Click(Msg::Mute)) => *muted = !*muted,
        Some(Event::Change(Msg::Gain, v)) => *gain = v,
        _ => {}
    }
}
```

- **Retained model + `Surface`:** keep `Surface<M>` across frames, preallocate `Surface::with_capacity(nodes, controls, label_bytes)` (implicit root counts as a node). Rebuild the view each frame from model state; no hooks, global IDs, closures or retained widget tree. Per frame: `build(rect, view)` → `update(input)` → `paint`/`paint_with`, or `show(painter, viewport, input, view)` (all three; returns at most one `Event`). View construction must be pure; reduce the event afterward to change the model.
- **Layout/components:** containers `row`, `column`, `card`, `tabs`, `radio_group`, `layers`, `dialog`, `spacer`, `divider`; text/status `heading`, `text`, `caption`, `badge`, `keycap`, `avatar`, `progress`, `meter`; controls `button`, `primary`, `checkbox`, `switch`, `radio`, `tab`, `chip`, `disclosure`, `swatch`, `field`, `slider`, `canvas`; charts `bars`, `waveform`, `sparkline`, values normalized `[0,1]`. Children can be tuples, arrays, `Option`, or `each(iterator)`; a view may emit siblings. `.grow(1.)` shares extra main-axis space; `.padding(..)`/`.inset(..)`; `.width/.height` are minima; `.gap(..)`, `.align(Align::Stretch|Start|Center|End)`, `.scale(..)`, `.color(..)`, `.accent(..)`, `.background(Paint|Color)`, `.disabled(..)`; slider `.step(amount)` is normalized (default 0.05). Smaller viewports scale the whole tree including hit targets (`zoom`). Rows center children; columns stretch them.
- **Messages/events:** use a unique stable `Msg` per mounted control (`M: Copy + Eq`), based on item ID rather than list index so reordering preserves focus/capture; list buttons emit `Msg::Open(item.id)`. `Surface::update` returns at most one `Event::{Click(M), Change(M, f32), Edit(M, Command)}` while replaying all pointer edges for focus/capture. `tabs`/`radio_group` form one keyboard stop (arrows/Home/End select). Slider emits normalized `Change` while dragging and on keyboard `Step`; field emits `Edit`.
- **Dialogs:** put one conditional `dialog(dismiss_msg, children)` last inside `layers((page, open.then(|| dialog(..))))`. Only dialog descendants receive focus/input; `Command::Dismiss` (Escape/Back) while open returns `Event::Click(dismiss_msg)` and clears capture; `Surface` restores prior focus on close. Put the safe action first. `dialog` is centered at intrinsic size.
- **Text editing:** `Editor { value, cursor }` (UTF-8 byte cursor). `field(&editor, placeholder, Msg::Name)` draws the scrolled window. Build `kit::Input { ui, command: Option<Command> }`; on `Event::Edit(id, cmd)` call `editor.apply(cmd)` to update your model. `Command::{Step(i32), Home, End, Insert(&str), Backspace, Delete, Dismiss, Place(byte)}`; `Insert` strips control chars; movement/deletion are Unicode scalar cells. Feed **every** key including repeats to the focused editor even between redraws (e.g. `screen.ui.focus == Some(Msg::Name)`): map arrows→Step±1, Home/End, Backspace/Delete, `event.text`→Insert; Escape→Dismiss when a dialog is open else exit. Otherwise store one command as `Some(cmd)` for the next `update` (`None` when no command is pending).
- **Pointer/keyboard input:** call `actions.window_event(&event)` once per incoming window event; per rendered frame `let ui = actions.ui_input(Click, Prev, Next, Accept);` UI first, gameplay after, then `actions.end_frame()`. Press captures the hit control; release completes only inside it (drag sliders keep capture outside their track); `Focused(false)` calls `actions.cancel()`, which clears transitions/states and sets `UiInput.cancel` for that frame and does not click; `remap`/`unbind`/`disconnect` append `Cancel` only when the composed persistent pointer-down state changes, never `Click`. Tab focus = override `ui.navigate = if shift { -1 } else { 1 }` when Tab is pressed. `accept` activates focused control when nothing is captured. Relative controls never capture. Use `surface.ui.buttons` or `hit_test` to route clicks between UI and scene.
- **Theme/canvas:** `surface.palette = Palette::DAY`/`NIGHT` or a custom `Palette`; colors and `.accent([r,g,b,a])` are **linear** RGBA bytes (not sRGB). `Paint::solid/gradient/outline` for backgrounds. `canvas(key)` reserves a node; `paint_with(&mut painter, |key, p, rect| ...)` paints custom content in tree order with `p` = `Scaled` implementing `Painter` and `rect` in logical pixels (it projects to physical). Base borrowed API: `Ui::default().update([x,y], UiInput, row(&[text("x"), button("Go", 1)]))`; no `Surface`/charts.
- **Pitfalls:** with `vela::prelude::*`, base `button/row/column/text` collide with kit components — use `use vela::ui::kit::*;` or qualify `kit::...`. `Painter` only requires `rect`/`text` (`panel` has a default fallback; `Hud` overrides); `Surface` requires a `Painter`. Call `end_frame` once after UI and gameplay consumers; do not call `Surface::update` without a fresh `build`; don't mutate the model inside a view.

Tests: `tests/cpu/gameplay.rs` (focus/capture/reorder/cancel), crate docs in `crates/vela-ui/src/kit/mod.rs`.
