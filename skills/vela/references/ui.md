# UI & `vela::ui::kit`

Features: `ui` (base `Ui`, `UiInput`), `ui-kit` (`Surface`, `Editor`, `Palette`, widgets), `ui-charts` (`bars`, `waveform`, `sparkline`). Stateful borrowed panels & tests → [editors.md](editors.md).

## Invariants

- **`prelude::*` shadows `ui::kit`:** base `button`/`row`/`column`/`text` collide with kit — always `use vela::ui::kit::*;` or qualify `kit::...`.
- **Colors are LINEAR RGBA bytes** (`[r,g,b,a]`, not sRGB). `Surface::update` requires a fresh `build` each frame and returns at most 1 `Event::{Click(M), Change(M, f32), Edit(M, Command)}` — keep view construction pure, reduce event afterward.
- **Stable IDs:** use unique item-ID `Msg` (`Copy + Eq`), not list indices, so focus/capture survive reordering.
- **Input order:** `actions.window_event(&ev)` → `actions.ui_input(Click, Prev, Next, Accept)` → UI first, gameplay second → `actions.end_frame()` once per frame.

## Retained `Surface` + `Editor` Loop

```rust
use vela::ui::kit::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Msg { Name, Gain, Go, Close }

let mut surface = Surface::<Msg>::with_capacity(32, 8, 256); // keep across frames; root counts as 1 node
surface.palette = Palette::NIGHT; // or Palette::DAY
let mut editor = Editor { value: String::new(), cursor: 0 };
let mut gain = 0.5_f32;
let view = card((
    heading("Control"),
    field(&editor, "Name", Msg::Name),
    slider(gain, Msg::Gain).step(0.05),
    row((primary("Go", Msg::Go), button("Close", Msg::Close))),
));
if let Some(ev) = surface.show(&mut painter, [0., 0., w, h], Input { ui, command }, view) {
    match ev {
        Event::Edit(Msg::Name, cmd) => { editor.apply(cmd); }
        Event::Change(Msg::Gain, v) => { gain = v; }
        Event::Click(Msg::Go) => { /* act */ }
        _ => {}
    }
}
```

- **Components:** containers `row` (centers), `column` (stretches), `card`, `tabs`, `radio_group`, `layers`, `dialog(dismiss, body)` (last in `layers`, traps focus, `Command::Dismiss` → `Click(dismiss)`), `spacer`, `divider`; display `heading`, `text`, `caption`, `badge`, `keycap`, `avatar`, `progress`, `meter`; controls `button`, `primary`, `checkbox`, `switch`, `radio`, `tab`, `chip`, `disclosure`, `swatch`, `field`, `slider`, `canvas(key)` (painted via `paint_with` in logical coords); charts (`ui-charts`) `bars`, `waveform`, `sparkline` (`[0,1]`).
- **Modifiers:** `.grow(1.)`, `.padding(..)`, `.inset(..)`, `.width/.height` (minima), `.gap(..)`, `.align(Stretch|Start|Center|End)`, `.scale(..)`, `.color(..)`, `.accent(..)`, `.background(Paint::solid|gradient|outline)`, `.disabled(..)`. Children: tuples (1..12), arrays, `Option`, `each(iter)`.
- **Text editing:** feed every key + repeat when focused (`surface.ui.focus == Some(Msg::Name)`) via `Command::{Step(±1), Home, End, Insert(&str), Backspace, Delete, Dismiss, Place(byte)}`. Tab focus: override `ui.navigate = if shift { -1 } else { 1 }`.
