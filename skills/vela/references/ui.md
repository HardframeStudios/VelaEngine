# UI, `vela::ui::kit` & Retained Editors

Features: `ui` (`Ui`, `UiInput`, `TextureId`), `ui-kit` (`Surface`, `Editor`, `Palette`, layout, `scroll_y`, `table`, `canvas_drag`, `image`), `ui-charts` (in `default`, implies `ui-kit`: `bars`, `waveform`, `sparkline`), `ui-editor` (opt-in, implies `ui-kit`: `dropdown_trigger`/`dropdown_popup`, `virtual_list`, `color_input`/`ColorEditor`).

## Invariants

- **`prelude::*` shadows `ui::kit`:** base `button`/`row`/`column`/`text` collide with kit — import `use vela::ui::kit::*;` or qualify `kit::...`.
- **Linear RGBA bytes:** colors are linear `[r, g, b, a]` bytes (not sRGB).
- **Immediate view / retained state:** retain `Surface<M>` for focus/capture and `Editor` per text field; build a fresh view each frame (borrows inputs only until mounted, while the returned `Event` may borrow input text).
  `Surface::update` requires a fresh `build` and returns at most one `Event::{Click(M), Change(M, f32), Edit(M, Command), Drag(M, Drag), Scroll(M, f32)}` — reduce after `show`/`paint`.
- **Stable IDs:** use unique item-ID `Msg` (`Copy + Eq`), not list indices, so focus and capture survive reordering.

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

## Components & Modifiers (`ui-kit`)

- **Containers:** `row` (centers), `column` (stretches), `card`, `tabs`, `radio_group`, `layers`, `dialog(dismiss, body)` (last in `layers`, traps kit focus, `Command::Dismiss` → `Click(dismiss)`), `spacer`, `divider`.
- **Display & charts:** `heading`, `text`, `caption`, `badge`, `keycap`, `avatar`, `progress`, `meter`; (`ui-charts`) `bars`, `waveform`, `sparkline` (`[0, 1]`).
- **Controls:** `button`, `primary`, `checkbox`, `switch`, `radio`, `tab`, `chip`, `disclosure`, `swatch`, `field`, `slider`, `canvas(key)` (painted via `paint_with`).
- **Modifiers:** `.grow(1.)`, `.padding(..)`, `.inset(..)`, `.width`/`.height` (minima), `.gap(..)`, `.align(Stretch|Start|Center|End)`, `.scale(..)`, `.color(..)`, `.accent(..)`,
  `.background(Color | Paint::solid(c, r) | Paint::gradient(top, bot, r))` (`.outline(width)` is a method on `Paint`), `.disabled(..)`, `.step(f32)` (slider, default `0.05`), `.draggable(id)` (canvas), `.line_height(f32)` (`scroll_y`, default `36.`).
- **Children:** `()`, tuples `1..=12`, arrays, `Option`, `each(iter)`. For mutually exclusive large panels (avoiding `Option<LargeView>` stack size), implement `View<M>` on a small enum of references and mount only the active variant in `fn mount(self, tree: &mut Tree<M>)`.
- **Text editing:** feed every key + repeat while focused (`surface.ui.focus == Some(Msg::Name)`) via `Command::{Step(±1), Page(±1), Home, End, Insert(&str), Backspace, Delete, Dismiss, Place(byte)}`. Dispatch each key separately without replaying pointer edges per key; `Editor` cursors are UTF-8 byte offsets. Tab focus: override `ui.navigate = if shift { -1 } else { 1 }`.
- **Coordinates, DPI & hit rects:** `surface.tree.nodes` and `paint_with` (`Scaled` painter) use logical coords (`physical = surface.origin + surface.zoom * logical` — do not scale twice); `surface.ui.buttons` holds physical hit rects.
  Use `build_scaled(viewport, pixels_per_unit, view)` / `show_scaled(...)` for DPI + fit scaling. Query modal/clip-filtered physical hit targets via `surface.hit_rect(id)` / `surface.hit_center(id)`, or unclipped node physical bounds via `surface.screen_rect(id)` and arbitrary logical rects via `surface.project(rect)`.
- **Capture & focus ownership:** `surface.ui.capture` keeps slider and `canvas_drag` drags active outside their rects; `surface.ui.hover` tracks controls only. Dialogs trap kit focus, not host shortcuts. Cancel capture and release camera cursor grab on focus loss.
- **Scrolling (`scroll_y`):** `scroll_y(id, offset, max_height, children).line_height(36.)` (or `scroll_y_with` + `ScrollState`) clips hits & hardware scissors (clip stack depth limit: `8`), maps `scroll_lines * line_height` vs `scroll_pixels / zoom`, and reveals focus via `Event::Scroll(id, next)`.
- **Tables, canvas drag & images:**
  - `table(children)` + `selectable_row(selected, id, children)`: aligned non-grow columns with one hit/focus target.
  - `canvas_drag(key, id)` (or `canvas(key).draggable(id)`): emits `Event::Drag(id, Drag { phase: DragPhase::{Start, Move, End, Cancel}, position, delta, origin })` in canvas-local logical coords.
  - `image(TextureId, uv)` / `image_full(TextureId)` (with `hud-images`): `uv` is **`[u, v, du, dv]`** (offset + size, not `[u0, v0, u1, v1]`).

## Opt-In Editor Widgets (`ui-editor`) & Headless Testing

- **Dropdown:** `DropdownState { open, selected, scroll }`, `DropdownItem::{Group(&str), Option { label, value, disabled }}`; mount `dropdown_trigger(label, state.open, trigger_id)` inline + `dropdown_popup(trigger_id, dismiss_id, scroll_id, max_height, state, &items, map_opt)` last in `layers(...)`.
  On open, focuses the matching enabled `Option` once and emits `Event::Scroll(scroll_id, next)` (unmatched values stay unfocused until Arrow/pointer; also via `AnchoredPopup::with_initial_focus`). Skips `Group` headings, flips above/below viewport, pages on `Command::Page(±1)`/Home/End without committing, dismisses on Escape/click-outside, restores focus to `trigger_id`.
- **Virtual list:** `VirtualListState::new(total_rows, row_extent, viewport)` + `let range = state.visible_range(1);` + `virtual_list(scroll_id, state, range, children)`. Mounts only visible rows; supports wheel, `Command::Page(±1)`, `reveal_index`, `reveal_by_id`.
- **Color input:** `ColorEditor` (`Copy`; `.open()`, `.linear()`, `.linear_f32()`) + `color_input(editor, &palette, ColorInputIds { channels: [M; 3], palette: F, cancel: M, apply: M })` + `color_input_reduce(&mut editor, &palette, &ids, event) -> bool`. Helpers: `SRGB_TO_LINEAR_U8`, `srgb_to_linear`, `srgb_to_linear_rgb([u8; 3]) -> Color`, `linear_to_srgb`.
- **Headless interaction testing:** call `surface.build(viewport, view)`, get modal/clip-filtered physical coords via `surface.hit_center(id)` / `surface.hit_rect(id)` (not `surface.control(id)`, which returns unclipped logical `&Layout`), and feed `UiInput { pointer: Some(pt), pressed: true, released: true, ..Default::default() }` into `surface.update(...)`.
