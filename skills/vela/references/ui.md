# UI & `vela::ui::kit`

Features: `ui` (`Ui`, `UiInput`, `TextureId`), `ui-kit` (`Surface`, `Editor`, `Palette`, layout, `scroll_y`, `table`, `canvas_drag`, `image`), `ui-charts` (`bars`, `waveform`, `sparkline`), `ui-editor` (opt-in `dropdown_trigger`/`dropdown_popup`, `virtual_list`, `color_input`/`ColorEditor`).

## Invariants

- **`prelude::*` shadows `ui::kit`:** base `button`/`row`/`column`/`text` collide with kit — import `use vela::ui::kit::*;` or qualify `kit::...`.
- **Colors are LINEAR RGBA bytes** (`[r, g, b, a]`, not sRGB). `Surface::update` requires a fresh `build` each frame and returns at most one `Event::{Click(M), Change(M, f32), Edit(M, Command), Drag(M, Drag), Scroll(M, f32)}` — keep view construction pure, reduce the event afterward.
- **Stable IDs:** use unique item-ID `Msg` (`Copy + Eq`), not list indices, so focus and capture survive reordering.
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

- **Components:** containers `row` (centers), `column` (stretches), `card`, `tabs`, `radio_group`, `layers`, `dialog(dismiss, body)` (last in `layers`, traps focus, `Command::Dismiss` → `Click(dismiss)`), `spacer`, `divider`; display `heading`, `text`, `caption`, `badge`, `keycap`, `avatar`, `progress`, `meter`; controls `button`, `primary`, `checkbox`, `switch`, `radio`, `tab`, `chip`, `disclosure`, `swatch`, `field`, `slider`, `canvas(key)` (painted via `paint_with` in logical coords); charts (`ui-charts`) `bars`, `waveform`, `sparkline` (`[0, 1]`).
- **Modifiers:** `.grow(1.)`, `.padding(..)`, `.inset(..)`, `.width`/`.height` (minima), `.gap(..)`, `.align(Stretch|Start|Center|End)`, `.scale(..)`, `.color(..)`, `.accent(..)`, `.background(Paint::solid(c, r) | Paint::gradient(top, bot, r))` (`.outline(width)` is a builder method on `Paint`, not a constructor), `.disabled(..)`. Children: tuples (`1..12`), arrays, `Option`, `each(iter)`.
- **Text editing:** feed every key + repeat while focused (`surface.ui.focus == Some(Msg::Name)`) via `Command::{Step(±1), Page(±1), Home, End, Insert(&str), Backspace, Delete, Dismiss, Place(byte)}`. Tab focus: override `ui.navigate = if shift { -1 } else { 1 }`.
- **DPI-aware layout:** `surface.build_scaled(viewport, pixels_per_unit, view)` / `show_scaled(...)` composes display DPI with fit-to-viewport scaling and projects `surface.ui.buttons` hit rects in one pass. Query interactive targets via `surface.hit_rect(id)` / `surface.hit_center(id)` (modal-filtered when a dialog/popup is open), or any built node's physical bounds via `surface.screen_rect(id)` and arbitrary logical rects via `surface.project(rect)` (independent of modal scope).
- **Scrolling, tables, canvas drag & images (`ui-kit`):**
  - `scroll_y(id, offset, max_height, children).line_height(36.)` (or `scroll_y_with` + `ScrollState`): bounded height, hardware scissor via `Painter::set_clip`, clipped pointer hits, `scroll_lines` vs `scroll_pixels / zoom` wheel handling, reveal-on-focus (`Event::Scroll(id, next)`).
  - `table(children)` + `selectable_row(selected, id, children)`: horizontal flex rows with one hit/focus target and aligned non-grow columns.
  - `canvas_drag(key, id)` (or `canvas(key).draggable(id)`): native pointer capture emitting `Event::Drag(id, Drag { phase: Start|Move|End|Cancel, position, delta, origin })` in logical coords.
  - `image(TextureId, uv)` / `image_full(TextureId)`: draws registered GPU textures via `Painter::image` (pair with `hud-images`). **`uv` is `[u, v, du, dv]` (offset + size, not `[u0, v0, u1, v1]`).**
- **Opt-in editor widgets (`ui-editor`):**
  - **Dropdown:** `DropdownState { open, selected, scroll }`, `DropdownItem::{Group(&str), Option { label, value, disabled }}`; mount `dropdown_trigger(label, state.open, trigger_id)` inline + `dropdown_popup(trigger_id, dismiss_id, scroll_id, max_height, state, &items, map_opt)` last in `layers(...)`. On open, focuses the matching enabled `Option` once and emits `Event::Scroll(scroll_id, next)` to bring off-screen selections into view (unmatched/custom values stay unfocused until Arrow/pointer input; also available via `AnchoredPopup::with_initial_focus`). Skips `Group` headings, flips above/below viewport, pages on `Command::Page(±1)`/Home/End without committing, dismisses on Escape/click-outside, restores focus to `trigger_id`.
  - **Virtual list:** `VirtualListState::new(total_rows, row_extent, viewport)` + `let range = state.visible_range(1);` + `virtual_list(scroll_id, state, range, children)`. Mounts only visible rows; handles wheel, `Command::Page(±1)`, `reveal_index`, `reveal_by_id`.
  - **Color input:** `ColorEditor` (`Copy`) + `color_input(editor /* by value */, &palette, ColorInputIds { .. })` + `color_input_reduce(&mut editor, &palette, &ids, event) -> bool` with sRGB byte sliders, swatches, before/after preview, cancel/restore, and `SRGB_TO_LINEAR_U8` / `srgb_to_linear` / `srgb_to_linear_rgb([u8; 3]) -> Color` / `linear_to_srgb`.

## Scrollbar Drag, Modals/Popups, Color Readouts & Polylines

- `Surface` natively handles scrollbar thumb dragging and track page jumps before child buttons (`ScrollState::scrollbar_geometry`, `drag_offset_at`, `ScrollbarDrag`, `reduce_scrollbar_drag`).
- Modal overlays preserve clipped background scroll state (`Tree::has_scroll`), and `Role::Popup` (`dropdown_popup`) constrains child scroll viewports and paint/hit clips to the clamped popup bounds.
- `kit::color_input_with(id, rgb, opts: ColorInputOptions { palette_columns, show_srgb_readouts })` renders configurable swatch grids and zero-alloc `0..=255` + `#RRGGBB` sRGB readouts.
- `Painter::polyline(&mut self, points: &[[f32; 2]], thickness: f32, color: [u8; 4])` draws clipped anti-aliased round-capped polylines (single-batch capsule SDF on `Hud`).
