# Stateful Editors with `vela::ui::kit`

Feature: `ui-kit` (for full component/widget API see `ui.md`). Retain `Surface<M>` for focus and capture, `Editor` for each editable value, and model state for everything else. Build a fresh view per frame: the view borrows inputs only until mounted, while the returned `Event` can borrow input text.

## Returning a Borrowed `View`

```rust
use vela::ui::kit::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Msg { Name, Apply }

fn panel<'a>(title: &'a str, editor: &'a Editor) -> impl View<Msg> + 'a {
    card((heading(title), field(editor, "Name", Msg::Name),
          button("Apply", Msg::Apply)))
}
```

- Multiple borrowed inputs share one lifetime `'a`; generic value messages need `M: Copy + Eq + 'a`; `Copy` numeric values need no lifetime. Write dynamic labels into retained scratch `String`s instead of returning references to temporary `format!` strings.
- `surface.build(viewport, panel(title, &editor))` consumes the view. Call `surface.update(input)` once, then `surface.paint(painter)` or `paint_with`, then reduce the event (`show` runs the first three steps). On `Event::Edit(Msg::Name, cmd)` call `editor.apply(cmd)`; updated labels appear on the next build.
- Tuples support `1..=12` children (`each` for repeated items). `Option<LargeView>` reserves inline stack space — for mutually exclusive large panels, implement `View<Msg>` on a small enum of references and mount only the active variant in `fn mount(self, tree: &mut Tree<Msg>)`.

## Coordinates & Input Ownership

- `surface.ui.buttons` stores physical hit rects; `surface.tree.nodes` uses logical coords (`physical = surface.origin + surface.zoom * logical`). Use `build_scaled(viewport, scale_factor, view)` to combine DPI with fit-to-viewport scaling in one pass.
- `canvas(key)` with `paint_with` receives a logical rect and a `Scaled` painter (do not scale twice). `canvas_drag(key, id)` handles viewport orbit/pan drags (`Event::Drag`); `kit::image(TextureId, [u, v, du, dv])` displays cached GPU swatches (`hud-images`). `Editor` cursors use UTF-8 byte offsets; bitmap `Hud` renders ASCII only.
- Feed `Actions` every window event and preserve ordered `UiInput.transitions` or single-tap edges. While `surface.ui.capture` is set, a slider owns the drag even outside its track; `surface.ui.hover` tracks controls, not arbitrary painted backgrounds. An open dialog traps kit focus, not unrelated host shortcuts.
- `update` returns at most one event. For a focused editor, apply every incoming key in order (including repeats) — do not coalesce multiple edits into one pending command, dispatch a handled key twice, or replay pointer edges per key. On focus loss, cancel capture and release camera cursor grab.

## Headless Interaction Verification

After `build`, `surface.control(id)` finds an enabled non-dialog control; drive physical pointer edges from its actual hit rect:

```rust
let mut surface = Surface::with_capacity(16, 4, 128);
let editor = Editor::default();
surface.build([0., 0., 640., 360.], panel("Object", &editor));
let pt = surface.hit_center(Msg::Apply).ok_or("Apply not mounted")?;
let event = surface.update(vela::ui::UiInput {
    pointer: Some(pt),
    pressed: true, released: true, ..Default::default()
});
assert!(matches!(event, Some(Event::Click(Msg::Apply))));
```

Also verify release-outside, cancellation, Tab + Accept, Escape in a dialog, `Insert("ab") → Backspace → Insert("c")` → `"ac"`, and model updates after reduction across compact and normal viewport sizes (a pixel capture with default input verifies paint, not interaction).
