# Stateful editors with `vela::ui::kit`

Feature `ui-kit`. [UI](ui.md) lists components. Retain `Surface<M>` for focus and capture, `Editor` for each editable value, and model state for everything else. Build a fresh view. The view borrows its inputs only until it is mounted; the event can borrow **input text**.

## Returning a borrowed View

```rust
use vela::ui::kit::*;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Msg { Name, Apply }

fn panel<'a>(title: &'a str, editor: &'a Editor) -> impl View<Msg> + 'a {
    card((heading(title), field(editor, "Name", Msg::Name),
          button("Apply", Msg::Apply)))
}
```

- Multiple borrowed inputs? Give the data retained by the returned view a common lifetime (`'a` here). For a generic message captured by value, use `M: Copy + Eq + 'a`. Copied numeric properties need no lifetime. Don't return a reference to a temporary `format!`; write labels into retained scratch strings before building.
- `surface.build(viewport, panel(title, &editor))` consumes the view. Call `surface.update(input)` once, then `surface.paint(painter)` or `paint_with`, then reduce the event. `show` combines the first three steps. On `Event::Edit(Msg::Name, cmd)` call `editor.apply(cmd)`. A changed label appears on the next build.
- For large conditional views, tuples support 1…12 children; use `each` for repeated controls. `Option<LargeView>` still reserves inline space. For mutually exclusive panels, implement `View<Msg>` on a small enum holding references. In `fn mount(self, tree: &mut Tree<Msg>)`, match the variant and call only the selected view's `.mount(tree)`. Preallocating `Surface` doesn't reduce the size of a temporary tuple.

## Coordinates and input ownership

- `surface.ui.buttons` contains physical hit rectangles. `surface.tree.nodes` uses logical coordinates: physical point = `surface.origin + surface.zoom × logical`. Layout shrinks the whole view to fit; width/height are minima, not scrolling. Page long lists and use stable IDs across pages and reorderings.
- `canvas(key)` with `paint_with` receives a logical rectangle and a `Scaled` painter. Draw custom diagrams there without applying scale twice. For a sampled image use a [GPU pass](hud.md). `Editor` uses UTF-8 byte offsets; the bitmap `Hud` only displays ASCII.
- Feed [Actions](input.md) every window event. Preserve ordered `UiInput.transitions` or single-tap edge positions. While `surface.ui.capture` is set, a slider owns the drag even outside its track. Test panel background bounds too: `hover` tracks controls, not every painted pixel. An open dialog restricts kit focus, not unrelated host shortcuts.
- `update` returns at most one event. For a focused editor apply every incoming key in order, including repeats, as in `examples/studio.rs`. Don't overwrite several inserts/deletions with one pending command, send a handled key twice, or replay pointer edges per key. On focus loss cancel capture and release [camera grab](desktop.md).

## Check interaction without a window

After `build`, `surface.control(id)` finds an enabled, non-dialog node. Send physical pointer edges using the **actual** hit rectangle. This fragment returns errors to a host using `Result<(), Box<dyn std::error::Error>>`.

```rust
let mut surface = Surface::with_capacity(16, 4, 128);
let editor = Editor::default();
surface.build([0., 0., 640., 360.], panel("Object", &editor));
let (_, [x, y, w, h]) = surface.ui.buttons.iter().copied()
    .find(|(id, _)| *id == Msg::Apply).ok_or("Apply not mounted")?;
let event = surface.update(vela::ui::UiInput {
    pointer: Some([x + w * 0.5, y + h * 0.5]),
    pressed: true, released: true, ..Default::default()
});
assert!(matches!(event, Some(Event::Click(Msg::Apply))));
```

Also check release outside, cancellation, Tab and accept, Escape in a dialog, `Insert("ab") → Backspace → Insert("c")` → `ac`, and model changes after reduction. Build populated panels at compact and normal sizes. A [capture](capture.md) with default input verifies paint, not interaction. Sources: `crates/vela-ui/src/kit/{layout,interaction}.rs`, `tests/cpu/gameplay.rs`.
