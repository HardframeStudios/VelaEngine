---
name: vela-ui
description: Build or edit Vela HUDs, menus, forms, and dashboards with declarative Rust components. Use for layout, styling, and input handling.
---

# Build a Vela UI

Run `cargo run --release --example studio`. The default features include DevTools, input, and charts.

**State in, events out.** Write a function that returns `impl View<Msg>`. Keep the model and `Surface` across frames. Rebuild the view each frame, then apply the returned event.

```rust
use vela::ui::{Painter, Rect, UiInput, kit::*};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Msg { Mute, Gain }

#[derive(Default)]
struct Mixer {
    screen: Surface<Msg>,
    muted: bool,
    gain: f32,
}

fn mixer(muted: bool, gain: f32) -> impl View<Msg> {
    card((
        heading("Audio"),
        switch("Mute", muted, Msg::Mute),
        slider(gain, Msg::Gain).disabled(muted),
    )).gap(12.)
}

impl Mixer {
    fn frame(&mut self, hud: &mut impl Painter, bounds: Rect, input: UiInput<'_>) {
        let view = mixer(self.muted, self.gain);
        match self.screen.show(hud, bounds, input, view) {
            Some(Event::Click(Msg::Mute)) => self.muted = !self.muted,
            Some(Event::Change(Msg::Gain, value)) => self.gain = value,
            _ => {}
        }
    }
}
```

Create `Mixer::default()` once. Call `frame` between `hud.begin` and `hud.draw`, passing `[x, y, width, height]` in pixels and `actions.ui_input(click, previous, next, accept)` with your bound actions.

## Common patterns

- **Layout:** `row((heading("Audio"), spacer(), badge("LIVE")))`. Use `column` to stack, `.grow(1.)` to fill space, and `.padding(16.)` for insets. Width and height are minimums.
- **Conditional children:** `muted.then(|| caption("Muted"))`.
- **Lists:** `column(each(items.iter().map(|item| button(&item.name, Msg::Open(item.id)))))`. Give every control a unique, stable message. Never key reorderable items by position.
- **Text input:** `field(&editor, "Name", Msg::Name)`. Pass `Input { ui, command }` to `show`; forward `Event::Edit(_, cmd)` to `editor.apply(cmd)`.
- **Style:** set `screen.palette = Palette::DAY` or `Palette::NIGHT`. Override a subtree with `.accent([43, 221, 174, 255])` (linear RGBA).
- **Charts:** pass samples in `0.0..=1.0` to `bars`, `waveform`, or `sparkline`.

[Component catalog](../../crates/vela-ui/src/kit/mod.rs) · [Studio views](../../examples/studio/view.rs) · [Input and rendering](../../examples/studio.rs)
