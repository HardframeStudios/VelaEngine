# UI, layout & input

`ui-charts` ⇒ `ui-kit` ⇒ `ui`. Retain model + `Surface::<Msg>::with_capacity(nodes, controls, label_bytes)` (count root). Rebuild view each frame; apply ≤1 event per `show`.

```rust
use vela::ui::{Painter, Rect, UiInput, kit::*};
#[derive(Clone, Copy, PartialEq, Eq)]
enum Msg { Mute, Gain }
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

- `hud.begin` → `frame` with `[x,y,w,h]` px + `actions.ui_input(click,previous,next,accept)` → `hud.draw` → `actions.end_frame()`. Custom canvas → `build` → `update` → `paint_with`.
- `row((heading("Mix"), spacer(), muted.then(|| caption("Off"))))` · `column(each(items.iter().map(|i| button(&i.name, Msg::Open(i.id)))))` → add `Open` variant; unique stable IDs ≠ list positions. `.grow(1.)` fills; `.padding(16.)` inset; width/height = minima.
- `field(&editor,"Name",Msg::Name)` + `Input { ui, command }` → `Event::Edit(_,cmd)` → `editor.apply(cmd)`; preserve repeats. `s.palette = Palette::DAY` or `NIGHT`; `.accent([43,221,174,255])` linear RGBA. `bars`/`waveform`/`sparkline` ∈ [0,1].
