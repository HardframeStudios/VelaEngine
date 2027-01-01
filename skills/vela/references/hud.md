# HUD: Bitmap Text, Alignment, DPI & Registered Images

Features: `hud` (in `default` and `devtools`), `hud-images` (opt-in), `ui` (`vela::hud_kit`), `software`+`hud`+`ui` (`vela::hud::software::SoftwareHud`).

`hud` draws rectangles and 8×8 bitmap glyphs with no layout engine. `vela::hud_kit` (`ui`) provides `anchor`, `bounds`, `chip`, `meter`, `segments`, `bars`, `brackets`, and `ticks` on base `ui` elements (not `ui::kit::View`).
Retain `vela::hud::Hud::with_depth_format(&device, format, None)` for a color-only final pass (`Hud::new` also builds a depth-tested pipeline). Call `hud.pipelines()` (after registering HUD images) for browser pre-compilation.

```rust
// Physical target extent after resize; begin clears previous glyphs.
hud.begin(width, height);
let scale = (height as f32 / 900.).round().max(1.);
let margin = 12. * scale;
let title = "FRAME TIME";
let advance = title.chars().count() as f32 * 8. * scale;
let right = (width as f32 - margin - advance).round();
hud.rect([right - 4., margin - 4., advance + 8., 8. * scale + 8.], [0, 0, 0, 190]);
hud.text([right, margin], scale, [255, 255, 255, 255], title);
// After post, inside a color-only pass on the same target (LoadOp::Load + StoreOp::Store):
hud.draw_without_depth(&device, &queue, &mut pass);
```

- **Coordinates & metrics:** top-left physical pixels, `+Y` down; `scale` is pixels per font texel. Center a line via `((width as f32 - advance) * 0.5).round()`. Count **chars**, not UTF-8 bytes; unsupported chars draw `?`. Newline resets X and advances `11 * scale`; `N >= 1` lines span `(8 + 11 * (N - 1)) * scale`.
- **Scale policy:** use either window scale factor for logical DPI or `s = min(W/1600, H/900)` with centered offsets for a virtual canvas; apply the inverse to cursor coords and round scale/positions for crisp pixels. RGBA bytes are normalized linear values.
- **Pass matching:** `draw` uses the configured depth format; `draw_without_depth` uses none. Draw after post (drawing before post blurs text and skews exposure); `hud.render_overlay(&mut encoder, &device, &queue, target)` opens the color-only `Load`+`Store` pass in one call.
- **MFD layout & `DockPointer` (`vela::hud_kit`):** `MfdLayout::for_viewport(w, h)` / `for_height(h)` compute integer HiDPI metrics (`k`, `px`, `margin`, `pad`, `gap`). `DockPointer { cursor, down, pressed, released, rect }` provides `hits(point) -> bool`, `reset()`, and `take_input() -> UiInput<'_>` (consumes edges).
- **HUD telemetry helpers (`vela::hud_kit::chrome`):** `chrome::line(caption, reading, scale, color) -> [Element<'_, M>; 2]` builds a two-column UI element pair; `chrome::{fmt_upper, fmt_count, fmt_millis}` format telemetry into a reusable `&mut String` without allocating (pair with `hud_kit::spark` + `FrameTimes`).
- **Scissor clipping (`hud`):** `hud.set_clip(Some([x, y, w, h]))` / `set_clip(None)` clamps physical scissor rects to `viewport` (skipping empty clips).
- **Registered textures (`hud-images`):** `hud.register_texture(&device, &view, sampler) -> u32` (takes `Option<&w::Sampler>`, returns **`u32::MAX`** on failure), `hud.update_texture(&device, id, &view, sampler) -> bool`, `hud.unregister_texture(id)`, `hud.image(rect, id, [u0, v0, du, dv], tint)`.
  With `hud-images`+`ui`, `register_ui_texture` returns `vela::ui::TextureId` (used by `Painter::image` / `kit::image`).
- **Software HUD (`software`+`hud`+`ui`):** `vela::hud::software::SoftwareHud<'a, const WIDTH: usize>(&mut rows)` draws into packed `0x00RRGGBB` `u32` rows and ignores `Painter::set_clip`; call `hud.clipped()` for scissor-capable `ClippedSoftwareHud`.
