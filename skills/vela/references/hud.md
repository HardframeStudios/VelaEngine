# HUD: Bitmap Text, Alignment, DPI & Registered Images

Features: `hud` (included in `devtools`), `hud-images` (opt-in, OFF in `default`), `ui` (`vela::hud_kit`), `software`+`hud`+`ui` (`vela::hud::software::SoftwareHud`).

`hud` draws rectangles and 8×8 bitmap glyphs with no layout engine. `vela::hud_kit` (`ui`) provides `anchor`, `bounds`, `chip`, `meter`, `segments`, `bars`, `brackets`, and `ticks` using base `ui` elements (not `ui::kit::View`). For a full photo/textured overlay use a separate fullscreen shader pass with alpha blending after post and before the HUD. Retain `vela::hud::Hud::with_depth_format(&device, format, None)` for a color-only final pass (`Hud::new` also prepares a pipeline for Vela's default depth format).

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

- **Coordinates & metrics:** top-left physical pixels, `+Y` down; `scale` is pixels per font texel. Center each line via `((width as f32 - advance) * 0.5).round()`. Count **chars**, not UTF-8 bytes; unsupported chars draw `?`. Newline returns to origin X and advances `11 * scale`; `N >= 1` lines span `(8 + 11 * (N - 1)) * scale`.
- **Scale policy:** pick either window scale factor for logical DPI **or** `s = min(W/1600, H/900)` with centered offsets for a virtual canvas; apply the same transform to rects and text, inverse to cursor coords, rounding scale/positions for crisp pixels. RGBA bytes are normalized linear values.
- **Pass matching:** `draw` uses the configured depth format; `draw_without_depth` uses none. Drawing before post blurs text and skews exposure metering; `hud.render_overlay(&mut encoder, &device, &queue, target)` opens the color-only `Load`+`Store` pass in one call (use `LightingPipeline::render_with` overlay hook).
- **Live stats:** retain `vela::diagnostics::FrameTimes::<120>::default()`, call `record(wall_dt)` once per frame, display `summary().{fps, mean_ms, p95_ms}`, and reuse a `String` via `clear()` + `write!`.
- **MFD layout & `DockPointer` (`vela::hud_kit`):** `MfdLayout::for_viewport(w, h)` / `for_height(h)` give integer HiDPI metrics (`k`, `px`, `margin`, `pad`, `gap`). `DockPointer { cursor, down, pressed, released, rect }` exposes `hits(point) -> bool`, `reset()`, and `take_input() -> UiInput<'_>` (consumes edge flags). `chrome::{line, fmt_upper, fmt_count, fmt_millis}` format telemetry into reusable `String`s without allocating.
- **Scissor clipping (`hud`):** `hud.set_clip(Some([x, y, w, h]))` / `set_clip(None)` clamps physical scissor rects to `viewport` (skipping empty clips).
- **Registered HUD textures (`hud-images`, opt-in):** `let id: u32 = hud.register_texture(&device, &view, sampler: Option<&w::Sampler>)` (returns sentinel **`u32::MAX`** on failure; or `register_ui_texture` → `vela::ui::TextureId`), `hud.update_texture(&device, id, &view, Option<&w::Sampler>) -> bool`, `hud.unregister_texture(id)`, and `hud.image(rect, id /* u32 */, [u0, v0, du, dv], tint)` (also implements `Painter::image` for `kit::image`).
- **Software HUD (`software`+`hud`+`ui`):** `vela::hud::software::SoftwareHud<'a, const WIDTH: usize>(&mut rows)` draws into packed **`0x00RRGGBB` `u32`** rows; call `hud.clipped()` for scissor-capable `ClippedSoftwareHud`.

## Batched Polylines (`hud`)

- `hud.polyline(points: &[[f32; 2]], thickness: f32, color: [u8; 4])` encodes anti-aliased round-capped segments directly into the unified 28-byte glyph stream (respects `hud.set_clip`, zero extra pipelines or draw-call splits).
