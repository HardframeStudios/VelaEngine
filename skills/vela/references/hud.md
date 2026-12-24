# HUD: bitmap text, alignment and DPI

`vela::hud_kit` (`ui`) provides `anchor`, `bounds`, `chip`, `meter`, `segments`, `bars` and drawing helpers such as `brackets` and `ticks`. Its `Element` helpers use the borrowed [base UI](ui.md), not `ui::kit::View`. For the final `Load` pass see [overlay & capture](capture.md).

`hud` (included by `devtools`) draws rectangles and 8×8 bitmap glyphs, no layout engine. For buttons, focus, messages and charts use [UI](ui.md). For a photo or textured overlay use a separate fullscreen [shader pass](shaders.md) with alpha blending, after post and before the HUD. Retain `vela::hud::Hud::with_depth_format(&device, format, None)` for a color-only final pass. `Hud::new` also prepares a pipeline using Vela's default depth format.

```rust
// Physical target extent, after resize; begin clears previous glyphs.
hud.begin(width, height);
let scale = (height as f32 / 900.).round().max(1.);
let margin = 12. * scale;
let title = "FRAME TIME";
let advance = title.chars().count() as f32 * 8. * scale;
let right = (width as f32 - margin - advance).round();
hud.rect([right - 4., margin - 4., advance + 8., 8. * scale + 8.], [0, 0, 0, 190]);
hud.text([right, margin], scale, [255, 255, 255, 255], title);
// After post, inside a color-only pass on the same target, Load + Store:
hud.draw_without_depth(&device, &queue, &mut pass);
```

- Top-left physical pixels, +Y down. `scale` is pixels per font texel. For centered text use `((width as f32 - advance) * 0.5).round()`. Center each line separately. Spaces advance; unsupported characters draw `?`. Count **chars**, not UTF-8 bytes. Newline returns to origin X and advances `11 * scale`. A block of N ≥ 1 lines spans `(8 + 11*(N-1)) * scale`. Fit, wrap or shorten long labels before drawing.
- Pick one scale policy: use the window scale factor for logical DPI, **or** `s = min(W/1600, H/900)` with centered offsets for a virtual canvas. Apply the same transform to rectangles and text, inverse to cursor coordinates. Round glyph scale/positions for crisp pixels. RGBA bytes are normalized linear values; use alpha for transparency.
- Match **pass** format and depth, not scene format: `draw` for the configured depth mode, `draw_without_depth` for no depth. Wrong load op erases the picture; drawing before [post](post.md) blurs text and affects metering. For `LightingPipeline` use the overlay hook in [render](render.md). Check both screenshot and window paths include the overlay.
- Live stats: retain `vela::diagnostics::FrameTimes::<120>::default()`, `record(wall_dt)` once per frame, display `summary().fps`, `mean_ms` and `p95_ms`. Reuse a `String` with `clear()` and `write!` rather than allocating each frame. Module: `vela::hud`.
- **One-line overlay pass:** `hud.render_overlay(&mut encoder, &device, &queue, target)` opens the `LoadOp::Load` + `StoreOp::Store` color-only pass and draws without depth.
- **MFD layout & zero-alloc formatters (`vela::hud_kit`):** `MfdLayout::for_viewport(w, h)` / `for_height(h)` provide HiDPI integer scale (`k`, `px`, `margin`, `pad`, `gap`); `DockPointer` manages hover/press/hit-testing; `chrome::{line, fmt_upper, fmt_count, fmt_millis}` format telemetry rows directly into reusable `String` slots with zero per-frame allocations.
- **Scissor clipping (`hud`):** `hud.set_clip(Some([x, y, w, h]))` / `set_clip(None)` clamps physical scissor rectangles safely to `viewport` (skipping empty clips) and coalesces contiguous glyph/panel runs — unclipped frames stay on the single-draw fast path with zero overhead.
- **Registered HUD textures (`hud-images`, opt-in):** avoid readback or per-item pipelines for cached material swatches/atlases via `let id = hud.register_texture(&device, &view, sampler)` (or `register_ui_texture` → `vela::ui::TextureId`), `hud.update_texture(...)`, `hud.unregister_texture(id)`, and `hud.image(rect, id, [u0, v0, du, dv], tint)` (also implements `Painter::image` for `kit::image` inside `scroll_y` / `table`).
- **Software HUD (`software`+`hud`+`ui`):** `SoftwareHud(&mut rows)` uses a bit-exact NEON/SSE2 alpha-blend kernel; call `hud.clipped()` for scissor-capable `ClippedSoftwareHud`.
