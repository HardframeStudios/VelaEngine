# Corridor 42 — Vela 0.1.8 indoor water, `Ripples`, `STAGE_SSR` & `vela-post`

## Indoor/dark-scene water rendering (`gpu-water` / `gpu-liquid`)

Repro: enable `gpu-water` (`WaterPatch` / `src/shaders/water.glsl`) or `gpu-liquid` (`LiquidPass` / `src/shaders/liquid.glsl`) inside a dark concrete basement lit only by local point lights and a player flashlight.

Observed limitations:
- `src/shaders/water.glsl:88-111` hardcodes an outdoor blue/orange sky gradient, directional sun specular, a secondary cyan rim light, a teal sand bed with synthetic caustics, and writes opaque `alpha = 1.0` (`blend: None`, `write_depth: true`). Even with `WaterPatch::sun = Vec3::ZERO`, the sky gradient and cyan rim stay bright indoors, and submerged geometry (stairs, pipes, debris) is occluded instead of refracted/absorbed.
- `src/shaders/liquid.glsl:105-110` similarly hardcodes an outdoor blue sky band and sun specular without sampling `LightingPipeline`'s clustered lights, `RectAreaLight`s, or local shadows.

Suggestion: provide an optional `LightingPipeline`-integrated indoor/HDR water pass (or custom material/effects contract) that reads `ScreenViews::{depth_view, hdr_view}` (via HDR copy), evaluates configurable Beer-Lambert absorption/scatter and screen-space reflections, and receives clustered lights / local shadows.

## `Ripples` (`vela-water 0.1.1`) ergonomics

- The zero-alloc NEON/SSE2/AVX2 shallow-water stencil works very well for interactive sliding patches (`96×96` around the player in Corridor 42).
- Gaps noticed while integrating:
  1. Only reflects at the outer rectangular Neumann halo; interior columns/walls cannot be masked without caller post-clamping. An optional `u8` cell mask would let indoor rooms with pillars reflect ripples accurately.
  2. No helper to pack/copy the interior cells (stripping the 1-cell halo) into a flat `&mut [f32]` for `R32Float` GPU upload or `WaterPatch::cells`.
  3. `Ripples::step(dt)` silently returns `0` when substeps exceed `256`, and `splash` silently returns `false` on out-of-bounds/small inputs; documenting these bounds in `references/fluids-water.md` avoids surprise no-ops.

## `STAGE_SSR` & `PostSettings::{underwater, glass}` indoors

- `STAGE_SSR` (`vela-lighting 0.1.4`) works cleanly inside `vis_resolve_fs` for damp concrete floors (with `max_roughness` skipping dry walls). However, `hdr-transparency` (`AlphaMode::Blend`) surfaces cannot receive SSR (`forward_lit.glsl:889` passes `vec4(0.0)`), and `reflections.glsl:10` clamps roughness to `>= 0.08`.
- `crates/vela-post/src/shaders/composite.glsl:170` hardcodes clear ocean extinction `vec3(0.083, 0.032, 0.019)` in `underwater()`; exposing a configurable `absorption: Vec3` would support murky/rusty indoor water.
- `crates/vela-post/src/shaders/composite.glsl:224,229` hardcodes fog-film tint `vec3(0.41, 0.49, 0.57)` and an unconditional `+ 0.27 * pow(glint, 4.0)` ambient glint on `wet_glass()`, which stays visible even in pitch-black rooms with zero lights.
