# Corridor 42 — Vela 0.1.8 rendering hooks, build-time GLSL, audio exports & skill drift

## Rendering & DevTools ergonomics

1. **`hdr_blur_mips` executes before `effects` (`src/lighting_hdr.rs:296-305`):**
   - Repro: enable `pipe.settings.hdr.hdr_blur_mips = true` and render linear-HDR passes inside `render_captured_with_effects` (4K POM finish, flashlight beam, muzzle flash, basement water). Sample `ScreenViews::hdr_pyramid_view` in a later pass (e.g. 1P86 peripheral blur).
   - Observed: custom `effects` passes are missing from `hdr_pyramid_view`, forcing apps to keep a duplicate compute blur pyramid (`src/scope/blur.rs`).
   - Suggestion: expose an optional post-effects mip-blur trigger or public `MipPass::encode(&mut encoder, hdr_view)` helper.
2. **Frustum-plane extraction helper (`vela::view`):**
   - `view::in_frustum(bounds, &planes)` is public, but extracting the 6 reverse-Z planes from `list.clip` (`[w+x, w-x, w+y, w-y, z, w-z]`) has to be duplicated in every custom `effects` pass (`projector.rs`, `water/render.rs`). Suggest adding `pub fn frustum_planes(clip: Mat4) -> [Vec4; 6]`.
3. **Build-time GLSL (`vela-shader 0.1.2`):**
   - Moving all 6 GLSL shaders to `build.rs` with `[build-dependencies] vela-shader` (`features = ["glsl"]`) cleanly eliminated runtime GLSL compilation and kept the runtime binary small. Documenting the shared `#[path = "src/shader_contracts.rs"]` pattern in `references/shaders.md` (with `use vela_shader as shader` in `build.rs` vs `use vela::shader` at runtime) would help downstream games adopt build-time compilation without adding a direct runtime `vela-shader` dependency.
4. **DevTools `occluded_target` & standalone readback:**
   - `Inspector::occluded_target` only activates while `hub.media.active` is true, leaving live MCP `watch` sessions to allocate their own offscreen target when minimized/occluded (`src/recorder.rs`).
   - `Inspector::readback` requires constructing an `Inspector` instance even for single offline screenshot captures; a lightweight standalone readback helper in `vela::devtools::readback` would simplify capture harnesses.
5. **Audio 0.1.8 type re-exports:**
   - `OcclusionCacheConfig` (`vela::audio_scene::OcclusionCacheConfig`) and `TieBreaker` (`vela::audio::voices::TieBreaker`) work great (and verified cache hits in `src/sound/tests.rs`), but neither is re-exported in `vela::prelude` or `vela::audio` root. Re-exporting them (or documenting exact paths in `references/audio.md`) avoids hunting module trees.

## Skill reference drift verified against Vela 0.1.8 source

- `skills/vela/references/physics.md:84`: documents nonexistent `Dynamics::step_with_config(&space, gravity, dt, iterations, DynamicsConfig { ... })`. Actual API (`crates/vela-physics/src/dynamics.rs:133-138`): set public field `sim.config = DynamicsConfig { ... }` and call `sim.step(&space, gravity, dt, iterations)`.
- `skills/vela/references/physics.md:85`: documents nonexistent `SpatialHash3D::rebuild` and `for_each_pair_within`. Actual methods (`crates/vela-physics/src/spatial_hash.rs:175,223,272,288`): `build`/`build_a`, `for_each_pair`/`for_each_pair_a`, and `visit_built_pairs` (callback receives 4 args `(i, j, delta, dist_sq)`).
- `skills/vela/references/physics.md:81`: documents `ClimbOutcome::{None, Climbed { rise, landed_on }, Rejected(...)}`. Actual type (`crates/vela-physics/src/character.rs:17-24`): `Option<ClimbOutcome>` with `Climbed { rise, normal, collider_id }` and `Rejected(ClimbRejection)` (no `None` variant).
- `skills/vela/references/post.md:9`: states `PostSettings::bodycam()` sets `lift = (0.002, 0.004, 0.008)` whereas `crates/vela-post/src/lib.rs:349` sets `lift = Vec3::new(0.012, 0.014, 0.018)`.
- `skills/vela/references/fluids-water.md:49`: omits `WaterPatch`'s hardcoded outdoor sky/sun/opaque behavior and `Ripples` details (`new`, `splash`, `step`, `rows`, `max_elevation`, 1-cell halo, 256-substep cap).
