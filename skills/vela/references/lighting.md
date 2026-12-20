# Light a Scene: sun, fill, point and spot

**What makes a pixel bright?** In `LightingPipeline`, linear material factors and maps feed three contributions: direct (sun + lamps), indirect (hemispheres **or** probe) and emissive (self-light, not a lamp). Fog changes the view along the ray. Resolve HDR once, then draw HUD. A brighter background doesn't illuminate a room. For lux/lumens, EV100, indoor/outdoor transitions or a generated sky, use [lighting profiles & IBL](environment.md).

**Sun works but lamps don't?** `Canvas::render` and `gpu::Renderer` use the first visible `DirectionalLight` and sum visible `HemisphereLight`s. For point/spot lights use `vela::lighting::LightingPipeline` with clustered lights. A custom shader gets only the lights you pass to it.

Use defaults or dependency features `devtools,lighting,taa`. `lighting` compiles CSM, shadow cache, HDR, GTAO, contact shadows, clustered lights and fog; it does **not** pull in `gpu` (`devtools` does). Compiled stages are capabilities. `LightingSettings::default()` selects `compiled_stage_mask() & STAGE_ALL`: **fog and SSR start off**. `set_stage(bit, true)` can't enable an uncompiled bit. Don't replace the mask with `STAGE_HDR` to turn on HDR: that also removes the lights and shadows.

## Make a reference scene

With `device`, `queue`, `format`, physical `width`, `height` and output view `target` from [render](render.md), inside a fallible host. Use the output **view** format, preferably sRGB for display. Create once, not on every draw.

```rust
use vela::{lighting::LightingPipeline, prelude::*};
let mut scene = Scene::new();
scene.background = Vec3::new(0.10, 0.14, 0.20);
let camera = scene.add("eye").at(0., 2.6, 7.).look_at(Vec3::new(0., 0.8, 0.))
    .with(Camera::perspective(50., 0.1, 100.)).id();
scene.add("ground").at(0., -0.1, 0.).with(Mesh::new(
    Geometry::box_geometry(20., 0.2, 20.)?, Material::default()));
let cube = scene.add("box").at(0., 0.7, 0.).with(Mesh::new(
    Geometry::box_geometry(1.4, 1.4, 1.4)?, 0xb0b0b0)).id();
scene.add("key").at(4., 7., 3.).with(
    DirectionalLight::new(Vec3::new(1., 0.94, 0.84), 3.2)
        .with_target(Vec3::ZERO).with_shadows(true));
scene.add("fill").with(HemisphereLight::new(
    Vec3::new(0.32, 0.46, 0.72), Vec3::new(0.12, 0.10, 0.08), 1.));
let lamp = scene.add("lamp").at(2.2, 1.2, 1.8)
    .with(PointLight::new(Vec3::new(1., 0.55, 0.25), 16., 8.)).id();
scene.add("spot").at(-3., 4., 2.)
    .with(SpotLight::new(Vec3::new(0.4, 0.7, 1.), 30., 12., 0.5, 0.3)
        .with_target(Vec3::ZERO));
let mut pipe = LightingPipeline::new(&device, &queue, format, width, height, 1024);
pipe.settings.csm.shadow_size = 1024; // actual side; the constructor sets initial allocation

// Each frame, after animation:
pipe.render(&queue, &mut scene, camera, &target)?;
let t = &pipe.extractor.telemetry; // inspect visible_local_lights, active_cascades
```

## Change a live scene

Keep `Object` IDs, the pipeline and device. Before the next `render` or `capture_view`:

```rust
scene.transform_mut(lamp)?.position = Vec3::new(1.4, 1.7, 2.); // parent-local
if let Some(light) = scene.get_mut::<PointLight>(lamp) {
    light.intensity = 5.;
}
pipe.settings.set_stage(vela::lighting::STAGE_CLUSTERED_LIGHTS, true);
pipe.settings.light_grid.enabled = true;
```

- `scene.set_visible(lamp, false)?` hides that node and descendants. A missing component after regeneration? Refresh the ID, not just the cached value. For a switch with a glowing bulb, change both lamp intensity and `scene.get_mut::<Mesh>(cube)`'s `material.emissive`.
- Pipeline settings are read each draw. A stage bit controls a **pass**, not an individual light. Compiling the feature, enabling the stage and enabling its detailed settings are distinct. IBL is persistent renderer state, not a stage or node.
- To diagnose, disable all but one source. Check the illuminated side, a shadow edge and an occluded surface. `DirectOnly` and `IndirectOnly` isolate terms; they're not final exposure references. Return to `DebugView::Lit` before comparing captures.

## Tune one contribution at a time

1. **Key.** Use a neutral matte surface. Colors above are linear; sun radiance = color × intensity. Rays travel from world position to a **world point**, not along node rotation. The shading vector points toward the sun: `normalize(position - target)` (coincident → +Y). Moving farther along the same ray does not dim it. Additional suns don't sum. `Light::from_scene(&scene)` needs current world transforms; without lights it's black. Background color isn't a fill light.
2. **Fill.** Sum visible hemispheres' `sky_color × intensity` and `ground_color × intensity`. Diffuse blends ground → sky by `(1 + normal.y)/2` (optionally a GTAO bent normal); specular uses reflection direction and roughness. Raise ground fill for dark undersides; reduce it for washed-out shadows. An [installed probe](environment.md) replaces both surface terms.
3. **Lamp.** `PointLight::new(color, intensity, distance)` has inverse-square decay by default. At twice the distance expect roughly ¼ illumination before cutoff. Set a finite distance in world units to bound work; `0` derives a radius from peak energy (`sqrt(100 * energy)` clamped to 1…500 for decay 2; see `effective_radius()` in `src/lights.rs`). `lighting::LocalLight::point` instead takes pre-scaled color and radius.
4. **Spot.** Last two parameters are outer **half-angle in radians** and penumbra 0…1. Inner angle ≈ outer × (1 − penumbra); attenuation squares a clamped cosine ramp. Aim local −Z via node `look_at`, or use `with_target(world_point)` to override.
5. **Rect area (`area-lights`).** `RectAreaLight::new(color, flux, width, height)` emits one-sided from local `−Z` across `±width/2` (local `X`) and `±height/2` (local `Y`), with surface radiance `L_e = flux / (π · width · height)`. With `area-lights` compiled, evaluates pure-ALU horizon-clipped Stokes diffuse and dominant-frame GGX LTC specular (elongated reflections on linear strips, zero LUT textures); without `area-lights`, falls back to a wide Lambertian spot. Blender `AREA` components instantiate `RectAreaLight` directly.
6. **If lamps vanish**, check `STAGE_CLUSTERED_LIGHTS`, `settings.light_grid.enabled`, node/ancestor visibility and frustum intersection of the influence sphere. Zero `visible_local_lights` means inspect extraction before shading. Otherwise try `pipe.settings.debug_view = vela::lighting::DebugView::LightClusters;` then check radius, cone, grid `max_distance`, per-cell light limit and normals. Return to `Lit` before judging [post](post.md).

### Predict a local light before tuning it

For default decay, let `d` be distance to a receiver, `R` the effective radius. Multiply linear `color × max(intensity, 0)` by `(1 − (d/R)^4)^2 / max(d², 0.01)` **inside** the sphere. Outside it, at a coincident point, or below the shader's attenuation threshold, contribution is zero. This is incident light, before the cosine and diffuse/specular response. Don't treat range as a hard crop with constant brightness inside.

A spot additionally multiplies by `clamp((cosθ − cosOuter) / max(cosInner − cosOuter, 0.0001), 0, 1)²`, θ measured from the emitting axis. For a source with explicit half-angles, start with `penumbra = 1 − inner/outer` for `0 < outer < π/2`. The extractor clamps outer to `[0.02, π/2 − 0.01]` and keeps at least 0.005 radians between cones. Light leaking through a wall? A cluster limits **which** lights are evaluated, not line of sight. Bound range, aim cones, or enable `local-shadows` with `.with_shadows(true)` on lights and `settings.local_shadows.budget > 0`; raising CSM resolution won't fix lamps.

See `src/lights.rs`, `src/lighting_extract.rs` and `crates/vela-lighting/src/shaders/{common,forward_lit}.glsl`. For a capped app-side pool, log selected IDs before checking the GPU grid; moving the camera must refresh a proximity-based selection.

## Shadows

- Simple forward: enable `DirectionalLight::with_shadows(true)` and allocate `shadow_size > 1`. `shadow_extent` is half-width (0 auto). Full pipeline: **`STAGE_CSM` controls cascaded shadow maps**, not the sun's `cast_shadow`. A visible sun must illuminate the receiver for a visible shadow. `Mesh::with_shadows(false)` excludes a caster; it doesn't turn off receiving.
- Start with `DebugView::Cascades`. Fit `settings.csm.max_distance` to the playable area, then choose `cascade_count` (up to 4) and `shadow_size`. Increase `caster_back_distance` for tall off-slice casters. For acne, increase `receiver_depth_bias` or `texel_normal_bias` slightly; detached shadows suggest excessive bias. `pcf_radius_texels = 0.` for hard edges. `DirectionalLight::source_radius` (default 0.00465 rad) controls softness unless a positive fog sun radius overrides it.
- Use `.as_static()` for fixed meshes. `STAGE_SHADOW_CACHE` + `settings.cache.enabled` reuse pages; even stationary movable casters can settle into pages. Compare `DebugView::CacheStatus` and `t.cache_hits_frame`/`cache_misses_frame` after warmup. `pipe.extractor.invalidate_static_shadows()` forces refresh after external static changes.
- **Local shadows (`local-shadows`):** opt-in `Depth32Float` 2D array + UBO budget (`LocalShadowConfig`: `budget` default `0` = zero allocation/passes, max `16`; `resolution` default `512`; `depth_bias` `0.0005`; `normal_bias` `1.5`; `retention_hysteresis` `1.15`; `rect_fov_degrees` `130.0`; `near_fraction` `0.005`; `min_near` `0.05`; `max_near` `0.25`). Set `.with_shadows(true)` on `SpotLight` (1 slot), `RectAreaLight` (1 slot, wide back-offset frustum), `PointLight` (6 contiguous cube slots), or `LocalLight`. Slots are ranked deterministically by `flux / dist²` with configurable retention hysteresis; stationary slots reuse cached depth maps across camera motion and invalidate automatically when static casters change or intersecting movable casters move (`telemetry.local_shadow_slots`, `local_shadow_renders`, `local_shadow_cache_hits`).
- Fine detail near the feet → [contact shadows, AO, shafts & fog](atmosphere.md). Then add [TAA and exposure](post.md). Debug views bypass post.

## Offscreen HDR cameras

For secondary cameras or optics that consume scene-linear `Rgba16Float` directly without a display target:

```rust
let mut optic = LightingPipeline::hdr_with_gpu_scene(&device, &queue, 640, 640, 0, shared);
let hdr = optic.hdr_target(); // already 640x640 (never 1x1); cache bind groups by hdr.generation
let hdr = optic.render_hdr(&queue, &mut scene, optic_cam, [640, 640])?;
// Or split capture/submit: optic.capture_extent(&mut scene, optic_cam, [640, 640])?;
// let hdr = optic.render_captured_hdr_with_effects(&queue, &mut scene, optic_cam, [640, 640], (compute, effects), overlay)?;
```

`HdrTarget { view, depth, extent, generation }` bumps `generation` (`ScreenTargets::hdr_generation`) whenever the HDR texture is recreated or resized, so downstream bind groups can rebind safely without allocating a throwaway display attachment.
