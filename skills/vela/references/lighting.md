# Light a Scene: sun, fill, point and spot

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
scene.add("box").at(0., 0.7, 0.).with(Mesh::new(
    Geometry::box_geometry(1.4, 1.4, 1.4)?, 0xb0b0b0));
scene.add("key").at(4., 7., 3.).with(
    DirectionalLight::new(Vec3::new(1., 0.94, 0.84), 3.2)
        .with_target(Vec3::ZERO).with_shadows(true));
scene.add("fill").with(HemisphereLight::new(
    Vec3::new(0.32, 0.46, 0.72), Vec3::new(0.12, 0.10, 0.08), 1.));
scene.add("lamp").at(2.2, 1.2, 1.8)
    .with(PointLight::new(Vec3::new(1., 0.55, 0.25), 16., 8.));
scene.add("spot").at(-3., 4., 2.)
    .with(SpotLight::new(Vec3::new(0.4, 0.7, 1.), 30., 12., 0.5, 0.3)
        .with_target(Vec3::ZERO));
let mut pipe = LightingPipeline::new(&device, &queue, format, width, height, 1024);
pipe.settings.csm.shadow_size = 1024; // actual side; the constructor sets initial allocation

// Each frame, after animation:
pipe.render(&queue, &mut scene, camera, &target)?;
let t = &pipe.extractor.telemetry; // inspect visible_local_lights, active_cascades
```

## Tune one contribution at a time

1. **Key.** Use a neutral matte surface. Colors above are linear; sun radiance = color × intensity. Rays travel from world position to a **world point**, not along node rotation. The shading vector points toward the sun: `normalize(position - target)` (coincident → +Y). Moving farther along the same ray does not dim it. Additional suns don't sum. `Light::from_scene(&scene)` needs current world transforms; without lights it's black. Background color isn't a fill light.
2. **Fill.** A hemisphere blends sky and ground colors by normal; multiple hemispheres add. Raise ground fill if undersides vanish, reduce fill if shadows wash out. `DebugView::DirectOnly` vs `IndirectOnly` isolates contributions. For environment lighting see [IBL](materials.md).
3. **Lamp.** `PointLight::new(color, intensity, distance)` has inverse-square decay by default. At twice the distance expect roughly ¼ illumination before cutoff. Set a finite distance in world units to bound work; `0` derives a radius from peak energy (`sqrt(100 * energy)` clamped to 1…500 for decay 2; see `effective_radius()` in `src/lights.rs`). `lighting::LocalLight::point` instead takes pre-scaled color and radius.
4. **Spot.** Last two parameters are outer **half-angle in radians** and penumbra 0…1. Inner angle ≈ outer × (1 − penumbra); attenuation squares a clamped cosine ramp. Aim local −Z via node `look_at`, or use `with_target(world_point)` to override. Local lights don't cast shadow maps.
5. **If lamps vanish**, check `STAGE_CLUSTERED_LIGHTS`, `settings.light_grid.enabled`, node/ancestor visibility and frustum intersection of the influence sphere. Zero `visible_local_lights` means inspect extraction before shading. Otherwise try `pipe.settings.debug_view = vela::lighting::DebugView::LightClusters;` then check radius, cone, grid `max_distance`, per-cell light limit and normals. Return to `Lit` before judging [post](post.md).

## Shadows

- Simple forward: enable `DirectionalLight::with_shadows(true)` and allocate `shadow_size > 1`. `shadow_extent` is half-width (0 auto). Full pipeline: **`STAGE_CSM` controls cascaded shadow maps**, not the sun's `cast_shadow`. A visible sun must illuminate the receiver for a visible shadow. `Mesh::with_shadows(false)` excludes a caster; it doesn't turn off receiving.
- Start with `DebugView::Cascades`. Fit `settings.csm.max_distance` to the playable area, then choose `cascade_count` (up to 4) and `shadow_size`. Increase `caster_back_distance` for tall off-slice casters. For acne, increase `receiver_depth_bias` or `texel_normal_bias` slightly; detached shadows suggest excessive bias. `pcf_radius_texels = 0.` for hard edges. `DirectionalLight::source_radius` (default 0.00465 rad) controls softness unless a positive fog sun radius overrides it.
- Use `.as_static()` for fixed meshes. `STAGE_SHADOW_CACHE` + `settings.cache.enabled` reuse pages; even stationary movable casters can settle into pages. Compare `DebugView::CacheStatus` and `t.cache_hits_frame`/`cache_misses_frame` after warmup. `pipe.extractor.invalidate_static_shadows()` forces refresh after external static changes.
- Fine detail near the feet → [contact shadows, AO, shafts & fog](atmosphere.md). Then add [TAA and exposure](post.md). Debug views bypass post. Working scenes: `examples/garden.rs`, `examples/volumetrics_sim/scene.rs`.
