# Lighting: Sun, Fill, Local Lights, Area Lights, Local Shadows & HDR Cameras

Features: `lights` (base); `lighting` (`csm,shadow-cache,hdr,gtao,contact-shadows,clustered-lights,volumetric-fog`, no `gpu`); `area-lights`; `local-shadows`.

## Invariants & Formulas

- Only `LightingPipeline` shades clustered point/spot/area lights (`Canvas`/`gpu::Renderer` use 1 sun + summed hemispheres). `STAGE_ALL` leaves **fog & SSR OFF**; toggle bits with `settings.set_stage(bit, true)`.
- **No native spotlight cookies/gobos/IES** (add custom HDR pass via [embedding.md](embedding.md)). `MAX_LOCAL_SHADOWS = 16` (`local_shadows.budget` defaults to **`0`**!); `lights_buffer` grows dynamically from `1024`; `max_lights_per_cell` defaults `128` (`1..=256`).
- **Light math:**
  - Sun dir toward sun = `normalize(pos - target)`; radiance = `color * intensity` (not distance-attenuated).
  - Hemisphere diffuse blends `ground -> sky` by `(1 + n.y) / 2` (replaced by installed IBL `Probe`).
  - Point/spot/area window (`decay = 2`, `falloff_exponent = 0`): `R = dist > 0 ? dist : clamp(sqrt(100*E), 1..500)`; `w = clamp(1 - (d/R)^4, 0, 1)`; `atten = w^2 / max(d^2, 0.01)` (nonzero `falloff_exponent = e` uses `(1 - d^2/R^2)^e`).
  - Spot cone: `angle` = **outer half-angle rad** (`0.02..PI/2-0.01`), `inner ≈ angle * (1 - penumbra)`, smooth squared cosine ramp.
  - `RectAreaLight`: emits one-sided from local `−Z` across `±w/2` (X), `±h/2` (Y); `L_e = color * intensity / (π · w · h)`.

## Structs & Reference Scene

```rust
// DirectionalLight::new(color, intensity) { color, intensity, target: ZERO, cast_shadow: false, shadow_extent: 0., source_radius: 0.00465 }
// HemisphereLight::new(sky, ground, intensity) { sky_color, ground_color, intensity }
// PointLight   { color: ONE, intensity: 1., distance: 0., decay: 2., cast_shadow: false }
// SpotLight    { color: ONE, intensity: 1., distance: 0., angle: FRAC_PI_3, penumbra: 0.2, decay: 2., target: None, cast_shadow: false }
// RectAreaLight{ color: ONE, intensity: 10., width: 1., height: 1., distance: 0., decay: 2., cast_shadow: false } // V4 asset-scene AREA
// LocalLight::point(c, r) / spot(c, r, inner, outer) + .with_direction/.with_decay/.with_falloff_exponent/.with_shadows
// LocalShadowConfig { budget: 0, resolution: 512, depth_bias: 0.0005, normal_bias: 1.5, retention_hysteresis: 1.15, rect_fov_degrees: 130., near_fraction: 0.005, min_near: 0.05, max_near: 0.25 }
// LightGridConfig   { enabled: true, pixel_size_shift: 5, z_slices: 32, log_z_scale: 4., max_distance: 800., max_lights_per_cell: 128, max_culled_entries: 1_048_576 }
use vela::{lighting::LightingPipeline, prelude::*};

let mut pipe = LightingPipeline::new(&device, &queue, format, w, h, 1024);
pipe.settings.csm.shadow_size = 1024;
#[cfg(feature = "local-shadows")] { pipe.settings.local_shadows.budget = 4; } // 1 slot/spot|rect, 6/point
scene.add("sun").at(4., 7., 3.).with(DirectionalLight::new(Vec3::new(1.,0.94,0.84), 3.2).with_target(Vec3::ZERO).with_shadows(true));
scene.add("spot").at(-3., 4., 2.).with(SpotLight::new(Vec3::ONE, 30., 12., 0.5, 0.3).with_target(Vec3::ZERO).with_shadows(true));
pipe.render(&queue, &mut scene, camera, &target)?;
let t = &pipe.extractor.telemetry; // visible_local_lights, active_cascades, active_local_shadows, local_shadow_cache_hits
```

- **Diagnose:** `pipe.settings.debug_view = DebugView::{Lit, DirectOnly, IndirectOnly, LightClusters, Cascades, Gtao, BentNormals, ContactShadows, Clusters}`. Return to `Lit` before tuning [post.md](post.md).

## Offscreen Linear-HDR Camera (PiP Scopes / Monitors)

```rust
let mut scope = LightingPipeline::hdr_with_gpu_scene(&device, &queue, 512, 512, 1024, pipe.scene_gpu.clone());
// Exclude viewmodels via Camera.layers & Mesh.layers; install MaterialTable/IBL on `scope` if textured.
let hdr = scope.render_hdr(&queue, &mut scene, scope_cam, [512, 512])?; // HdrTarget { view, depth, extent, generation }
// Key lens bind group on `hdr.generation`; composite `hdr.view` in main `render_captured_with_effects` before post.
// Also: render_hdr_with, capture_extent, render_captured_hdr[_with_effects], prepare_hdr_target, hdr_target().
```
