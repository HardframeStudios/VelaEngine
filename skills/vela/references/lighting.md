# Lighting: Sun, Fill, Local Lights, Area Lights, Local Shadows & HDR Cameras

Changing `CascadeConfig::shadow_layers` forces a page rebuild even with unchanged camera and caster revision.

Local shadow slots reuse culling only for unchanged, non-deforming caster tables. Reallocating the atlas invalidates depth. With two-phase occlusion and fog, refresh the sampled Hi-Z prefix after late draws; the same-camera coarse tail stays conservative.

Features: `lights` (base); `lighting` (`csm,shadow-cache,hdr,gtao,contact-shadows,clustered-lights,volumetric-fog`, no `gpu`); `area-lights`; `local-shadows`; `spot-cookies`; `parallax`; `ssr`; `mip-blur`; `hdr-transparency`; `gpu-crawlers`; `hdr-water`.

## Invariants & Formulas

- Only `LightingPipeline` shades clustered point/spot/area lights (`Canvas`/`gpu::Renderer` use 1 sun + summed hemispheres). `STAGE_ALL` leaves **fog & SSR OFF**; toggle bits with `settings.set_stage(bit, true)`.
- **SSR (`ssr`):** `SsrConfig { distance: 32., thickness: 0.25, max_roughness: 0.5, strength: 1., steps: 24 }` — honors roughness down to `0.005` (no `0.08` SSR cutoff, so mirrors/water work with low `max_roughness`). With `hdr-transparency` + `ssr`, `AlphaMode::Blend` surfaces also trace reflections against an automatic HDR snapshot.
- **Deferred `hdr_blur_mips` (`mip-blur`):** set `pipe.settings.hdr.hdr_blur_mips_after_effects = true` to defer the built-in HDR blur mip pyramid until AFTER `render_captured_with_effects` (or call `pipe.encode_hdr_blur_mips(enc)` explicitly mid-`effects`) so custom HDR effects appear in bloom/blur mips.
- **Linear-HDR Crawlers & Indoor Water (`gpu-crawlers`, `hdr-water`):** inside `effects`, call `pipe.draw_crawlers_hdr(&crawler_pass, enc, worm_count)` (`CrawlerHdrPass`/`CrawlerHdrConfig`, writes HDR + reverse-Z + clears `vis_view`) and `pipe.draw_water_hdr(&mut water_pass, &queue, enc, list, cfg)` (`HdrWaterPass`/`HdrWaterConfig`, Group 0 clustered/area lights + local shadows + depth-safe refraction + SSR + optional `Ripples` heightfield; zero glow in unlit indoor rooms).
- **Spotlight cookies (`spot-cookies`):** `SpotLight::with_cookie_map(layer)` / `LocalLight::with_cookie_map(layer)` + `pipe.set_spot_cookies(Some(texture.view.clone()))` projects 2D-array masks into spotlight cones. `MAX_LOCAL_SHADOWS = 32` (`local_shadows.budget` defaults to **`8`**, with dual static/movable shadow caching, `shadow_layers` filtering, and volumetric occlusion); `lights_buffer` grows dynamically from `1024`; `max_lights_per_cell` defaults `128` (`1..=256`). Zero-intensity lights & zero-sun CSM/contact shadows are auto-bypassed.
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
// SpotLight    { color: ONE, intensity: 1., distance: 0., angle: FRAC_PI_3, penumbra: 0.2, decay: 2., target: None, cast_shadow: false, cookie_map: None }
// RectAreaLight{ color: ONE, intensity: 10., width: 1., height: 1., distance: 0., decay: 2., cast_shadow: false } // V4 asset-scene AREA
// LocalLight::point(c, r) / spot(c, r, inner, outer) + .with_direction/.with_decay/.with_falloff_exponent/.with_shadows/.with_cookie_map
// LocalShadowConfig { budget: 8, resolution: 512, depth_bias: 0.0005, normal_bias: 1.5, retention_hysteresis: 1.15, rect_fov_degrees: 130., near_fraction: 0.005, min_near: 0.05, max_near: 0.25, shadow_layers: u32::MAX, lod_texels: 1.5 }
// LightGridConfig   { enabled: true, pixel_size_shift: 5, z_slices: 32, log_z_scale: 4., max_distance: 800., max_lights_per_cell: 128, max_culled_entries: 1_048_576 }
use vela::{lighting::LightingPipeline, prelude::*};

let mut pipe = LightingPipeline::new(&device, &queue, format, w, h, 1024);
pipe.settings.csm.shadow_size = 1024;
#[cfg(feature = "local-shadows")] { pipe.settings.local_shadows.budget = 4; } // 1 slot/spot|rect, 6/point
scene.add("sun").at(4., 7., 3.).with(DirectionalLight::new(Vec3::new(1.,0.94,0.84), 3.2).with_target(Vec3::ZERO).with_shadows(true));
scene.add("spot").at(-3., 4., 2.).with(SpotLight::new(Vec3::ONE, 30., 12., 0.5, 0.3).with_target(Vec3::ZERO).with_shadows(true));
pipe.render(&queue, &mut scene, camera, &target)?;
let t = &pipe.extractor.telemetry; // visible_local_lights, active_cascades, local_shadow_slots, local_shadow_renders, local_shadow_cache_hits
```

- **Diagnose:** `pipe.settings.debug_view = DebugView::{Lit, Cascades, CacheStatus, DirectOnly, IndirectOnly, Gtao, BentNormals, ContactShadows, LightClusters, GeometryClusters, FogTransmittance, VolumetricInscatter, LocalFogTiles}`. Return to `Lit` before tuning [post.md](post.md).
- **ScreenViews & reverse-Z sampler:** `pipe.screen_views()` exposes `{ depth_view, vis_view, surface_view, hdr_view, hdr_pyramid_view, hdr_mip_count, width, height, generation, hdr_generation }` (key custom bind groups on `generation`/`hdr_generation`). Use `vela::lighting::gpu::reverse_z_shadow_sampler(&device)` (`CompareFunction::GreaterEqual`) for custom reverse-Z shadow sampling.

## Offscreen Linear-HDR Camera (PiP Scopes / Monitors)

```rust
let mut scope = LightingPipeline::hdr_with_gpu_scene(&device, &queue, 512, 512, 1024, pipe.scene_gpu.clone());
// Exclude viewmodels via Camera.layers & Mesh.layers; install MaterialTable/IBL on `scope` if textured.
let hdr = scope.render_hdr(&queue, &mut scene, scope_cam, [512, 512])?; // HdrTarget { view, depth, extent, generation }
// Key lens bind group on `hdr.generation`; composite `hdr.view` in main `render_captured_with_effects` before post.
// Also: render_hdr_with, capture_extent, render_captured_hdr[_with_effects], prepare_hdr_target, hdr_target().
```
