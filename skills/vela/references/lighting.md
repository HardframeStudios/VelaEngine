# Lighting: Sun, Fill, Local Lights, Area Lights, Local Shadows & HDR Cameras

Features: `vela::lights` (base); `lighting` (`csm, shadow-cache, hdr, gtao, contact-shadows, clustered-lights, volumetric-fog`, no `gpu`); `area-lights`; `local-shadows`; `spot-cookies`; `parallax`; `ssr`; `height-fog`; `mip-blur`; `hdr-transparency`; `decals`; `gpu-crawlers`; `hdr-water`; `hdr-liquid`; `baked-light`; `surface-shader`.

## Contents

- [Invariants & Formulas](#invariants--formulas)
- [Structs & Reference Scene](#structs--reference-scene)
- [Baked Light (`baked-light`)](#baked-light-baked-light)
- [Offscreen Linear-HDR Camera (PiP Scopes / Monitors)](#offscreen-linear-hdr-camera-pip-scopes--monitors)
- [Surface Shader (`surface-shader`)](#surface-shader-surface-shader)

## Invariants & Formulas

- **Clustered shading & stages:** only `LightingPipeline` shades clustered point/spot/area lights (`Canvas`/`gpu::Renderer` use 1 sun + summed hemispheres). Primary directional light selection (`DirectionalLight::primary_from_scene`) chooses the **first visible** `DirectionalLight` in component insertion order regardless of `intensity` — toggle node visibility (`scene.set_visible`) rather than zeroing `intensity` when switching between suns. `STAGE_ALL` leaves **fog & SSR OFF**; enable bits via `settings.set_stage(bit, true)`.
- **Low preset:** `LightingSettings::low()` / `.with_low_quality()` keeps native resolution while disabling `god_rays.local_light_steps` (`0`, noticeable with local lights in fog), `gtao.spatial_filter` (`false`), `contact.enabled` (`false`), and `csm.pcf_radius_texels` (`0.0`), and lowering `god_rays.steps` (to `8`) and `ssr.steps` (to `12`).
- **Shadow caching & LOD:** changing `CascadeConfig::{shadow_layers, lod_scale, lod_fade_scale}` rebuilds static pages (`lod_scale` scales cascade LOD error, default `1.0`; `lod_fade_scale = 0.0` draws single-LOD pure depth-only shadows without `discard` cross-fade). Moving/editing static casters incrementally invalidates only overlapping cascades (`ShadowCache::advance_unaffected_revision` + SIMD `slice_overlaps_any_box_simd`). `CascadeCacheConfig::{settle_resting, settle_thrash_cooldown}` (default `true`, `60`) pauses resting-caster baking with exponential backoff on repeated evictions. `ReceiverFootprint::with_cone` computes exact sun-cone-swept blocker separation. Local shadow slots reuse culling only for unchanged, non-deforming caster tables; reallocating the atlas invalidates depth. When driving `SceneLightingExtractor` directly (outside `LightingPipeline`), call `confirm_shadows_rendered(generation)` after encoding or cascade pages and local slots redraw every frame. With two-phase occlusion and fog, refresh the sampled Hi-Z prefix after late draws (same-camera coarse tail stays conservative).
- **SSR (`ssr`):** `SsrConfig { distance: 32., thickness: 0.25, max_roughness: 0.5, strength: 1., steps: 24 }` — ray-marches roughness down to `0.005` (no `0.08` SSR cutoff, though the highlights of lights clamp roughness to `[0.08, 1.0]`). An environment (`ibl`) is reflected at the roughness of the material, unclamped: without TAA, small curved parts below about `0.08` shimmer more, so give them a higher roughness. With `hdr-transparency` + `ssr`, `AlphaMode::{Blend, Glass}` surfaces trace reflections against an automatic HDR snapshot.
- **HDR Blur Mips (`mip-blur`):** set `pipe.settings.hdr.blur_mips = Some(HdrBlurMips::{Off, AfterOpaque, AfterEffects, Manual})`; calling `pipe.encode_hdr_blur_mips(enc)` mid-`effects` skips a trailing duplicate dispatch. Linear HDR uses `mip_blur_linear_cs` (no alpha premul). Sample `pipe.screen_views().hdr_blur_view` (disjoint mips `1..N`) + `max_blur_lod()` while writing `hdr_view` (mip 0) to avoid wgpu subresource hazards.
- **Linear-HDR Effects (run inside `render_captured_with_effects`):**
  - `gpu-crawlers`: `pipe.draw_crawlers_hdr(&crawler_pass, enc, count)` (`CrawlerHdrPass::{new, with_bead_count}`, `prepare_chunks` with `CrawlerChunkMeta { wound_angle, .. }`, non-chunk `wetness`, procedural tear/wound knobs `tear_flare`, `tear_jaggedness`, `core_bulge`, `wound_gash_depth`, `time`, and `HdrExtraSpot`).
  - `decals`: `pipe.draw_decals_hdr(&mut decals, enc, count)` (`HdrDecalsPass`: reverse-Z back-face OBB projection using read-only `depth_view` early-Z + `vis_view` oct-normals, Group 0 lighting, `ColorWrites::COLOR`, 2-slot dual-camera cache; `DecalInstance::params = [age, stable_seed, drip_rate, kind]` with `.with_seed`/`.with_age`/`.with_drip_rate`/`.with_kind`).
  - `hdr-water` / `hdr-liquid`: `pipe.draw_water_hdr(...)` (`HdrWaterPass`, Gerstner waves, sliding ripples, `STAGE_HEIGHT_FOG`, 2-slot cache) and `pipe.draw_liquid_hdr(...)` (`HdrLiquidResolve`, Group 0 lit screen-space liquid).
  - Custom build-time GLSL effects can `#include "lit_group0.glsl"` using `vela_lighting::shader_include_dir()`, `lit_group0_defines()`, and `contracts::lit_group0_contract_with(name, LitGroup0Flags)` (zero `wgpu` via `shader-contracts`); use `sun_transmission(p)` alongside `lit_csm_shadow(...)` so direct sunlight matches height-fog attenuation on opaque surfaces.
- **Spotlight cookies & local shadows:** `SpotLight::with_cookie_map(layer)` / `LocalLight::with_cookie_map(layer)` + `pipe.set_spot_cookies(Some(texture.view.clone()))` (supply mips). `MAX_LOCAL_SHADOWS = 32` (`local_shadows.budget` defaults to `8`, with static/movable caching, `shadow_layers` filtering, and volumetric occlusion); `max_lights_per_cell` defaults to `128` (`1..=256`). Zero-intensity lights and zero-sun CSM/contact shadows are bypassed automatically; `LitRenderer::idle_keep_frames` (default `60`) retains idle GTAO, contact-shadow, light-grid-index, and volumetric targets before freeing them.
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
// RectAreaLight{ color: ONE, intensity: 10., width: 1., height: 1., distance: 0., cast_shadow: false } // V4 asset-scene AREA
// LocalLight::point(c, r) / spot(c, r, inner, outer) + .with_direction/.with_decay/.with_falloff_exponent/.with_shadows/.with_cookie_map
// LocalShadowConfig { budget: 8, resolution: 512, depth_bias_texels: 0.5, normal_bias: 1.5, retention_hysteresis: 1.15, rect_fov_degrees: 130., near_fraction: 0.005, min_near: 0.05, max_near: 0.25, shadow_layers: u32::MAX, lod_texels: 1.5 }
// LightGridConfig   { enabled: true, pixel_size_shift: 5, z_slices: 32, log_z_scale: 4., max_distance: 800., max_lights_per_cell: 128, max_culled_entries: 1_048_576 }
use vela::{lighting::LightingPipeline, prelude::*};

let mut pipe = LightingPipeline::new(&device, &queue, format, w, h, 1024);
pipe.settings.csm.shadow_size = 1024;
#[cfg(feature = "local-shadows")] { pipe.settings.local_shadows.budget = 4; } // 1 slot/spot|rect, 6/point; a spot with angle > 1.3 rad takes 5 more that no other lamp needs (else its 1 map leaves the rim lit)
scene.add("sun").at(4., 7., 3.).with(DirectionalLight::new(Vec3::new(1.,0.94,0.84), 3.2).with_target(Vec3::ZERO).with_shadows(true));
scene.add("spot").at(-3., 4., 2.).with(SpotLight::new(Vec3::ONE, 30., 12., 0.5, 0.3).with_target(Vec3::ZERO).with_shadows(true));
pipe.render(&queue, &mut scene, camera, &target)?;
let t = &pipe.extractor.telemetry; // visible_local_lights, active_cascades, local_shadow_slots, local_shadow_renders, local_shadow_cache_hits, lost_fog_volumes (more than 256 `LocalFogVolume`s in view)
```

- **Sun shadow memory:** the maps take `shadow_size² × 32` bytes (134 MB at 2048) from the first frame with sun until `settings.csm.keep_frames` (300) frames without it. `settings.set_stage(STAGE_CSM, false)` frees them at once. Their size is `settings.csm.shadow_size`, not the argument of `LightingPipeline::new`.
- **Diagnose:** `pipe.settings.debug_view = DebugView::{Lit, Cascades, CacheStatus, DirectOnly, IndirectOnly, Gtao, BentNormals, ContactShadows, LightClusters, GeometryClusters, FogTransmittance, VolumetricInscatter, LocalFogTiles}`. Return to `Lit` before tuning post-processing.
- **ScreenViews & reverse-Z sampler:** `pipe.screen_views()` exposes `{ depth_view, vis_view, surface_view, hdr_view, hdr_pyramid_view, hdr_blur_view, hdr_mip_count, width, height, generation, hdr_generation }` (key custom bind groups on `generation`/`hdr_generation`). Use `vela::lighting::gpu::reverse_z_shadow_sampler(&device)` (`CompareFunction::GreaterEqual`) for custom reverse-Z shadow sampling.

## Baked Light (`baked-light`)

Lightmaps and per-vertex baked light on opaque, cutout, and transparent meshes in place of live diffuse light. Maps also require a texture feature (`texture-rgba16f`, `texture-bc6h`, etc.).

```rust
use std::sync::Arc;
use vela::{
    asset::light::LightGroup,
    lighting::{STAGE_BENT_NORMAL, STAGE_CONTACT_SHADOWS, STAGE_GTAO, baked::{BakedGroup, BakedLight}},
};
let light = Arc::new(std::mem::take(&mut asset.light));
// Load one map per layer first (`layout` describes one layer; pipeline copies into its array):
pipe.baked.load_map(&device, &queue, (&light, 1), layout, &mip_levels)?;
let groups = asset.attach_light(&mut scene, &light, &made.resolved, &made.plan)?; // after instantiate_with_lod_options
let groups = asset.attach_light(&mut scene, &light, &objects, &Default::default())?; // after instantiate
// Manual setup: one BakedGroup object, then one surface per mesh level (finest first) or per instance & level:
let group = scene.add("hall").with(BakedGroup::new(&light, 1).ok_or("no group 1")?).id();
scene.insert(wall, BakedLight::new(group, surface))?;
// Per-frame weight updates (few words uploaded); switch active layers via `group.active = LightGroup::new(&[(2, 1.), (3, 0.)])?`:
scene.get_mut::<BakedGroup>(group).ok_or("group")?.set_weight(1, 0.4);
```

- **Replaces, never doubles:** an active `SUN` layer removes live diffuse sun (keeping its specular glint and shadow), `SKY` replaces hemisphere/IBL diffuse, `LOCAL` adds only. **Weight-0 layers still replace live light** — drop a layer from the group to restore live light. Do not leave a live lamp near surfaces already lit by a `LOCAL` layer.
- `settings.baked: BakedLightSettings { reflection_dimming: 1., ambient_occlusion: 0. }`: environment reflections of `SKY` surfaces scale by `min(luma(baked) / luma(open sky), 1)`; screen GTAO on baked light defaults off because the bake includes AO (material AO maps still apply).
- **`STAGE_GTAO` and `STAGE_CONTACT_SHADOWS` stay on until disabled:** GTAO still dims reflections, live-sky surfaces without `SKY`, and unbaked meshes; contact shadows still occlude the live sun. In a fully baked scene with no live sun, disable them before `frame_pipelines`:
  `for stage in [STAGE_GTAO, STAGE_BENT_NORMAL, STAGE_CONTACT_SHADOWS] { pipe.settings.set_stage(stage, false); }`
- `pipe.baked.options: BakedLightOptions { map_places: 5, spare_layers: 1 }` (read on first load / buffer growth). Cross-fade: load B, activate `(A, 1.), (B, 0.)`, ramp weights, drop A. New maps reuse a free slot, then the oldest unused slot from the prior frame, else `LightMapError::Full`. Changing map size/format/mips/encoding requires `unload_maps()` first.
- `prepare`/`render` return `RenderError::BakedLight(NeedsHdr)`. Every other `BakedLightError` leaves only what it is about to the live light, the rest keeps its baked light, and `pipe.take_refused()` returns `Refused::BakedLight(error)` once. Print it (`render.md`).
  - `Geometry`, `Surfaces`, `Layers`, `Group`: a mistake in one object or group. All: `pipe.extractor.baked.wrong`.
  - `Map { group, layer }`: a layer has a weight and its map is not loaded; once per map. Live light until `load_map`, then baked light by itself. This is a safety net and visible as a jump: **load the map first, then give the weight**.
  - `NoRoom { objects, required, limit }`: light by vertex + light UVs over the device's buffer limit (4 B per vertex and active layer). Meshes on the GPU get room first, in scene order. Told again when more objects lose theirs. Also counts objects drawn from hierarchy pages while the pool has no room for pages with light (12 B per cluster), and objects whose records do not fit (28 B per record, plus 28 B per level; `surfaces` per instance makes a record for each). Fix: fewer active layers, light maps, fewer lit vertices, or one `surfaces` list for all instances. Now: `pipe.baked.live.why`.
- Levels of one mesh must be all-map or all-vertex (`None` = live light). `gpu::Renderer` and `Canvas` ignore baked light.
- **Virtual geometry:** build with `virtualized_lit` (baked `.vela` files include it) and attach normally. Per-vertex light pages load/evict per group (`max_resident_bytes` counts `4 B * light_verts * active_planes + 12 B/cluster`; weight-0 layers still consume memory). Inspect `pipe.extractor.baked.paged_levels` and `pipe.baked.page_writes`. If the 12 B/cluster do not fit the device's buffer limit, frames go on with live light on objects drawn from pages, and `pipe.baked.pages_full` is `Some` with the error (report it once); baked light comes by itself once geometry is freed.
- **Buffer-limit isolation:** if per-vertex/light-UV planes or baked-light records exceed `max_storage_buffer_binding_size`, whole objects that do not fit draw with live light (`pipe.baked.planes_full`, `pipe.baked.records_full` hold `Option<BakedRefusal>`), and recover automatically when scene edits free room. Meshes exceeding pool limits in main, shadow, or transparent passes are skipped and cached in `pipe.refused_meshes` (`PoolRefusals { entries: Vec<RefusedMesh>, .. }`; drain new refusals once via `take_new()`); on pool releases/repacks (or DAG `resident_bytes` drop/`policy` change), only entries whose stored footprint fits `pool.live + need <= limit` are retried (invalidating cached shadows for same-frame recovery), leaving unready entries and their `reported` flag untouched; dropped geometries are pruned automatically.
- **`AlphaMode::{Blend, Glass}`** (`hdr-transparency`) draw the source mesh with baked light (with or without `ssr`), no screen AO/contact shadows, and keep the full mesh + light resident.
- **Next scene without a hitch:** prepare it while the old one is drawn (`examples/baked_light --rooms`):
  ```rust
  let mut ahead = SceneAhead::new(&next)?; // lighting::ahead; geometry + LODs always, light with `baked-light`
  pipe.reserve_ahead(&queue, &mut ahead)?; // optional: buffers grow once, now
  // Each frame, not between `prepare` and `encode`:
  let progress = pipe.prepare_ahead(&queue, &mut ahead, 1 << 20)?; // whole meshes and planes, ~bytes per frame
  if progress.is_done() { scene = next; drop(ahead); } // earlier is allowed: that frame sends the rest
  ```
  - Wrong baked light stops neither `SceneAhead::new` nor `follow`: `ahead.wrong` lists the mistakes that the first frame would tell, and `ahead.missing_maps` (after each `prepare_ahead`) the maps with a weight that are not loaded.
  - A living `SceneAhead` pins its light and maps; dropping it (scene abandoned) frees them. `Err(BufferTooLarge)` names bytes needed; nothing prepared is lost.
  - Moving a `Mesh` + its light `Arc`s to another scene sends nothing. After changing the prepared scene or its `AssetLight`: `ahead.follow(&next)?`, then `prepare_ahead` again; keep the `Arc`s of unchanged planes. Maps of a replaced asset: `pipe.baked.follow_light(&old, &new)`.
  - Light maps: call `load_map` for the next scene yourself, one per frame, and raise `map_places` to hold both scenes. All scenes share one array: another size/format is `LightMapError::Array { loaded, given }`.
  - Known sizes: `pipe.baked.reserve_exact(&device, &queue, bytes)`. Never edit `planes.held`: `pipe.baked.release_dead()`.
- **Cost & precompile:** zero binding overhead until a baked surface enters view (`pipe.baked.{visible, rebuilds, group_writes, planes.written_bytes}`). Attach the first `BakedLight` before `frame_pipelines(&scene)` so baked-light pipelines compile in place of live-light ones.

## Offscreen Linear-HDR Camera (PiP Scopes / Monitors)

```rust
let mut scope = LightingPipeline::hdr_with_gpu_scene(&device, &queue, 512, 512, 1024, pipe.scene_gpu.clone());
// Exclude viewmodels via Camera.layers & Mesh.layers; install MaterialTable/IBL on `scope` if textured.
let hdr = scope.render_hdr(&queue, &mut scene, scope_cam, [512, 512])?; // HdrTarget { view, depth, extent, generation }
// Key lens bind group on `hdr.generation`; composite `hdr.view` in main `render_captured_with_effects` before post.
// Zero-latency bone-mounted PiP (no scene mutation / shadow-cache epoch bump): scope.capture_extent_at(&scene, scope_cam, world_mat4, [512, 512])?;
// Also: render_hdr_with, capture_extent, render_captured_hdr[_with_effects], prepare_hdr_target, hdr_target().
```

## Surface Shader (`surface-shader`)

One application GLSL function modifies opaque surfaces before the BRDF (use standard base/ORM/normal maps for view-independent detail; reserve this for view-dependent effects like directional pile).

```rust
use vela::lighting::{gpu_surface::SurfaceInputs, surface_shader::SurfaceShader};
let shader = SurfaceShader::compile(include_str!("rug.glsl"))?; // requires `glsl`; slow — prefer build.rs in shipping apps
pipe.renderer.set_surface_shader(Some((&shader, SurfaceInputs { params, maps, sampler })));
mesh.surface_detail = SurfaceDetail::App(0); // 0..=255, passed to app_surface as `id`
queue.write_buffer(&params, 0, bytes);       // update uniform data any time; re-call set_surface_shader if inputs change
```
```glsl
layout(std140, set = 2, binding = 20) uniform Params { vec4 dirt; } app; // >= 16 bytes
layout(set = 2, binding = 21) uniform texture2DArray app_maps;           // D2Array view, filterable
layout(set = 2, binding = 22) uniform sampler app_sampler;
Surface app_surface(Surface s, uint id) { // s.p world, s.object_p, s.n, s.base (rgb, metalness), s.glow (emission, roughness), s.ao
    float m = textureLod(sampler2DArray(app_maps, app_sampler), vec3(s.p.xz, 0.0), 0.0).r;
    s.base.rgb = mix(s.base.rgb, app.dirt.rgb, m);
    return s;
}
```

- **Execution scope:** runs in visibility resolve (whole and virtual meshes, baked light, and SSR hits). Does not run on transparents, non-`STAGE_HDR` frames, shadows, GTAO, or depth. No UVs or derivatives (`textureLod` only).
- **After `scene.rebase_origin`:** `s.p` is a scene position. For a pattern that stays in place use `s.p + frame.origin.xyz` (wrapped modulo `PATTERN_SPAN` = 1280 m; tile custom patterns by a divisor of 1280 m to avoid seams).
- **Dielectrics only:** `App(id)` shares the metalness slot, so `Material::metalness` must be `0.0` (the function may write `s.base.w`). Without an installed shader, `App` draws as `Standard`.
- **One function per renderer:** branch on `id`; pass `None` to restore untouched pipelines. Precompile with `pipe.frame_pipelines(&scene).compile().await`.
- **Texture limit & zero-compiler builds:** 16 sampled textures hold all features together except `texture-buckets*` (up to 28 with `texture-buckets-4`; check `gpu::required_resources()`). For zero runtime compiler, run `SurfaceShader::compile` in `build.rs` with matching `vela-lighting` features and embed its public WGSL fields.
