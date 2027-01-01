# Lighting: Sun, Fill, Local Lights, Area Lights, Local Shadows & HDR Cameras

Features: `vela::lights` (base); `lighting` (`csm, shadow-cache, hdr, gtao, contact-shadows, clustered-lights, volumetric-fog`, no `gpu`); `area-lights`; `local-shadows`; `spot-cookies`; `parallax`; `ssr`; `height-fog`; `mip-blur`; `hdr-transparency`; `decals`; `gpu-crawlers`; `hdr-water`; `hdr-liquid`; `baked-light`; `surface-shader`.

## Contents

- [Invariants & Formulas](#invariants--formulas)
- [Structs & Reference Scene](#structs--reference-scene)
- [Volumetric ONNX](#volumetric-onnx)
- [Baked Light (`baked-light`)](#baked-light-baked-light)
- [Offscreen Linear-HDR Camera (PiP Scopes / Monitors)](#offscreen-linear-hdr-camera-pip-scopes--monitors)
- [Surface Shader (`surface-shader`)](#surface-shader-surface-shader)
- [Render Methods (`render-*`)](#render-methods-render-)

## Invariants & Formulas

- **Clustered shading & stages:** only `LightingPipeline` shades clustered point/spot/area lights (`Canvas`/`gpu::Renderer` use 1 sun + summed hemispheres). `STAGE_ALL` omits `STAGE_HEIGHT_FOG` and `STAGE_SSR` — enable explicitly via `settings.set_stage(STAGE_HEIGHT_FOG, true)` / `set_stage(STAGE_SSR, true)`.
- **Shadow caching & LOD:** changing `CascadeConfig::{shadow_layers, lod_scale, lod_fade_scale}` rebuilds static pages (`lod_scale` scales cascade LOD error, default `1.0`; `lod_fade_scale = 0.0` draws single-LOD pure depth-only shadows without `discard` cross-fade). Moving/editing static casters incrementally invalidates only overlapping cascades (`ShadowCache::advance_unaffected_revision` + SIMD `slice_overlaps_any_box_simd`). `CascadeCacheConfig::{settle_resting, settle_thrash_cooldown}` (default `true`, `60`) pauses resting-caster baking with exponential backoff on repeated evictions. `ReceiverFootprint::with_cone` computes exact sun-cone-swept blocker separation. Local shadow slots reuse culling only for unchanged, non-deforming caster tables; reallocating the atlas invalidates depth. When driving `SceneLightingExtractor` directly (outside `LightingPipeline`), call `confirm_shadows_rendered(generation)` after encoding or cascade pages and local slots redraw every frame. With two-phase occlusion and fog, refresh the sampled Hi-Z prefix after late draws (same-camera coarse tail stays conservative).
- **SSR (`ssr`):** `SsrConfig { distance: 32., thickness: 0.25, max_roughness: 0.5, strength: 1., steps: 24 }` — ray-marches roughness down to `0.005` (no `0.08` SSR cutoff, though direct GGX shading in `forward_lit` clamps roughness to `[0.08, 1.0]`). With `hdr-transparency` + `ssr`, `AlphaMode::{Blend, Glass}` surfaces trace reflections against an automatic HDR snapshot.
- **HDR Blur Mips (`mip-blur`):** set `pipe.settings.hdr.blur_mips = Some(HdrBlurMips::{Off, AfterOpaque, AfterEffects, Manual})`; calling `pipe.encode_hdr_blur_mips(enc)` mid-`effects` skips a trailing duplicate dispatch. Linear HDR uses `mip_blur_linear_cs` (no alpha premul). Sample `pipe.screen_views().hdr_blur_view` (disjoint mips `1..N`) + `max_blur_lod()` while writing `hdr_view` (mip 0) to avoid wgpu subresource hazards.
- **Linear-HDR Effects (run inside `render_captured_with_effects`):**
  - `gpu-crawlers`: `pipe.draw_crawlers_hdr(&crawler_pass, enc, count)` (`CrawlerHdrPass::{new, with_bead_count}`, `prepare_chunks` with `CrawlerChunkMeta { wound_angle, .. }`, non-chunk `wetness`, procedural tear/wound knobs `tear_flare`, `tear_jaggedness`, `core_bulge`, `wound_gash_depth`, `time`, and `HdrExtraSpot`).
  - `decals`: `pipe.draw_decals_hdr(&mut decals, enc, count)` (`HdrDecalsPass`: reverse-Z back-face OBB projection using read-only `depth_view` early-Z + `vis_view` oct-normals, Group 0 lighting, `ColorWrites::COLOR`, 2-slot dual-camera cache; `DecalInstance::params = [age, stable_seed, drip_rate, kind]` with `.with_seed`/`.with_age`/`.with_drip_rate`/`.with_kind`).
  - `hdr-water` / `hdr-liquid`: `pipe.draw_water_hdr(...)` (`HdrWaterPass`, Gerstner waves, sliding ripples, `STAGE_HEIGHT_FOG`, 2-slot cache) and `pipe.draw_liquid_hdr(...)` (`HdrLiquidResolve`, Group 0 lit screen-space liquid).
  - Custom build-time GLSL effects can `#include "lit_group0.glsl"` using `vela_lighting::shader_include_dir()`, `lit_group0_defines()`, and `contracts::lit_group0_contract_with(name, LitGroup0Flags)` (zero `wgpu` via `shader-contracts`).
- **Spotlight cookies & local shadows:** `SpotLight::with_cookie_map(layer)` / `LocalLight::with_cookie_map(layer)` + `pipe.set_spot_cookies(Some(texture.view.clone()))` (supply mips). `MAX_LOCAL_SHADOWS = 32` (`local_shadows.budget` defaults to `8`, with static/movable caching, `shadow_layers` filtering, and volumetric occlusion); `max_lights_per_cell` defaults to `1024` (`1..=4096`). Zero-intensity lights and zero-sun CSM/contact shadows are bypassed automatically.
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
// LightGridConfig   { enabled: true, pixel_size_shift: 5, z_slices: 32, log_z_scale: 4., max_distance: 800., max_lights_per_cell: 1024, max_culled_entries: 1_048_576, max_grown_entries: 1 << 25 } // the light list grows when cells ask for more
use vela::{lighting::LightingPipeline, prelude::*};

let mut pipe = LightingPipeline::new(&device, &queue, format, w, h, 1024);
pipe.settings.csm.shadow_size = 1024;
#[cfg(feature = "local-shadows")] { pipe.settings.local_shadows.budget = 4; } // 1 slot/spot|rect, 6/point
scene.add("sun").at(4., 7., 3.).with(DirectionalLight::new(Vec3::new(1.,0.94,0.84), 3.2).with_target(Vec3::ZERO).with_shadows(true));
scene.add("spot").at(-3., 4., 2.).with(SpotLight::new(Vec3::ONE, 30., 12., 0.5, 0.3).with_target(Vec3::ZERO).with_shadows(true));
pipe.render(&queue, &mut scene, camera, &target)?;
let t = &pipe.extractor.telemetry; // visible_local_lights, active_cascades, local_shadow_slots, local_shadow_renders, local_shadow_cache_hits
```

- **Diagnose:** `pipe.settings.debug_view = DebugView::{Lit, Cascades, CacheStatus, DirectOnly, IndirectOnly, Gtao, BentNormals, ContactShadows, LightClusters, GeometryClusters, FogTransmittance, VolumetricInscatter, LocalFogTiles}`. Return to `Lit` before tuning post-processing.
- `contact-filter` (opt-in): `pipe.renderer.contact_filter = Some(Box::new(|encoder, screen| { /* ... */ }))` (`FnMut + Send + Sync`). Runs after active contact shadows, before lighting. Sample `screen.contact_view` (RGBA8 visibility, 1 = lit), then write it in a separate pass; rebind on `screen.generation` changes.
- **ScreenViews & reverse-Z sampler:** `pipe.screen_views()` exposes `{ depth_view, vis_view, surface_view, hdr_view, hdr_pyramid_view, hdr_blur_view, hdr_mip_count, width, height, generation, hdr_generation }` (key custom bind groups on `generation`/`hdr_generation`). Use `vela::lighting::gpu::reverse_z_shadow_sampler(&device)` (`CompareFunction::GreaterEqual`) for custom reverse-Z shadow sampling.

## Volumetric ONNX

`npu` (opt-in on `vela-engine`, enabled by default in `vela-examples`): enable the volumetric pass once at level load; use ordinary `pipe.render` thereafter. No scene training or external model files.

```rust
use vela::prelude::*;
let status = pipe.enable_neural_lighting(Default::default())?;
scene.add("plume").at(0., 2., -6.).scale(Vec3::new(2., 4., 2.))
    .with(LocalFogVolume::steam(0.2));
scene.add("lamp").at(1., 2., -6.).with(PointLight::new(Vec3::ONE, 40., 12.));
```

- `vela::lighting::NeuralStatus::{Ready(Endpoint), Fallback(String)}`. `Auto` requires an NPU endpoint or keeps native GPU fog (including web). Package ONNX Runtime or set `ORT_DYLIB_PATH`. For a required endpoint set `NeuralLighting { target: vela::onnx::Target::Npu, ..Default::default() }`; load errors propagate. Check `pipe.neural.as_deref()` → `status`, `stats` for worker errors and applied frames.
- Enables height, local and froxel stages; requires an HDR render method. Uses the primary directional light, summed hemispheres, clustered points/spots/rectangles, `WeatherZone`, height layers and voxelized `LocalFogVolume`s. `smoke(density)` and `steam(density)` are Gaussian presets; peak extinction in inverse world units. Animate the node transform.
- `NeuralLighting::default().with_field(|s| Medium { density: ..., ..Default::default() })` adds a procedural `vela::lighting::neural::Medium` at each world-space `Sample { position, ray, time }`; `time` is elapsed since load. Callback runs off-thread; `illumination` adds linear RGB even without extra density. `sun_visibility` multiplies directional lighting (0–1).
- `update_hz` defaults to 30 (0 uncapped). Delayed volumes are sampled in their original camera view. Lights and fog volumes entering/leaving the frustum refresh on the next tick without switching render paths. Cuts and stale results invalidate even in-flight snapshots. During rapid pans the GPU takes over until the camera stops or moves slowly enough to keep a volume valid. GPU scatter/integrate also resume on worker failure or `pass.paused = true`. `pass.stats.using_onnx` reports the last frame; `pipe.disable_neural_lighting()` unloads the pass and restores added stage bits. Custom fields exist only on the ONNX path. No shadow-map readback: surface shadows and GPU god rays remain, but near-volume shadowing and multiple scattering are approximate.
- `cargo run --release --example volumetrics` uses automatic NPU selection on presets 5 and 6. `cargo run --release --example garden -- --froxels auto --altitude 0` uses this same graph instead of scene-trained weather. For manual `extract` / `prepare`, pass the updated `pipe.settings` to both, as Garden does.
- `cargo run --release --example garden` and `--example terrain` try live balanced weather on NPU. If unavailable, keep native GPU rendering, not CPU inference. `--no-npu` disables automatic selection. Headless and benchmark runs do not auto-enable inference. The preset is applied only after a live prediction succeeds. On a live worker error, native lighting resumes. A paused camera still refreshes view-dependent fog.
- For the **animated river mist** run `cargo river` (alias for `cargo run --release -p vela-npu -- river`). This is Garden's separate scene-trained weather and transport demo, not the generic froxel pass. It starts at `--position -1 -36 --altitude 0` with wind, integrated light and ambient visibility at native resolution. Add `--render-height 900` for the faster 900p view, **Z** to compare native, **F** to toggle mist, **X** to change weather, **P** to freeze. `cargo river --target npu` requires an accelerator; `auto` permits CPU fallback.
- Interactive Garden with automatic weather or `--froxels` defaults to `--render-height auto`: GPU timings scale the 3D scene only. Use `--render-height native` or a fixed cap such as `--render-height 840` on both runs for fair timings. Without GPU timestamps auto stays native. Headless runs never auto-scale.
- `NeuralLighting.model: Option<Arc<[u8]>>`: FP16 NCHW `[1,18*D,H,W]` → `[1,4*D,H,W]`, `16 ≤ D ≤ 128`, ≤2,097,152 cells. Built-in analytic graph: `80×45×64`. Each field spans D near-to-far logarithmic depth planes.
- Input fields: cell optical depth; albedo RGB; emission per optical depth RGB; ambient RGB; local light RGB × phase; mean optical depth to lamps; directional RGB × phase × visibility; directional optical depth. Output: cumulative premultiplied in-scatter RGB and transmission (not opacity) at each slice's far edge.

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
- `prepare`/`render` return `RenderError::BakedLight(..)` (`NeedsHdr`, `Map`, `Geometry`, `Surfaces`, `Layers`, `Group`) rather than drawing invalid lighting.
- Levels of one mesh must be all-map or all-vertex (`None` = live light). `gpu::Renderer` and `Canvas` ignore baked light.
- **Virtual geometry:** build with `virtualized_lit` (baked `.vela` files include it) and attach normally. Per-vertex light pages load/evict per group (`max_resident_bytes` counts `4 B * light_verts * active_planes + 12 B/cluster`; weight-0 layers still consume memory). Inspect `pipe.extractor.baked.paged_levels` and `pipe.baked.page_writes`. If the 12 B/cluster do not fit the device's buffer limit, frames go on with live light on objects drawn from pages, and `pipe.baked.pages_full` is `Some` with the error (report it once); baked light comes by itself once geometry is freed.
- **`AlphaMode::{Blend, Glass}`** (`hdr-transparency`) draw the source mesh with baked light (with or without `ssr`), no screen AO/contact shadows, and keep the full mesh + light resident.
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
- **Optional resolve-wide hooks** in the same source (not gated by mesh `App(id)`): `#define VELA_APP_INDIRECT` with `vec3 app_indirect(Surface s, vec3 bent, vec3 hemi)` transforms diffuse environment light before AO and baked sky replacement. `#define VELA_APP_CLOUD_LIGHT` with `vec2 app_cloud_light(vec2 p, float bias)` returns cloud density including bias and light in 0..1 in place of sunset noise (`sunset-clouds`). See `examples/shared/outdoor_fields.glsl`. No extra bindings. A surface shader can force a visibility resolve instead of compute in Hybrid; compare `vis-prepass` as a control.
- **Native runtime:** `cargo npu devices` lists local endpoints without downloading. Examples prefer `ORT_DYLIB_PATH`, a bundled library or the verified cache. On a cache miss, automatic NPU demos under `cargo run` only fetch the pinned Core ML runtime when an Apple Neural Engine is detected and the model is available. On other hosts supply a runtime with an appropriate provider. Explicit inference with CPU support (`cargo npu garden`, `--froxels cpu`) can also fetch the pinned Windows/Linux x64 or arm64 build. `CARGO_NET_OFFLINE=true` prohibits downloads. The engine never downloads. The launcher accepts `--offline`, `--runtime PATH` and `--timeout SECONDS` per discovery or model probe. For a trusted vendor EP use `--plugin NAME=PATH` (repeatable) on the launcher or directly on Garden, Terrain or Volumetrics. With a plugin, supply its compatible runtime via `ORT_DYLIB_PATH` or use the general verified archive where supported. `--ep` and `--option` configure accelerators, not `--target cpu`.
- **Offline fields**: existing `.field` maps work without ORT. Canopy requires the matching planting preset and covers the starting grove only. Cloud and canopy maps require `vis-prepass` or `hybrid`. Terrain visibility goes in material AO. Static fields cannot replace dynamic contact or sun shadows.
- **Weather** (native): `cargo npu garden --quality high --hz 24` or `cargo npu terrain`. Rust builds inputs from the example's geometry and bundled noise planes. A scene-trained ONNX model predicts world-space maps (256² × 4 or 512² × 10 mist levels). N compares stock; J light, K water, U snow/moss, F mist, Y crown shade; X changes live climate. `--baked` uses a portable `--weather FILE` instead of a `--weather-live REQUEST.json` worker. Keep inputs and requests with `--out DIR`; `--prepare-only` skips opening the scene. Only use trusted requests: they name native libraries. Pass renderer flags after `--`.
- **Live light transport:** `cargo npu garden --transport --target npu --quality high --hz 24` (or `cargo npu terrain --transport`). This needs a live view, not `--baked`. The worker gathers the first graph's volume without framebuffer readback. A second FP16 ONNX graph integrates the fog column above each surface to attenuate sunlight, computes lower/upper RGB irradiance, and integrates 32 samples into 16 prefixes of shadowed in-scatter and opacity along 128×32 or 256×64 directions. GPU resolve interpolates by normal, direction and hit distance. Surface shadows, local lights, base height fog and sky stay on GPU.
- **Garden shafts:** `--replace-shafts` trades the extra GPU shaft pass for transport's approximate canopy/cloud visibility, not moving CSM occluders. `7` toggles the GPU pass; `N` and `F` restore it when disabling transport or mist.
- **Garden ambient visibility:** `--transport --replace-gtao` uses three levels above ground at `--scale 2`. The graph combines static plant/rock footprints with live canopy gaps and fog transmission. It replaces GTAO and bent normals with scalar visibility inside the starting grove, not moving contact shadows. `4` compares with GTAO and `N` restores stock. For a large display add `--maximized --render-height 900` (Z toggles the 3D resolution cap, not the HUD); keep resolution fixed for accelerator comparisons.
- **Separate weather and camera rates:** `cargo river --field-hz 12 --hz 48` refreshes weather less frequently than lighting and mist (also available on Terrain). Between full updates, changing illumination (`--sun-move` on Garden) runs only the lighting/air graph. Moving the eye alone integrates only mist, transferring one layer. Static views skip intermediate work. Faster motion of clouds or crown shadows may need higher `--field-hz`. Omit the field rate for coupled updates.
- **Weather telemetry:** `ORT/NPU`, `ORT/GPU` or `ORT/CPU` is the selected endpoint (`LIGHT/…` for transport); Hz counts received updates and ms sums only their ORT calls. Neither proves hardware placement. Use a device profiler for that. A baked weather map and `--sci-lut` have no live predictions.
- **Low-light correction** (native): `cargo npu sci --model MODEL.onnx` accepts a static FP16 SCI illumination graph with `[1,3,180,320]` input and output. L toggles correction; `--sync` waits for the prediction instead of reprojecting.
- `examples/shared/weather/weather.glsl` uses the optional `VELA_APP_MATERIAL` (`Surface app_material(Surface s)` after mesh detail selection), `VELA_APP_SUN` (`float app_sun(Surface s)` multiplies sun visibility), and `VELA_APP_AIR` (`vec3 app_air(vec3 ray, float distance_to_hit, vec3 hdr)` after atmosphere, including sky, before debug views) defines.
- **Dielectrics only:** `App(id)` shares the metalness slot, so `Material::metalness` must be `0.0` (the function may write `s.base.w`). Without an installed shader, `App` draws as `Standard`.
- **One function per renderer:** branch on `id`; pass `None` to restore untouched pipelines. Precompile with `pipe.frame_pipelines(&scene).compile().await`.
- **Texture limit & zero-compiler builds:** 16 sampled textures hold all features together except `texture-buckets*` (up to 28 with `texture-buckets-4`; check `gpu::required_resources()`). For zero runtime compiler, run `SurfaceShader::compile` in `build.rs` with matching `vela-lighting` features and embed its public WGSL fields.


## Render Methods (`render-*`)

Switch opaque rendering architectures at compile time via additive Cargo features or at runtime per frame via `pipe.settings.render_method: RenderMethod` and `pipe.settings.render_config: RenderMethodConfig`. Read per-frame execution state from `pipe.renderer.render_stats: RenderMethodStats`.

| Variant | Feature | Mechanism & Defaults |
| --- | --- | --- |
| `RenderMethod::ForwardLdr` | base | Single-pass forward LDR (bypasses `STAGE_HDR`). |
| `RenderMethod::VisibilityPrepass` | base (default) | Reverse-Z visibility/surface prepass + fullscreen fragment resolve. |
| `RenderMethod::ForwardPlus` | `render-forward-plus` | Depth-only Z-prepass (`fragment: None` for solids) + Equal-Z clustered forward; `ForwardPlusConfig { depth_prepass: true, msaa_samples: 1 }` (`1` or `4`; masks GTAO/contact shadows). |
| `RenderMethod::DeferredTiled` | `render-deferred-tiled` | Single-pass `16x16` compute deferred shading with Harada 2.5D 32-bit depth-mask LDS light culling (skips 3D light grid); a tile in reach of more lights than its list holds evaluates all; `DeferredTiledConfig { use_25d_mask: true, max_tile_lights: 1024 }`. |
| `RenderMethod::VisTileCompute` | `render-vis-compute` | `8x8` tile classifier + indirect compute queues (`sky`, lean `fast` opaque, `full` PBR); `VisTileComputeConfig { coarse_sky_clouds: false, split_fast_opaque: true, ssr_roughness_cutoff: 0.65 }`. |
| `RenderMethod::CoarseVrs` | `render-vrs-coarse` | `8x8` adaptive software VRS with workgroup pixel compaction + bilateral reconstruction; `CoarseVrsConfig { normal_dot_threshold: 0.985, depth_rel_threshold: 0.015, roughness_min: 0.45, sky_coarse: true, checkerboard_temporal: false }`. |
| `RenderMethod::HybridRaster` | `render-sw-raster` | Watertight 24.8 fixed-point compute SW rasterizer for small opaque clusters + HW raster for large/cutout/whole meshes; `HybridRasterConfig { max_cluster_pixels: 64.0, max_tri_area_px: 16.0, enable_sw_path: true }`. |
| `RenderMethod::TrueVisibility` | `render-visibility-true` | 12 B/px triangle-ID visibility prepass + decoupled analytic barycentric decode (`eval_barycentrics_1rcp`); `TrueVisibilityConfig { analytic_derivatives: true }`. |
| `RenderMethod::Hybrid` | `render-hybrid` | Adaptive combination of HSR solid prepass, SW+HW micro-cluster raster (`min_sw_dag_tiles: 64`, `min_sw_flat_clusters: 256`, `sw_cluster_px: 96.0`), adaptive 2.5D/3D light culling (`tiled_light_cutoff: 64`), and bandwidth-aware direct/tile-compute/VRS resolve (`HybridQuality::{Exact, Balanced, Performance}`, default `Balanced`). `tuning: HybridTuning::Auto` keeps only the split prepass on a discrete GPU, where the compute paths were slower; `Tiled` and `Discrete` force a choice. |

- Helpers: `RenderMethod::all_available()`, `key()`, `label()`, `from_key(&str)`, `next()`, `prev()`.
- `pipe.renderer.prepare_method(method)` compiles the pipelines of a method before the switch, which otherwise stalls a frame.
- Desktop examples enable every method by default. Engine clients select individual `render-*` components; `render-hybrid` includes compute, tiled, VRS and software raster paths.
- Compute resolve methods fall back to `VisibilityPrepass` automatically while `baked-light` or `surface-shader` is active.
