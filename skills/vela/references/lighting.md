# Lighting: Sun, Fill, Local Lights, Area Lights, Local Shadows & HDR Cameras

Changing `CascadeConfig::shadow_layers` forces a page rebuild even with unchanged camera and caster revision.

Local shadow slots reuse culling only for unchanged, non-deforming caster tables. Driving `SceneLightingExtractor` yourself: after encoding call `confirm_shadows_rendered(generation)`; without it cascade pages and local slots are drawn again next frame. `LightingPipeline` does this for you. Resting movable casters are baked into a static page when it rebuilds; one that moves rebuilds only the pages holding it (`page_settled`, `mark_moved`), also after skipped captures or with several `RenderList`s. Reallocating the atlas invalidates depth. With two-phase occlusion and fog, refresh the sampled Hi-Z prefix after late draws; the same-camera coarse tail stays conservative.

Features: `lights` (base); `lighting` (`csm,shadow-cache,hdr,gtao,contact-shadows,clustered-lights,volumetric-fog`, no `gpu`); `area-lights`; `local-shadows`; `spot-cookies`; `parallax`; `ssr`; `height-fog`; `mip-blur`; `hdr-transparency`; `decals`; `gpu-crawlers`; `hdr-water`; `hdr-liquid`; `baked-light` ([below](#baked-light-baked-light)).

## Invariants & Formulas

- Only `LightingPipeline` shades clustered point/spot/area lights (`Canvas`/`gpu::Renderer` use 1 sun + summed hemispheres). `STAGE_ALL` leaves **fog & SSR OFF**; toggle bits with `settings.set_stage(bit, true)`.
- **SSR (`ssr`):** `SsrConfig { distance: 32., thickness: 0.25, max_roughness: 0.5, strength: 1., steps: 24 }` — honors roughness down to `0.005` (no `0.08` SSR cutoff, so mirrors/water work with low `max_roughness`). With `hdr-transparency` + `ssr`, `AlphaMode::{Blend, Glass}` surfaces also trace reflections against an automatic HDR snapshot.
- **HDR Blur Mips (`mip-blur`):** configure `pipe.settings.hdr.blur_mips = Some(HdrBlurMips::{Off, AfterOpaque, AfterEffects, Manual})` (calling `pipe.encode_hdr_blur_mips(enc)` mid-`effects` sets `mips_encoded` to skip redundant trailing dispatch). Linear HDR uses `mip_blur_linear_cs` (no alpha premul). Sample **`pipe.screen_views().hdr_blur_view`** (disjoint mips `1..N`) + `max_blur_lod()` while writing to `hdr_view` (mip 0) with zero wgpu subresource hazard.
- **Linear-HDR Effects (`gpu-crawlers`, `hdr-water`, `decals`, `hdr-liquid`):** inside `effects`, call `pipe.draw_crawlers_hdr(&crawler_pass, enc, count)` (`CrawlerHdrPass::{new, with_bead_count}`, `prepare_chunks` with `CrawlerChunkMeta` for severed halves/wounds, full visual knobs & `HdrExtraSpot`), `pipe.draw_water_hdr(...)` (`HdrWaterPass` + Gerstner waves + sliding bilinear ripples + `STAGE_HEIGHT_FOG` + 2-slot dual-camera cache), `pipe.draw_decals_hdr(&mut decals, enc, count)` (`decals`: reverse-Z back-face OBB projected decals with `vis_view` oct-normals, Group 0 lighting, `ColorWrites::COLOR`, 2-slot cache), and `pipe.draw_liquid_hdr(...)` (`hdr-liquid`: Group 0 lit screen-space liquid), **`CrawlerHdrPass`** (`gpu-crawlers`: fixed non-chunk `wetness` + procedural gore hooks `tear_flare`, `tear_jaggedness`, `core_bulge`, `wound_gash_depth`, `time`, and `CrawlerChunkMeta::wound_angle`), and **`HdrDecalsPass`** (`decals`: read-only `depth_view` early-Z + `scene_depth` projection, `DecalInstance::params = [age, stable_seed, drip_rate, kind]` with `.with_seed`/`.with_age`/`.with_drip_rate`/`.with_kind` for ring-buffer-stable splatters, gravity wall drips, spall, and scorch). Custom build-time GLSL effects can `#include "lit_group0.glsl"` using `vela_lighting::shader_include_dir()`, `lit_group0_defines()`, and `contracts::lit_group0_contract_with(name, LitGroup0Flags)` (available with zero `wgpu` via `shader-contracts`).
- **Spotlight cookies (`spot-cookies`):** `SpotLight::with_cookie_map(layer)` / `LocalLight::with_cookie_map(layer)` + `pipe.set_spot_cookies(Some(texture.view.clone()))` projects 2D-array masks into spotlight cones. The mip level follows from the plane of the surface under the pixel: give the texture mips, edges and reduced resolution keep the right one. `MAX_LOCAL_SHADOWS = 32` (`local_shadows.budget` defaults to **`8`**, with dual static/movable shadow caching, `shadow_layers` filtering, and volumetric occlusion); `lights_buffer` grows dynamically from `1024`; `max_lights_per_cell` defaults `128` (`1..=256`). Zero-intensity lights & zero-sun CSM/contact shadows are auto-bypassed.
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

## Baked Light (`baked-light`)

Light maps and light by vertex on opaque, cut out and transparent meshes, in place of the live diffuse light. Types and `.vela` V6: [assets.md](assets.md). Maps also need a texture feature (`texture-rgba16f`, `texture-bc6h`, ...). Demo: `cargo run --release --example baked_light`.

```rust
use vela::{asset::light::LightGroup, lighting::baked::{BakedGroup, BakedLight}};
let light = Arc::new(std::mem::take(&mut asset.light));
// A map per layer first. `layout` is one layer; the pipeline copies it into its array.
pipe.baked.load_map(&device, &queue, (&light, 1), layout, &mip_levels)?;
let groups = asset.attach_light(&mut scene, &light, &made.resolved, &made.plan)?; // after instantiate_with_lod_options
let groups = asset.attach_light(&mut scene, &light, &objects, &Default::default())?; // after instantiate
// By hand: a group object, then one surface per mesh level (finest first), or per instance and level.
let group = scene.add("hall").with(BakedGroup::new(&light, 1).context("no group 1")?).id();
scene.insert(wall, BakedLight::new(group, surface))?;
// Every frame if you like: a few words to the GPU. Other layers: `group.active = LightGroup::new(&[(2, 1.), (3, 0.)])?`.
scene.get_mut::<BakedGroup>(group).context("group")?.set_weight(1, 0.4);
```

- **Replaces, never doubles:** an active `SUN` layer takes the diffuse sun away (its glint and shadow stay), `SKY` the hemisphere/IBL diffuse, `LOCAL` only adds. **Layers of weight 0 replace too**: drop a layer from the group to get the live light back. A lamp in a `LOCAL` layer must not also be a live light near lit surfaces.
- `settings.baked: BakedLightSettings { reflection_dimming: 1., ambient_occlusion: 0. }`: environment reflections of `SKY` surfaces scale by `min(luma(baked) / luma(open sky), 1)`; screen GTAO on baked light is off because the bake holds it (the AO map of the material always counts).
- **`STAGE_GTAO` and `STAGE_CONTACT_SHADOWS` in a baked scene are your choice, the engine does not drop them:** a baked surface still reads both. GTAO dims its reflections (sky, `Environment`, SSR), the live sky wherever no `SKY` layer is active, every surface without baked light, and the baked light itself by `baked.ambient_occlusion`. Contact shadows cut the live sun, of which a `SUN` layer leaves the glint; without a sun the stage does not run. With all light baked, no live sun and reflections that may stay undimmed in corners, switch them off: `for stage in [STAGE_GTAO, STAGE_BENT_NORMAL, STAGE_CONTACT_SHADOWS] { pipe.settings.set_stage(stage, false); }` before `frame_pipelines`, which then leaves out theirs too. GTAO with default settings took 3.9 ms of 8.6 ms of GPU time at 1440x900 on an Apple M1, on a floor of a house with all light baked.
- `pipe.baked.options: BakedLightOptions { map_places: 5, spare_layers: 1 }`, read when the first map loads / the buffer grows. Cross-fade: load layer B, activate `(A, 1.), (B, 0.)`, move the weights, then drop A. Buffers, array, scene and geometry stay. A new map takes a free place, then the oldest no group used in the last frame, else `LightMapError::Full`. Maps of another size, format, mip count or encoding: `unload_maps()` first.
- `prepare`/`render` return `RenderError::BakedLight(..)` instead of drawing wrong light: `NeedsHdr` (`STAGE_HDR` + `settings.hdr.enabled` are required), `Map` (weight > 0, map not loaded), `Geometry` (stream of another vertex count, without the light of the clusters for a mesh drawn from pages, or no light UVs), `Surfaces`, `Layers`, `Group`.
- Levels of one mesh are all by map or all by vertex; `None` for a level = live light. `gpu::Renderer` and `Canvas` know no baked light.
- **Virtual geometry:** build it with `virtualized_lit` (a baked file has the light already), then attach light as to any mesh. Pages show the light of the source within the bound of their cut ([assets.md](assets.md)). The light by vertex of a group is loaded and dropped with the group: `max_resident_bytes` counts `4 bytes · light vertices · active planes` and 12 bytes per cluster. Layers of weight 0 take memory too. `pipe.extractor.baked.paged_levels` counts such meshes, `pipe.baked.page_writes` the groups that came or went without a rebuild. The first lit one packs the geometry pool anew, once.
- **`AlphaMode::{Blend, Glass}`** (`hdr-transparency`) draw the source mesh and take the same light, with `ssr` on or off, also when an opaque instance shares the mesh. They have no screen AO or contact shadows on lit surfaces, and the whole mesh with its light is resident.
- **Cost:** nothing until a lit surface is in view: same pipelines, targets and bind groups. Then one `R32Uint` target and, in the resolve, +2 textures, +1 storage buffer; transparent surfaces use a pipeline of their own, −1 texture, +1 storage buffer (`limits` in [embedding.md](embedding.md)). `pipe.baked.{visible, rebuilds, group_writes, planes.written_bytes}` tell what happened.
- `frame_pipelines(&scene)` asks for these pipelines **in place of** the ones for live light once the scene has a `BakedLight`; the rest come with `pipelines()`. Until those are built, a frame that sees no lit surface keeps drawing with the baked ones (same picture, `pipe.baked.visible` stays `true`).

## Offscreen Linear-HDR Camera (PiP Scopes / Monitors)

```rust
let mut scope = LightingPipeline::hdr_with_gpu_scene(&device, &queue, 512, 512, 1024, pipe.scene_gpu.clone());
// Exclude viewmodels via Camera.layers & Mesh.layers; install MaterialTable/IBL on `scope` if textured.
let hdr = scope.render_hdr(&queue, &mut scene, scope_cam, [512, 512])?; // HdrTarget { view, depth, extent, generation }
// Key lens bind group on `hdr.generation`; composite `hdr.view` in main `render_captured_with_effects` before post.
// Zero-latency bone-mounted PiP (no scene mutation / no shadow-cache epoch bump): scope.capture_extent_at(&scene, scope_cam, world_mat4, [512, 512])?;
// Also: render_hdr_with, capture_extent, render_captured_hdr[_with_effects], prepare_hdr_target, hdr_target().
```

## Surface Shader (`surface-shader`)

One GLSL function of the application changes an opaque surface before the BRDF. Try maps first: whatever does not depend on the eye (wear, dirt, grain, stains) is a base, ORM or normal map and costs nothing here. This is for what a map cannot hold, e.g. pile that is light along its lean and dark against it. Demo: `cargo run --release --example surface_shader`.

```rust
use vela::lighting::{gpu_surface::SurfaceInputs, surface_shader::SurfaceShader};
let shader = SurfaceShader::compile(include_str!("rug.glsl"))?; // feature `glsl`; 25..40 ms
pipe.renderer.set_surface_shader(Some((&shader, SurfaceInputs { params, maps, sampler })));
mesh.surface_detail = SurfaceDetail::App(0); // 0..=255, reaches the function as `id`
queue.write_buffer(&params, 0, bytes);       // new values any time; new inputs = set again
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

- **Where it runs:** the visibility resolve, whole and virtual meshes alike, with baked light and in SSR hits. Not in: transparent surfaces, frames without `STAGE_HDR`, shadows, GTAO, depth. No UVs, no derivatives (`textureLod` only).
- **Dielectrics only:** `App(id)` sits in the metalness slot, so `Material::metalness` must be 0; the function may set `s.base.w`. Without a shader `App` draws as `Standard`.
- **One function per renderer:** branch on `id`. `None` returns the untouched pipelines.
- **Cost:** 2 resolve pipelines (4 with `baked-light`), compiled when first used: `pipe.frame_pipelines(&scene).compile().await` before the frame. +1 texture, +1 sampler, +1 uniform buffer in the resolve: 16 of WebGPU's 16 textures with `baked-light` and every other feature, 7 of 8 storage buffers.
- **16 textures hold every feature together but `texture-buckets*`** (up to 28 with `texture-buckets-4`). `gpu::required_resources()` tells; a device that offers less refuses with `max_sampled_textures_per_shader_stage`.
- **Without a compiler in the program:** call `SurfaceShader::compile` in `build.rs` with the same `vela-lighting` features and store its public WGSL fields.
