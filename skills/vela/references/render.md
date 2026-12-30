# Renderers, Offscreen Frames & Hooks

Features: `software` (`Canvas`), `gpu` (`gpu::Renderer`), `gpu`+(`csm|hdr`) (`lighting::LightingPipeline`), `pipeline-cache` (`gpu::PipelineLibrary`).
`RenderError`: `View(ViewError) | Buffer(BufferTooLarge) | #[cfg(feature="gpu-skinning")] Animation(AnimationError) | #[cfg(feature="baked-light")] BakedLight(BakedLightError)`.

**Invariants:** Headless ≠ software (`App::step` never renders). Retain one renderer per view; share geometry with `let s = gpu::GpuScene::shared(&device); pipe.share_gpu_scene(s);` (keep `gpu::lock_scene` short). `LightingPipeline::set_materials` is **per-pipeline**. Do not mutate transforms between `capture_view` and `render_captured`. `gpu::GpuRef<T>` aliases `Arc<T>` on native and `Rc<T>` on wasm32.

| Need | Backend | Notes |
| --- | --- | --- |
| CPU reference | `software::Canvas` | Sun + hemisphere; `render_list`/`render_lit`/`render_volumetric`, `write_ppm` |
| Forward GPU / custom scene shader | `gpu::Renderer` | Sun + hemisphere, 1 shadow map, clouds, `with_materials`/`with_glsl` |
| Full lit + lamps + post | `lighting::LightingPipeline` | CSM, area lights, local shadows, AO, fog, glass, TAA (`devtools,lighting,taa`) |
| Custom passes / standalone `wgpu` | `render_captured_with_effects` | `ScreenTargets`, vis-buffer GLSL, standalone helpers (`embedding.md`) |

## Offscreen GPU Frame (Native)

```rust
use vela::gpu::{self, wgpu as w};
// `gpu::block_on` is #[cfg(not(target_arch = "wasm32"))].
let instance = w::Instance::new(gpu::instance_descriptor());
let adapter = gpu::block_on(instance.request_adapter(&Default::default()))?;
let (device, queue) = gpu::block_on(gpu::request_device(&adapter))?;
let format = w::TextureFormat::Rgba8UnormSrgb;
let output = device.create_texture(&w::TextureDescriptor {
    label: Some("offscreen"), size: w::Extent3d { width: 640, height: 360, depth_or_array_layers: 1 },
    format, mip_level_count: 1, sample_count: 1, dimension: w::TextureDimension::D2,
    usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC, view_formats: &[],
});
let target = output.create_view(&Default::default());
// Forward: let mut r = gpu::Renderer::new(&device, format, 1024); r.render(&queue, &mut scene, cam, &target)?;
// Full lit: let mut p = LightingPipeline::new(&device, &queue, format, 640, 360, 1024); p.render(&queue, &mut scene, cam, &target)?;
// With `pipeline-cache`: gpu::PipelineLibrary::new(&device).scope(|| { /* create pipelines */ });
```

## First Frame in a Browser (Deferred Pipeline Compilation)

A browser compiles pipelines on the draw thread. On wasm32, `LightingPipeline::new` builds none upfront; each compiles on first use (stalling the frame) unless precompiled:

```rust
let mut pipe = LightingPipeline::new(&device, &queue, format, w, h, 1024);
// Apply settings, `set_materials`, and `enable_post` first — they decide what the frame needs.
pipe.frame_pipelines(&scene).compile().await; // compile required set while assets load
pipe.render(&queue, &mut scene, cam, &target)?;
wasm_bindgen_futures::spawn_local(pipe.pipelines().compile_each()); // warm the rest one per tick
```

- `PipelineSet`: `compile()` builds all at once (shortest total time), `compile_each()` builds one at a time (keeps frame pacing), `build()` waits synchronously, `pending()` counts remaining pipelines. `vela::shader::gpu_bridge::stalls()` counts mid-frame stalls. Skipping `pipelines()` causes a hitch on the first switch of HDR, AA, or blending.
- `frame_pipelines(&scene)` covers lighting, post, glass (`Dielectric`, panorama, caustics), and clouds (`SphereCloud`) present in **that** scene + settings: call it again before adding the first lens, cloud, light, cluster mesh, DAG, or `BakedLight`, or enabling post.
- **Compile cost follows Cargo features, not runtime settings:** `csm`, `clustered-lights`, `height-fog`, and `volumetric-fog` compile into lit shaders even with their stages disabled. A scene using only baked light builds faster without them.
- Append app-owned pipelines before compiling: `let mut set = pipe.frame_pipelines(&scene); set.append(hud.pipelines()); set.append(particle_pipeline.pipelines()); set.add(&water.pipeline); set.compile().await;`. Register HUD images before `hud.pipelines()`.
- `gpu::Renderer` (forward) always compiles eagerly at construction.
- On native, `LightingPipeline::new` compiles in parallel on worker threads; opt out with `LightingPipeline::with_renderer(vela::lighting::gpu::LitRenderer::deferred(&device, &queue, format, w, h, shadow_size), scene_gpu)`.
- Custom pipelines (`vela::shader::gpu_bridge`, requires `gpu`): `LazyPipeline::new(&device, move |device| device.create_render_pipeline(..))` (`slow` runs on a dedicated thread) derefs to the pipeline. The closure must create **one** identical pipeline on every call (browsers run it twice); `.ahead()` builds immediately except in browsers. Take bind group layouts from `ShaderContract`, not `get_bind_group_layout` (which forces eager compilation).

## Hooks & Telemetry

- **Post-tonemap overlay (HUD):** `pipe.render_with(&queue, &mut scene, cam, &target, |enc: &mut w::CommandEncoder| { /* Load target */ })?;`
- **Compute + HDR effects:** `pipe.capture_view(&mut scene, cam, &target)?;` then `pipe.render_captured_with(&queue, &mut scene, cam, &target, compute, overlay)?` or `render_captured_with_effects(..., (compute, effects), overlay)?` (`compute: |pipe, enc| -> Result<(), RenderError>` before geometry; `effects: |pipe, list, enc|` after transparents, before post).
- **Low-level forward:** `renderer.prepare(&queue, &list, light, shadow)?` → `draw_shadows(&mut enc)` → `draw(&mut pass)` or `draw_opaque` + `draw_blended` (`draw_blended` requires `pbr`).
- **Frustum helper:** `vela::view::frustum_planes(clip)` (also in `prelude`), `normalized_frustum_planes(clip)`, or `list.frustum_planes()` extract 6 reverse-Z Gribb-Hartmann inward-facing planes in order **`[left, right, bottom, top, far, near]`** (`z >= 0` is far, `w - z >= 0` is near). Use `list.extract_at(&scene, cam, world_affine, w, h)` / `pipe.capture_extent_at(&scene, cam, world_mat4, [w, h])` for secondary/PiP viewpoints without bumping `scene.graph.epoch`.
- **Cutouts (`AlphaMode::Mask`)** prevent tile GPUs from skipping hidden pixels: prefer geometry where holes are few and large.
- **`settings.split_cutouts` (default `false`):** splits solid and cutout prepasses (faster on tile GPUs with heavy overdraw, but edge pixels may flicker — keep off for pixel-exact comparisons on Metal). `split_shadow_cutouts` (default `true`) splits shadow passes without that flicker.
- **Measure:** `list.stats()`, `pipe.uploaded_bytes`, `pipe.extractor.telemetry`, `renderer.buffer_stats()`, `pipe.extractor.telemetry.timings` (`PassTimings`, 4-slot non-blocking ring with TBDR overlap clamping on `post_ms`/`composite_ms`: `total_ms()`, `active_ms`, `elapsed_ms`, `frame_ms`, `local_shadows_ms`, `mip_blur_ms`, `optics_ms`, `post_ms`, `extent`, `reallocated`).

## Forward Renderer Hooks, Shadow Cache & Forward AO

- **Primary directional light:** `gpu::Renderer::render` selects the first **visible** `DirectionalLight` in ascending slot order (`DirectionalLight::primary_from_scene`). Toggle visibility via `Scene::set_visible` rather than zeroing intensity to switch active shadow sources.
- **Forward pass hooks & depth-equal pipelines:**
  - `renderer.render_with_opaque_hook(&queue, &mut scene, cam, &target, |pass, ctx: &OpaqueHookContext| ...)` runs inside the main pass right after `draw_opaque` and before clouds/`draw_blended`; `ctx` exposes `uniform`, `group`, `shadow_map`, `shadow_sampler`, `color`, `scene_gpu`, `list`, `light`, `target_size`.
  - `renderer.render_with_post_opaque_hook(&queue, &mut scene, cam, &target, |encoder, ctx: &PostOpaqueHookContext| ...)` runs after the opaque pass closes with read-only `ctx.depth` and `ctx.target` before clouds/`draw_blended`.
  - `renderer.depth_view() -> Option<&w::TextureView>` returns the retained reverse-Z depth view.
  - `ScenePipelineSpec::{depth_compare: Option<w::CompareFunction>, depth_write: Option<bool>}` supports `CompareFunction::Equal` / `depth_write: Some(false)` for depth-equal overlays.
- **Forward shadow-map cache (`ForwardShadowCache`):** `renderer.set_shadow_cache(true)` reuses the shadow map on camera-only flythroughs, skipping caster extraction, upload, and `draw_shadows`.
  - Auto-invalidates on caster moves (`InstanceTable::caster_version`), mesh/instance/material edits, light VP changes, or explicit `set_shadow_caster_revision(rev)` / `invalidate_shadow_cache()`. Manual path: `prepare_with_cached_shadow(&queue, &list, light, shadow_vp, texel_per_w)?`.
- **Light-space shadow filtering:** `ShadowExtractOptions { texel_size, min_texel_radius, layers }` with `RenderList::extract_casters_from_table_with` or `renderer.set_shadow_extract(opts)` selects coarser LODs / skips sub-texel casters independently of camera culling.
- **Forward AO (`forward-ao`):** `renderer.set_forward_ao(Some(gpu::forward_ao::ForwardAoOptions::default()))` runs a depth-only orthographic/perspective AO + directional contact-shadow pass after opaque geometry (zero cost when `None`).
