# Renderers, Offscreen Frames & Hooks

Features: `software` (`Canvas`), `gpu` (`gpu::Renderer`), `gpu`+(`csm|hdr`) (`lighting::LightingPipeline`), `pipeline-cache` (`gpu::PipelineLibrary`).
`RenderError`: `View(ViewError) | Buffer(BufferTooLarge) | #[cfg(feature="gpu-skinning")] Animation(AnimationError) | #[cfg(feature="baked-light")] BakedLight(BakedLightError)`.

**Invariants:** Headless ≠ software (`App::step` never renders). Retain one renderer per view; share geometry with `let s = gpu::GpuScene::shared(&device); pipe.share_gpu_scene(s);` (keep `gpu::lock_scene` short; editing a shared scene between `prepare` and `encode` of two `LightingPipeline` cameras pins each camera's instance buffer automatically without overwriting the other; submit command encoders of a shared `GpuScene` in `encode` order). `LightingPipeline::set_materials` is **per-pipeline**. Do not mutate transforms between `capture_view` and `render_captured`. `gpu::GpuRef<T>` / `GpuWeak<T>` alias `Arc<T>` / `Weak<T>` on native and `Rc<T>` / `Weak<T>` on wasm32.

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
let adapter = gpu::block_on(gpu::request_adapter(&instance, &Default::default()))?; // passes over cards Vela cannot draw with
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

Debug builds on Vulkan start faster with `WGPU_DEBUG=0` (`gpu::instance_flags` reads it). The price: no object names in RenderDoc, no messages from the Vulkan validation layer.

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
- `frame_pipelines(&scene)` covers lighting, post, glass (`Dielectric`, panorama, caustics), and clouds (`SphereCloud`) present in **that** scene + settings: call it again before adding the first lens, cloud, light, cluster mesh, DAG, or `BakedLight`, or enabling post. Use `pipelines_for(FrameNeeds { .. })` to start compiling before the scene is loaded (`frame_needs(&scene)` prints the exact flags for a loaded scene).
- **Compile cost follows Cargo features, not runtime settings:** `csm`, `clustered-lights`, `height-fog`, and `volumetric-fog` compile into lit shaders even with their stages disabled. A scene using only baked light builds faster without them.
- Append app-owned pipelines before compiling: `let mut set = pipe.frame_pipelines(&scene); set.append(hud.pipelines()); set.append(particle_pipeline.pipelines()); set.add(&water.pipeline); set.compile().await;`. Register HUD images before `hud.pipelines()`.
- `gpu::Renderer` (forward) always compiles eagerly at construction.
- On native, `LightingPipeline::new` compiles in parallel on worker threads; opt out with `LightingPipeline::with_renderer(vela::lighting::gpu::LitRenderer::deferred(&device, &queue, format, w, h, shadow_size), scene_gpu)`.
- Custom pipelines (`vela::shader::gpu_bridge`, requires `gpu`): `LazyPipeline::new(&device, move |device| device.create_render_pipeline(..))` (`slow` runs on a dedicated thread) derefs to the pipeline. The closure must create **one** identical pipeline on every call (browsers run it twice); `.ahead()` builds immediately except in browsers. Take bind group layouts from `ShaderContract`, not `get_bind_group_layout` (which forces eager compilation).

## Hooks & Telemetry

- **Post-tonemap overlay (HUD):** `pipe.render_with(&queue, &mut scene, cam, &target, |enc: &mut w::CommandEncoder| { /* Load target */ })?;`
- **Compute + HDR effects:** `pipe.capture_view(&mut scene, cam, &target)?;` then `pipe.render_captured_with(&queue, &mut scene, cam, &target, compute, overlay)?` or `render_captured_with_effects(..., (compute, effects), overlay)?` (`compute: |pipe, enc| -> Result<(), RenderError>` before geometry; `effects: |pipe, list, enc|` after transparents, before post).
- **Shadow bias:** `Renderer::shadow_bias` and `software::ShadowMap::bias` are steps of depth under a parallel light. Under a light with perspective they count texels of the map: the default `view::SHADOW_BIAS` is half a texel at any distance, twice the value a whole one. A `with_glsl` shader with its own shadow lookup adds `frame.sun.w * 0.5 / q.w`.
- **Low-level forward:** `renderer.prepare(&queue, &list, light, shadow)?` → `draw_shadows(&mut enc)` → `draw(&mut pass)` or `draw_opaque` + `draw_blended` (`draw_blended` requires `pbr`).
- **Frustum helper:** `vela::view::frustum_planes(clip)` (also in `prelude`), `normalized_frustum_planes(clip)`, or `list.frustum_planes()` extract 6 reverse-Z Gribb-Hartmann inward-facing planes in order **`[left, right, bottom, top, far, near]`** (`z >= 0` is far, `w - z >= 0` is near). Use `list.extract_at(&scene, cam, world_affine, w, h)` / `pipe.capture_extent_at(&scene, cam, world_mat4, [w, h])` for secondary/PiP viewpoints without bumping `scene.graph.epoch`.
- **Cutouts (`AlphaMode::Mask`)** prevent tile GPUs from skipping hidden pixels: prefer geometry where holes are few and large.
- **`settings.split_cutouts` (default `false`):** splits solid and cutout prepasses (faster on tile GPUs with heavy overdraw, but edge pixels may flicker — keep off for pixel-exact comparisons on Metal). `split_shadow_cutouts` (default `true`) splits shadow passes without that flicker.
- **Measure:** `list.stats()`, `pipe.uploaded_bytes`, `pipe.extractor.telemetry`, `renderer.buffer_stats()`, `pipe.refused_meshes` (geometries skipped after hitting a device buffer limit; call `take_new()` to report each once; retried automatically once pool room increases), `pipe.extractor.telemetry.timings` (`PassTimings`, 4-slot non-blocking ring with TBDR overlap clamping on `post_ms`/`composite_ms`: `total_ms()`, `active_ms`, `elapsed_ms`, `frame_ms`, `local_shadows_ms`, `mip_blur_ms`, `optics_ms`, `post_ms`, `extent`, `reallocated`).

## Forward Pass Hooks, Shadow Caching & Contact AO (`gpu::Renderer`)

- **Opaque-to-blended hook:** `renderer.render_with_opaque_hook(&queue, &mut scene, cam, &target, |r, encoder, target, depth| ...)` stores opaque depth before invoking the hook and opens a second pass only if clouds or blended draws exist. Forward AO runs after the hook. For a view with `base_mip_level > 0` use `render_mip` / `render_mip_with_opaque_hook` and pass the level.
- Use `gpu::ScenePipelineSpec::opaque(format, textured)` or `::blended(format, textured, blend)`. Both set `depth_compare` to `Greater`. With `depth_write: None`, only unblended passes write depth. The public helpers are `gpu::renderer::{begin_pass, pipeline}`.
- **`Equal` depth test & shared Group 0 layout:** reuse `&r.group` and `&r.scene_gpu` via `gpu::begin_load_pass(encoder, target, depth, true)` and `ScenePipelineSpec::blended(format, textured, blend).with_layout(&gpu::scene_pipeline_layout(&device)).with_depth_compare(w::CompareFunction::Equal)` (`depth_write`, `scene_frame_layout`).
- **Shadow-map cache:** `renderer.enable_shadow_cache(ShadowCache::new())` (optional `.with_fixed_light_vp(vp)`) reuses the shadow map on camera-only flythroughs when scene casters, `caster_revision`, and light frustum match (skips caster extraction, upload, and `draw_shadows`); call `renderer.bump_shadow_caster_revision()` or `invalidate_shadow_cache()` on door/cut/custom caster edits.
- **Orthographic/perspective contact AO (`forward-ao`):** `renderer.set_forward_ao(Some(ForwardAoOptions::default()))` (`{ radius: 0.35, strength: 0.65, bias: 0.015, contact_distance: 0.5, directions: 6, steps: 2 }`) reconstructs view normals from the two nearest depth neighbors (no G-buffer) and multiplies linearly into `target` before blended draws (`None` = zero-cost single pass).
