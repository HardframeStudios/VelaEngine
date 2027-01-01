# Render a view

`App::step` never draws. A headless host can render to a GPU texture or use the CPU.

| Backend | Features | What it draws |
| --- | --- | --- |
| `software::Canvas` | `software` | `render_list` for sun and hemisphere lighting, `render_lit` for an optional shadow map. `write_ppm` saves the image. |
| `gpu::Renderer` | `gpu` | Forward shading, one directional shadow map. Add `clouds`, `pbr` for `with_materials`, `glsl` for `with_glsl`. |
| `lighting::LightingPipeline` | `gpu` plus `csm` or `hdr` | Configurable stages. Use `gpu,lighting` for cascades, clustered lights, AO and fog. Add `advanced-lighting` for `set_materials`, `post` for `enable_post`. |

Keep one renderer per view. Share GPU geometry via `let s = gpu::GpuScene::shared(&device); pipe.share_gpu_scene(s.clone());`. Keep `gpu::lock_scene` short. Material tables belong to each pipeline. `gpu::GpuRef<T>` is `Arc<T>` on native, `Rc<T>` on wasm32.

## Offscreen frame (native, `gpu`)

With `mut scene: Scene` and `cam: Object` carrying a camera:

```rust
use vela::gpu::{self, wgpu as w};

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
let mut renderer = gpu::Renderer::new(&device, format, 1024);
renderer.render(&queue, &mut scene, cam, &target)?;
```

Reuse the device, renderer and target. `render` updates transforms, extracts the camera view and submits. The primary directional light needs `cast_shadow` and a shadow size above 1 for forward shadows. For manual passes, `prepare(&queue, &list, light, shadow)?` precedes `draw_shadows(&mut encoder)` and `draw(&mut pass)`.

## Avoid first-use stalls

Native `LightingPipeline::new` builds the initial set in parallel; use `LightingPipeline::with_renderer` with `LitRenderer::deferred` to defer it. On wasm32 it already defers compilation. In an async browser function (`gpu,lighting` and `wasm-bindgen-futures`):

```rust
use vela::lighting::LightingPipeline;

let mut pipe = LightingPipeline::new(&device, &queue, format, w, h, 1024);
// Install scene contents, materials and settings before choosing the set.
pipe.frame_pipelines(&scene).compile().await;
pipe.render(&queue, &mut scene, cam, &target)?;
wasm_bindgen_futures::spawn_local(pipe.pipelines().compile_each());
```

- `frame_pipelines` looks at the **current** scene and settings. Repeat after adding a new kind of geometry, light, glass or cloud, or enabling post, before rendering the changed frame. `pipelines()` is the wider set. Disabling a stage does not remove its Cargo feature from compiled shaders.
- Include app-owned passes: `let mut set = pipe.frame_pipelines(&scene); set.append(hud.pipelines()); set.add(&water.pipeline); set.compile().await;`. Register HUD images first. `compile_each()` requests one at a time, `build()` waits synchronously, `pending()` counts missing pipelines.
- `vela::shader::gpu_bridge::LazyPipeline::new(&device, move |device| ...)` must create one equivalent pipeline on each invocation. Get bind group layouts from `ShaderContract`; dereferencing an unbuilt pipeline forces a build. `gpu_bridge::stalls()` counts such builds on this thread. `pipeline-cache` adds `gpu::PipelineLibrary`.

## Frame hooks and timings

- Use `pipe.render_with(&queue, &mut scene, cam, &target, |enc| { /* load target, draw HUD */ })?` to add a final pass to the same submission.
- For compute or HDR effects, `pipe.capture_view(&mut scene, cam, &target)?` then `pipe.render_captured_with_effects(&queue, &mut scene, cam, &target, (compute, effects), overlay)?`. Keep transforms unchanged between them. `compute(pipe, enc)` returns `Result<(), RenderError>` before geometry; `effects(pipe, list, enc)` draws into HDR. `render_captured_with` omits `effects`.
- For a secondary view, call `scene.update_world()` then `pipe.capture_extent_at(&scene, cam, world_mat4, [w, h])?` without moving the camera. `list.frustum_planes()` returns inward planes in left, right, bottom, top, far, near order.
- Measure `list.stats()`, `pipe.uploaded_bytes`, `renderer.buffer_stats()` and `pipe.extractor.telemetry.timings`. GPU timestamps may be unavailable or delayed. `total_ms()` prefers active scene time and falls back to the pass sum. `elapsed_ms` includes gaps, `frame_ms` extends through post, `post_ms` measures the post pass.
