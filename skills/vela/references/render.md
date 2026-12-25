# Renderers, Offscreen Frames & Hooks

Features: `software` (`Canvas`), `gpu` (`gpu::Renderer`), `gpu`+(`csm|hdr`) (`lighting::LightingPipeline`).
`RenderError`: `View(ViewError) | Buffer(BufferTooLarge) | #[cfg(feature="gpu-skinning")] Animation(AnimationError)`.
**Invariants:** Headless ≠ software (`App::step` never renders). Retain one renderer per view; share geometry with `let s = gpu::GpuScene::shared(&device); pipe.share_gpu_scene(s);` (keep `gpu::lock_scene` short). `LightingPipeline::set_materials` is **per-pipeline**. Never mutate transforms between `capture_view` and `render_captured`.

| Need | Backend | Notes |
| --- | --- | --- |
| CPU reference | `software::Canvas` | Sun + hemisphere; `render_list`/`render_lit`/`render_volumetric`, `write_ppm` |
| Forward GPU / custom scene shader | `gpu::Renderer` | Sun + hemisphere, 1 shadow map, clouds, `with_materials`/`with_glsl` |
| Full lit + lamps + post | `lighting::LightingPipeline` | CSM, area lights, local shadows, AO, fog, glass, TAA (`devtools,lighting,taa`) |
| Custom passes / standalone `wgpu` | [embedding.md](embedding.md) | `render_captured_with_effects`, `ScreenTargets`, vis-buffer GLSL, standalone helpers |

## Offscreen GPU Frame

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
// Forward: let mut r = gpu::Renderer::new(&device, format, 1024); r.render(&queue, &mut scene, cam, &target)?;
// Full lit: let mut p = LightingPipeline::new(&device, &queue, format, 640, 360, 1024); p.render(&queue, &mut scene, cam, &target)?;
```

## First Frame in a Browser

A browser compiles `create_render_pipeline` on the thread that draws, one after another: 10 ms to 2 s each. There `LightingPipeline::new` builds none; each is built at its first use unless compiled before.

```rust
let mut pipe = LightingPipeline::new(&device, &queue, format, w, h, 1024);
// Settings, `set_materials`, `enable_post` first: they decide what the frame needs.
pipe.frame_pipelines(&scene).compile().await; // together; starts at the call, so load assets meanwhile
pipe.render(&queue, &mut scene, cam, &target)?;
wasm_bindgen_futures::spawn_local(pipe.pipelines().compile_each()); // the rest, one at a time
```

- `PipelineSet`: `compile()` all at once (shortest, frames stutter), `compile_each()` one at a time (frames keep pace), `build()` waits here, `pending()` counts. `vela::shader::gpu_bridge::stalls()` counts the pipelines this thread had to build in the middle of a frame. Skip `pipelines()` and the first switch of HDR, edge AA or blending stops the picture for up to 2 s.
- `frame_pipelines(&scene)` covers lighting, the post chain, glass (`Dielectric`, panorama, caustics) and clouds (`SphereCloud`) of **this** scene and these settings: ask again before adding the first lens, cloud, sun, lamp, cluster mesh, cluster tree or `BakedLight`, or enabling post. What the scene lacks is left out, so ask with a scene that has one of each kind the first frame will show.
- **Compile time follows the Cargo features, not the settings:** `csm`, `clustered-lights`, `height-fog`, `volumetric-fog` each put their code into every lit shader, also with the stage off. A scene that lives on baked light builds without them (68 KB of WGSL instead of 154 KB in the resolve).
- What the application owns it adds itself: `let mut set = pipe.frame_pipelines(&scene); set.append(hud.pipelines()); set.append(particle_pipeline.pipelines()); set.add(&water.pipeline); set.compile().await;`. Register HUD images before `hud.pipelines()`, or their pipelines are missing.
- Still built where it is made: `gpu::Renderer` (forward).
- Natively `new` builds everything on threads. Opt out: `LightingPipeline::with_renderer(LitRenderer::deferred(..), scene_gpu)`.
- Own pipelines: `LazyPipeline::new(&device, move |device| device.create_render_pipeline(..))` (`vela::shader::gpu_bridge`; `slow` for a thread of its own) derefs to the pipeline. The closure creates **exactly one** pipeline, the same each call: in a browser it runs twice. `.ahead()` builds it now, except in a browser. Take bind group layouts from the shader contract, never from `get_bind_group_layout`: that builds the pipeline.

## Hooks & Telemetry

- **Post-tonemap overlay (HUD):** `pipe.render_with(&queue, &mut scene, cam, &target, |enc: &mut w::CommandEncoder| { /* Load target */ })?;`
- **Compute + HDR effects:** `pipe.capture_view(&mut scene, cam, &target)?;` then `pipe.render_captured_with(&queue, &mut scene, cam, &target, compute, overlay)?` or `render_captured_with_effects(..., (compute, effects), overlay)?` (`compute: |pipe, enc| -> Result<(), RenderError>` before geometry; `effects: |pipe, list, enc|` after transparents, before post — see [embedding.md](embedding.md)).
- **Low-level forward:** `renderer.prepare(&queue, &list, light, shadow)?` → `draw_shadows(&mut enc)` → `draw(&mut pass)` / `draw_opaque`+`draw_blended`.
- **Frustum helper:** `vela::view::frustum_planes(clip)` (also in `prelude`) & `normalized_frustum_planes(clip)` or `list.frustum_planes()` extract 6 reverse-Z Gribb-Hartmann inward-facing planes in exact order **`[left, right, bottom, top, far, near]`** (`z >= 0` is far, `w - z >= 0` is near). Use `list.extract_at(&scene, cam, world_affine, w, h)` / `pipe.capture_extent_at(&scene, cam, world_mat4, [w, h])` for secondary/PiP viewpoints without bumping `scene.graph.epoch`.
- **Solid and cut-out surfaces:** a fragment shader with `discard` takes hidden surface removal from an Apple GPU, which then shades every layer of a pixel. Shadows therefore draw solid casters first, with no fragment shader, then `AlphaMode::Mask` and what fades between levels of detail (`settings.split_shadow_cutouts`, on by default). The picture is exact, to a level of 255 in one pixel. Where shadows are drawn anew each frame, the shadow pass of `garden` got 9-11 % and that of `terrain` 20-35 % shorter on an M1, the frame 1.5-3 %; with the shadow cache at rest nothing changes. Whole meshes cast shadows with the masked pipeline as soon as one material of the table is not opaque; clusters are told apart one by one. Prefer geometry to a mask where the holes are few and large.
- **`settings.split_cutouts` (off by default)** does the same for the prepass, with a shader that cannot discard. Turn it on for a scene with much hidden geometry on Apple GPUs, after a look at its picture there: a furnished floor went from 4.7-4.8 to 3.9-4.0 ms a frame (median) in Chrome on an M1, its prepass from 1.3 to 0.7 ms, and `garden` and `terrain` with both settings on took 8 % and 6 % less GPU time. The price: face normals come from screen derivatives, and on Apple GPUs those come out otherwise in some pixels without `discard`, not the same ones each frame. Against the exact picture on an M1, a still camera, share of the pixels:

  | | differ | by more than 2 levels of 255 | most levels | change from frame to frame |
  |---|---|---|---|---|
  | `garden`, 1280x720 | 0.4-1.0 % | up to 0.27 % | 69 | 0.05-0.13 % |
  | `terrain`, 1280x720 | 1.9-4.7 % | up to 0.19 % | 137 | 0.35-0.91 % |
  | furnished floor, 1440x900, TAA | 0.07-0.35 % | up to 0.002 % | 26 | 0.005-0.04 % without TAA |

  The exact picture does not change from frame to frame, but for TAA. On lavapipe and an NVIDIA GPU both ways gave the same picture to the bit. No test looks at uneven surfaces drawn this way on Metal: `tests/gpu/coverage.rs` has flat panels, whose picture is exact there too. In tests that compare pictures of other scenes leave it off on Metal.
- **In a browser** a scene with cutouts starts with their shaders alone: `frame_pipelines` leaves the solid ones out, the first frame has them compiled beside the frames, and `pipe.splits_cutouts` and `pipe.splits_shadow_cutouts` turn true once they are there.
- **Measure:** `list.stats()`, `pipe.uploaded_bytes`, `pipe.extractor.telemetry`, `renderer.buffer_stats()`, `pipe.extractor.telemetry.timings` (`PassTimings`, 4-slot non-blocking ring with TBDR overlap clamping on `post_ms`/`composite_ms`: `total_ms()`, `active_ms`, `elapsed_ms`, `frame_ms`, `local_shadows_ms`, `mip_blur_ms`, `optics_ms`, `post_ms`, `extent`, `reallocated`). Readback → [capture.md](capture.md); window → [desktop.md](desktop.md).
