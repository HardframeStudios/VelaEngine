# Which renderer owns the frame?

| Need | Backend | What it handles |
| --- | --- | --- |
| No adapter, CPU reference | `software::Canvas` (`software`) | CPU raster, sun + hemisphere; explicit shadow/volumetric paths |
| Simple GPU scene, custom scene shader | `gpu::Renderer` (`gpu`) | Forward, sun + hemisphere, one shadow map, clouds, optional textures/PBR |
| Lamps, CSM, AO, fog, glass, post | `lighting::LightingPipeline` (`gpu` + `csm` or `hdr`) | Select individual stages or use defaults. For full lighting + TAA enable `devtools,lighting,taa`. |
| Existing renderer or custom vertex/pass layout | [Standalone wgpu](embedding.md) | You own draw order, shader inputs and attachments. Reuse Vela helpers independently. |

**Headless does not mean software.** To test a shader, submit a GPU draw offscreen. `App::step` does not render. Start from a [camera and mesh](scene.md); add a light or an unlit material. Retain a renderer per view; don't rebuild per frame.

## One offscreen GPU frame

For `LightingPipeline::render_with`, typed overlay closures, `Hud` + DevTools and padded readback, continue with [offscreen capture](capture.md).

Inside a fallible host (`pollster = "0.4"`), or replace this setup with a [window](desktop.md). Keep `format` equal to the actual output view format. Use sRGB for display unless encoding explicitly.

```rust
use vela::gpu::{self, wgpu as w};
let instance = w::Instance::new(gpu::instance_descriptor());
let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
let (device, queue) = pollster::block_on(gpu::request_device(&adapter))?;
let (width, height) = (640, 360);
let format = w::TextureFormat::Rgba8UnormSrgb;
let output = device.create_texture(&w::TextureDescriptor {
    label: Some("offscreen"),
    size: w::Extent3d { width, height, depth_or_array_layers: 1 },
    format, mip_level_count: 1, sample_count: 1, dimension: w::TextureDimension::D2,
    usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::COPY_SRC, view_formats: &[],
});
let target = output.create_view(&Default::default());
```

Choose **one**:

- Forward: `let mut renderer = gpu::Renderer::new(&device, format, 1024);` then each frame `renderer.render(&queue, &mut scene, camera, &target)?;`. The last constructor argument is shadow size (1 disables). For custom materials see [shaders](shaders.md). Example `examples/shader_lab`.
- Full: paste the [lit scene](lighting.md) here. Add [fog or contact](atmosphere.md), [materials](materials.md), [optics](optics.md) or [post](post.md) individually. `render` on either backend updates transforms, extracts, encodes and submits. Wait for completion or [read back](capture.md) before reporting results; a surface host presents after submission.
- CPU **instead of the GPU setup**: `let mut c = vela::software::Canvas::new(width, height)?; c.render(&mut scene, camera)?; c.write_ppm(out)?;` where `out: impl std::io::Write`. `pixels()` is top-down packed sRGB. Also `render_list(&list, Light::from_scene(&scene), scene.background)`, `render_lit` with `ShadowMap`, `render_volumetric` with scratch (`csm` or `hdr`).

## Where to insert custom work

- Overlay only: `pipe.render_with(&queue, &mut scene, camera, &target, |encoder| { /* Load target, draw HUD */ })?;` [HUD](hud.md) follows post, in the same submission.
- For [streaming](streaming.md) or [animation](animation.md) call `pipe.capture_view(&mut scene, camera, &target)?`, inspect the list, then **without editing transforms** `pipe.render_captured(&queue, &mut scene, camera, &target, overlay)?`. Don't call `render` and extract again.
- `render_captured_with(..., compute, overlay)` inserts `|pipe, encoder| -> Result<(), RenderError>` before geometry. `render_captured_with_effects(..., (compute, effects), overlay)` additionally calls `|pipe, list, encoder|` after transparents, before post (jittered list). See `examples/animation/live.rs`.
- Low-level forward: `renderer.prepare(&queue, &list, light, shadow)?` uploads. `draw_shadows(&mut encoder)`, then `draw(&mut pass)` or split `draw_opaque`/`draw_blended` (`pbr`). `gpu::begin_pass_fast` discards depth; don't use if a later pass reads it. Submit before preparing again.
- Share uploads on one device with `let shared = gpu::GpuScene::shared(&device);` and `renderer.share_gpu_scene(shared.clone()); pipe.share_gpu_scene(shared);`. Keep `gpu::lock_scene` scopes short; release before reentering a renderer.

## Measure first

Compare identical camera paths. Inspect `list.stats()`, `pipe.uploaded_bytes`, `pipe.extractor.telemetry`, `renderer.buffer_stats()` (`diagnostics`). GPU `timings` are asynchronous: `total_ms()`, `pass_sum_ms()` and per-pass fields may be `None`. CPU frame times → [core](core.md); capture → [DevTools](devtools.md). For GPU cost first isolate the expensive stage, then try fewer/smaller cascades, half-res AO, or `temporal-upscaling`/`dynamic-resolution`. For upload stalls check [residency](streaming.md), `pipeline-cache` and `prewarm(true)` for clouds.
