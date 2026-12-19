# Offscreen GPU rendering, overlays & readback

A `LightingPipeline` renders to a `wgpu::TextureView`. Only target acquisition and presentation need a window. `App::step` advances the model; `Inspector` captures state; neither reads pixels. Use the same scene, settings, draw function and overlay for offscreen and surface views of the same format.

## Draw a complete frame

1. Create the [offscreen texture](render.md) and [lit scene](lighting.md). Keep the `output` texture, not only its view. For a screenshot use a single-sample `Rgba8UnormSrgb` output with `RENDER_ATTACHMENT | COPY_SRC`.
2. Install [PBR maps](materials.md) or [environment](environment.md) before extraction. Apply component edits and UI input. For temporal effects set `pipe.post_delta_seconds` and advance a fixed number of **draws** after the scene is ready. Bound the wait separately from the draw count.
3. Use this **instead of** `pipe.render` to draw a [HUD](hud.md) over the resolved image. `w` is `vela::gpu::wgpu`.

```rust
// Once, retained across frames:
let mut hud = vela::hud::Hud::with_depth_format(&device, format, None);
let mut inspector = vela::devtools::Inspector::new(2);

// Per frame:
hud.begin(width, height);
hud.text([12., 12.], 2., [255; 4], "LIVE");
let overlay = |encoder: &mut w::CommandEncoder| {
    let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
        color_attachments: &[Some(w::RenderPassColorAttachment {
            view: &target, depth_slice: None, resolve_target: None,
            ops: w::Operations { load: w::LoadOp::Load, store: w::StoreOp::Store },
        })],
        ..Default::default()
    });
    hud.draw_without_depth(&device, &queue, &mut pass);
};
pipe.render_with(&queue, &mut scene, camera, &target, overlay)?;
let snapshot = inspector.probe.capture_scene(&scene, Time::default(), camera, &pipe.list)?;
inspector.recorder.publish(snapshot, false);
```

Use the matching simulation `Time` instead of the zero-time snapshot for a running scene. For interactive inspection see [DevTools](devtools.md). `render_with` submits after the closure returns. `Load` preserves the scene. Don't clear the final target, attach the scene depth, or submit the borrowed encoder yourself.

**“FnOnce is not general enough”** when storing a closure in a generic wrapper: annotate the encoder **where the closure is created**, as above. The wrapper can require `F: for<'a> FnOnce(&'a mut w::CommandEncoder)`. Do not tie the temporary encoder borrow to the lifetime of the host or HUD.

## Read the final color, not a depth or HDR intermediate

`examples/atom_sim/readback.rs::save` is a blocking **example function** for an RGBA8 sRGB texture → PPM. It uses a second encoder after submission. For other encoders or formats:

1. Compute `row = width * 4` for RGBA8/BGRA8, `stride = row.next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT)`. Allocate a `COPY_DST | MAP_READ` buffer of `u64::from(stride) * u64::from(height)` bytes. Width 641 tests padding (2564 → 2816 bytes).
2. After the overlay pass ends, `copy_texture_to_buffer` with `bytes_per_row: Some(stride)` and the original texture extent. Submit before requesting `map_async`. Drive `device.poll` on native and check both poll and mapping results. Don't block the interactive frame loop on every draw.
3. Walk `mapped.chunks_exact(stride as usize)`, keep the first `row` bytes per row. Swap R/B for BGRA only. sRGB output bytes already carry the transfer function. Drop the mapped view before `unmap`. Reuse staging storage only after unmapping.
4. For a surface, confirm `COPY_SRC` support and configuration before copying; copy before presenting. Otherwise render into a readable offscreen texture and composite it to the surface. A successful offscreen readback does not prove [desktop presentation](desktop.md).

Check a known foreground pixel, an empty pixel and a HUD glyph. Change one light, rerender, and compare only the affected region with fixed exposure and history. For orientation and channel errors see [visual checks](coordinates.md). For input verification see [editor interaction](editors.md).
