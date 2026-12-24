# Offscreen GPU Capture & `Inspector::readback`

Features: `devtools-capture` (`Inspector::readback` — pooled staging + BGRA unpack, ≤36 Mi px); `gpu` for manual staging.

## Invariants

- **Prefer `Inspector::readback(&device, &queue, &texture)`** over manual staging buffers whenever `devtools-capture` is enabled.
- **Overlay closure lifetime:** annotate `|encoder: &mut w::CommandEncoder|` explicitly to avoid `FnOnce` not-general-enough errors.
- **Clippy `as_chunks`:** use `mapped.chunks_exact(stride as usize)` for dynamic row strides, and `row.as_chunks::<4>().0` / `as_chunks_mut::<4>().0` for constant 4-byte pixel chunks.
- Offscreen readback does not validate desktop presentation ([desktop.md](desktop.md)).

## Preferred Readback (`devtools-capture`)

```rust
use vela::gpu::wgpu as w;
pipe.render_with(&queue, &mut scene, camera, &target, |encoder: &mut w::CommandEncoder| {
    // optional HUD/overlay with LoadOp::Load
})?;
let readback = inspector.readback(&device, &queue, &output)?; // Rgba8|Bgra8 Unorm|Srgb, COPY_SRC
let frame = readback()?;
// Zero-copy streaming PNG export from a reused RGB buffer (avoids copying RGB + PNG bytes):
// vela::devtools::readback::write_png_rgb(&mut file, width, height, &rgb)?;
```

## Manual Staging Readback (No `devtools-capture`)

```rust
let row = width * 4;
let stride = row.next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT);
// Allocate COPY_DST | MAP_READ buffer of u64::from(stride) * u64::from(height); copy_texture_to_buffer(bytes_per_row: Some(stride));
// Submit, map_async(Read), device.poll(w::PollType::wait_indefinitely())?;
for r in mapped.chunks_exact(stride as usize) {
    let pixels = &r[..row as usize]; // swap R/B via pixels.as_chunks::<4>() if BGRA8
}
// Drop mapped view before staging.unmap(). Lock camera/exposure/TAA warmup for A/B checks (coordinates.md).
```
