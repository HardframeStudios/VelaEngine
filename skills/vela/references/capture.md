# Offscreen GPU Capture & `Inspector::readback`

Features: `devtools` (`devtools::readback::save_image`/`save_ppm_rgb`), `devtools-capture` (PNG encoding + `Inspector::readback` pooled staging + BGRA unpack, ≤36 Mi px), `preview` (`headless_adapter`, `create_headless_target`), `gpu` (manual staging).

## Invariants

- **Prefer `Inspector::readback(&device, &queue, &texture)`** over manual staging when `devtools-capture` is enabled. It auto-downscales up to 16× above 36 Mi px and returns `anyhow::Result<Readback>` (calling `readback()?` polls the device and returns `Image`).
- **Silent PPM fallback trap:** `devtools::readback::save_image(&device, &queue, &tex, path)` writes PNG **only** when `devtools-capture` is enabled; without it, it writes binary PPM regardless of filename extension.
- **Overlay closure lifetime:** annotate `|encoder: &mut w::CommandEncoder|` explicitly to avoid `FnOnce` higher-ranked lifetime errors.
- **Clippy `as_chunks`:** use `mapped.chunks_exact(stride as usize)` for dynamic row strides, and `row.as_chunks::<4>().0` / `as_chunks_mut::<4>().0` for constant 4-byte pixel chunks.
- Offscreen readback validates rendering only, not desktop window presentation or DPI scaling.

## Minimal Headless Screenshot (`preview` + `lighting` + `devtools-capture`)

```rust
use vela::{
    devtools::readback::save_image,
    gpu::{self, wgpu as w},
    lighting::LightingPipeline,
    prelude::*,
    preview::{create_headless_target, headless_adapter},
};

let adapter = headless_adapter(w::PowerPreference::HighPerformance)?;
let (device, queue) = gpu::block_on(gpu::request_device(&adapter))?;
let format = w::TextureFormat::Rgba8UnormSrgb;
let (output, target) = create_headless_target(&device, [640, 360], format, "shot");
let mut pipe = LightingPipeline::new(&device, &queue, format, 640, 360, 1024);
pipe.render_with(&queue, &mut scene, camera, &target, |encoder: &mut w::CommandEncoder| {
    // optional HUD/overlay with LoadOp::Load
})?;
save_image(&device, &queue, &output, "out.png")?; // PNG with `devtools-capture`, PPM otherwise
// Or via Inspector::readback (&Rgba8|Bgra8 Unorm|Srgb with COPY_SRC):
// let frame = inspector.readback(&device, &queue, &output)?()?;
// Streaming PNG from reused RGB buffer: vela::devtools::readback::write_png_rgb(&mut file, width, height, &rgb)?;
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
// Drop mapped view before staging.unmap(). Lock camera/exposure/TAA warmup for A/B comparisons.
```

## RGBA8 & Grayscale+Alpha PNG Writers (`devtools-capture`)

- `vela::devtools::readback::{write_png_rgba8, write_png_gray_alpha, encode_png_rgba8, encode_png_gray_alpha}` write `ColorType::Rgba` and `ColorType::GrayscaleAlpha` PNGs directly (preserving both luminance and alpha for Blender OBJ `map_d` opacity masks).
- `rgba8_to_gray_alpha_simd(rgba, &mut dst)` converts packed RGBA8 into `[luma, alpha]` using BT.601 integer weights.
