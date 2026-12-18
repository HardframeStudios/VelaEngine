# Embed Vela in your renderer (no App or Scene)

Use this path if you already own cameras, passes, asset packs or simulation. `App` is a scheduler, not an entry ticket. A `Scene` with `LightingPipeline` is simpler if engine materials and lighting fit; [choose a backend](render.md). Raw wgpu passes do **not** automatically get Vela lights, shadows, picking or culling.

## Start from a running host

In the **Vela checkout**:

```sh
cargo run --release --example embedded --no-default-features --features devtools,taa -- --headless --frames 8
cargo run --release --example embedded
```

Expect a finite GPU run (submission and wait, not a pixel comparison), then a window with an orbiting camera, lit sphere, floor and live FPS/tick HUD. Use the printed DevTools address. Test [pause, step, resume](devtools.md); ticks, not display frames, must freeze. No adapter? Report that explicitly; a [software](render.md) render does not exercise wgpu.

To adapt in an external native binary, use the [path dependency](features.md) and add `anyhow = "1"`, `pollster = "0.4"`, `bytemuck = { version = "1", features = ["derive"] }`. Copy `examples/embedded/{main.rs,window.rs,scene.glsl}` together under `src/`. Replace the scene pass **before** replacing the rest of the host.

| Change | Start at | Keep invariant |
| --- | --- | --- |
| Window, adapter, resize | `window.rs`: `Session::new`, `draw`, `Host` | Compatible surface first, negotiated sRGB format, one [paced](desktop.md) draw |
| Buffers, layout, shader | `main.rs`: `Uniform`, `Renderer::new`; `scene.glsl` | Derive groups from the [contract](shaders.md); match std140 byte sizes and MRT order |
| Scene and post | `Renderer::draw`, `images` | Same device/queue, linear HDR + reverse-Z, [unjittered post camera](post.md) |
| Simulation, controls, telemetry | `Demo::render` | One request per iteration, publish result before acknowledgement; [HUD](hud.md) after post |
| Automated smoke test | `headless` | Same rendering path, fixed simulation dt, nonzero extent, wait for completion |

## Build in checkpoints

1. For offscreen use `let instance = w::Instance::new(gpu::instance_descriptor());` → `instance.request_adapter(&Default::default()).await?` → `gpu::request_device(&adapter).await?` (`use vela::gpu::{self, wgpu as w};`). For custom limits start from `gpu::device_descriptor(&adapter)`, then `adapter.request_device(&desc).await?`. The helper selects optional features the adapter supports and larger buffer/storage limits; don't discard them accidentally.
2. Draw a constant-color triangle into a texture **and submit it** before importing assets. Then add a single mesh and check a known vertex and UV. Add one bind group/pass at a time. Test an actual draw after each; pipeline creation alone doesn't exercise bind offsets or resource conflicts.
3. Camera: `let view = vela::glam::camera::rh::view::look_at_mat4(eye, target, Vec3::Y);` and `let projection = Camera::perspective(50., 0.1, 64.).projection_matrix(aspect)?;` (`vela::prelude::*`). RH, +Y up, −Z forward, vertical degrees; use a nonparallel up vector. `projection * view` transforms world to clip. Send column-major `to_cols_array_2d()`. Use `view.inverse()` for camera-to-world rays.
4. In one encoder: shadow writes → scene → [post](post.md) → overlay (Load) → optional copy. End each pass before starting the next. Submit once, then `queue.present(frame)` only for a surface. For larger multi-pipeline code see `examples/afterlight/{window.rs,renderer.rs,chamber.glsl}` (bubble chamber, not an asset importer).
5. Need to **see** headless output? Allocate the final texture with `RENDER_ATTACHMENT | COPY_SRC` (e.g. `post::graph::image_with_usage`), copy to `COPY_DST | MAP_READ` staging, submit, request map and poll the device. For RGBA8 use `(width * 4).next_multiple_of(w::COPY_BYTES_PER_ROW_ALIGNMENT)` bytes per row, strip padding and swizzle BGRA if needed. Drop mapped views before unmapping. See `examples/atom_sim/readback.rs`. Compare [like-for-like captures](porting.md), including overlays if in scope.
