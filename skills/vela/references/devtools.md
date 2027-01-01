# DevTools and capture

## Host loop (`devtools`)

```rust
use vela::devtools::{Inspector, web};

let mut inspector = Inspector::new(32);
let server = web::listen_with_fallback(inspector.hub(), None)?;
eprintln!("http://{}", server.addr);

// Each frame, instead of app.step(dt), even while paused:
inspector.update(&mut app, dt, |app, probe| {
    list.extract(&app.world.scene, camera, w, h)?;
    let mut frame = probe.capture(&app.world, camera, &list)?;
    frame.size = Some([w, h]);
    Ok::<_, vela::view::ViewError>(frame)
})?;
```

- Keep the native server alive. `None` tries `127.0.0.1:53353` then an ephemeral port; `Some(port)` binds exactly. On wasm32 use `hub.submit(command)?` then `try_recv` after `update`; don't block the browser thread.
- `update` reports publication. It can skip the closure on unwatched frames: draw separately. `Probe::capture` snapshots a clean scene and matching view, not pixels. Use `probe.watch::<T>` for components and `watch_resource::<T>` for resources.
- `update_with_commands` accepts `FnMut(&mut App, &str, Value) -> Reply` (`anyhow::Result<Value>`). Without `App`, `inspector.poll_custom(|name, args| …)` takes `FnMut(&str, Value) -> Reply`. Advance only if the returned bool is true; pass the pending reply to `finish_custom(pending, || build_frame())`.
- For a native scene loop use `LiveBridge::start(capacity, port, headless, interval)?`, `poll_command_with_custom(&mut scene, &mut paused, handler)` and `publish` or `publish_world`. Here the handler is `FnOnce(&str, &Value) -> Result<Value, String>`.

## HTTP and MCP

`GET /api/health` checks readiness. Use JSON `POST /api/<tool>` or JSON-RPC `POST /mcp`.

| Tool | Arguments |
| --- | --- |
| `timeline`, `frame`, `scene`, `inspect` | `frame {"include_nodes":false}`, `scene {"parent":"…","recursive":true}`, `inspect {"id":"…"}`. Use the returned string node IDs. |
| `pick`, `diff` | `{"x":0,"y":0}` in NDC; `{"from":7,"capture":12}` compares captures. Omit `capture` for latest. |
| `control` | `{"action":"pause"}`, `resume` or `step` (one host step, stays paused). |
| `edit` | `{"id":"…","position":[1,2,3],"visible":true}`. Local transform; use XYZW rotation. Mesh edits include linear RGB, roughness, metalness and layers. Pauses by default. |
| `screenshot`, `comic` | `devtools-capture`: `{}` waits for a live PNG; `{"capture":7}` needs retained `Frame.image`. `{"frames":6,"columns":3,"skip":4}` requests a collage (1–32 panels). |
| `video` | `devtools-video` and ffmpeg: `{"frames":90,"fps":30,"skip":1}` → silent MP4 (1–600 frames, ≤32 MiB). |

## Native GPU readback

With `devtools-capture`, call `inspector.capture_surface(&device, &queue, &texture)` after rendering, before throttling or presentation. Use `occluded_target` for hidden windows. Live surface capture does not attach pixels to retained frames.

```rust
use vela::{devtools::readback::save_image, gpu, lighting::LightingPipeline, preview, wgpu as w};

// preview + lighting + devtools-capture
let adapter = preview::headless_adapter(w::PowerPreference::HighPerformance)?;
let (device, queue) = gpu::block_on(gpu::request_device(&adapter))?;
let format = w::TextureFormat::Rgba8UnormSrgb;
let (output, target) = preview::create_headless_target(&device, [640, 360], format, "shot");
let mut pipe = LightingPipeline::new(&device, &queue, format, 640, 360, 1024);
pipe.render(&queue, &mut scene, camera, &target)?;
save_image(&device, &queue, &output, "out.png")?;
```

- `save_image` writes PNG only with `devtools-capture` and lowercase `.png`; otherwise it writes P6 PPM. `save_rgb_image` accepts packed RGB24.
- `let read = inspector.readback(&device, &queue, &output)?; let frame = read()?;` returns `Arc<Frame>`; inspect `frame.image.as_ref()`. Use a single-sample, single-layer RGBA8/BGRA8 Unorm or sRGB texture with `COPY_SRC`.
- `debug-draw`: `vela::debug_draw::DebugDraw::new(&device, format, w::TextureFormat::Depth32Float, 1024)`. `clear()` retains X-ray mode. Set `set_xray(false)` for depth testing, enqueue lines, `upload(&device, &queue, clip)` then `encode_overlay(&mut encoder, &color_view, Some(&depth_view))`.
