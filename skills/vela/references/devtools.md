# DevTools: `Inspector`, `Probe`, MCP & Live Media

Features: `devtools`, `devtools-capture` (default: `readback`/`capture_surface`/`occluded_target`/`screenshot`/`comic`), `devtools-video` (`ffmpeg`), `debug-draw` (included in `devtools`).
`use vela::devtools::{Action, Command, CustomCommandSpec, Error, Frame, Image, Inspector, LiveBridge, LiveTarget, Probe, Reply, json, web};`

## Invariants

- **`devtools` never auto-starts a listener:** retain `Inspector` + `web::listen_with_fallback(inspector.hub(), None)?` (`:53353` fallback) on the owner thread.
- **Call `capture_surface` on every draw before publish-throttle early-returns and before `queue.present`.** Without `Frame::pixels(...)`, set `frame.size = Some([w, h])` explicitly.
- **Telemetry & picking:** `Sample.triangles` counts indexed triangles, CPU-selected cluster runs, and GPU cluster candidates per instance before GPU rejection (use renderer readback for actual GPU draws). Historical picking keeps the selected geometry across same-aspect resizes.
- **Browser:** host and client share one thread. `hub.submit(command)?` returns a receiver to `try_recv` after the next `update`; `hub.send`, `next_frame`, and future-frame `comic` error; no `web` listener.
- **`Inspector::update` closure** receives immutable `&App` and may be skipped on unwatched ticks (bool = published).
- **`occluded_target`** returns `Some` while `hub.media.active || hub.watch.watched()` (60 Hz cap), plus a one-shot frame-0 seed (`sequence == 0 && !occluded_seeded`) so occluded launches publish frame 0 without spinning (still pair with `WaitUntil` + `ResumeTimeReached` on macOS).
- **Wire details:** poll `GET /api/health` (zero-block `{"ok":true,"frames":N,"paused":bool}`) or `GET /api/frame` during startup (`ECONNREFUSED`); static assets (`/`, `.css`, `.js`) serve immediately without `await_fresh`; `POST /api/screenshot` accepts bodyless requests (`curl -fsS -X POST $base/api/screenshot > shot.png`) and returns raw `200 image/png` (MCP `tools/call` returns base64 JSON); `node.world` is a 16-float column-major array (translation = `.world[12:15]`).
- **3D Debug Gizmos (`vela::debug_draw::DebugDraw`, `debug-draw`):** zero-alloc steady-state reverse-Z depth-tested (`GreaterEqual`) + X-ray (`Always`) lines (`line`, `ray`, `axes`, `transform`, `aabb`, `obb`, `sphere`, `capsule`, `joint_cone`, `contact`), `upload(&device, &queue, clip)`, `draw_in_pass(&mut pass)` or `encode_overlay(&mut enc, color_view, Some(depth_view))` (`ColorWrites::COLOR` preserves HDR alpha).
- **Readback (`vela::devtools::readback`, `#[cfg(not(target_arch = "wasm32"))]`):** `read_rgb`, `read_rgb_with`, `read_rgba`, `save_image`, `save_image_with`, `save_rgb_image`, `save_ppm_rgb` accept BGRA8 or RGBA8 and swizzle automatically. Saving `.png` and `encode_png_rgb(width, height, rgb) -> std::io::Result<Vec<u8>>` / `write_png_rgb` require `devtools-capture`.

## Structs & Host Wiring

```rust
// Inspector fields: recorder: Recorder, probe: Probe, paused: bool, fallback, staging
//   methods: new(cap), for_mode(cap, port, headless) -> std::io::Result<(Self, Option<web::Server>)>,
//            hub(), set_paused(bool), select(x, y), update(&mut app, dt, |&App, &Probe| -> Result<Frame, E>),
//            update_with_commands(&mut app, dt, |&mut App, &str, Value| -> Reply /* Result<Value, anyhow::Error> */, fill),
//            readback(&dev, &q, &tex) -> anyhow::Result<Readback>, capture_surface(&dev, &q, &tex), occluded_target(&dev, &cfg)
// Probe: watch_resource::<T>(|&T| Value), watch::<T>(|&T| Value), capture(&World, cam, &RenderList), capture_scene(&Scene, Time, cam, &RenderList)
// LiveTarget { scene: &Scene, time: Time, camera: Object, view: &RenderList, paused: bool }
// CustomCommandSpec { pub name: String, pub description: String, pub input_schema: Value, pub read_only: bool }
// Frame { sample: Sample, camera, eye, clip: [f32;16], nodes: Vec<Arc<Node>>, batches: Vec<Draw>, systems: Vec<Span>, metrics, resources, warnings, size }
// Draw { start, count, vertices, triangles, bytes } · Node { id: String, name, parent, components, data, visible, inherited, position, rotation, scale, world: [f32;16], camera, mesh }
let mut inspector = Inspector::new(32);
let server = web::listen_with_fallback(inspector.hub(), None)?;
eprintln!("http://{}", server.addr);

// Every frame instead of `app.step(dt)` (even while paused):
inspector.update(&mut app, dt, |app, probe| {
    list.extract(&app.world.scene, camera, w, h)?;
    probe.capture(&app.world, camera, &list)
})?;
```

- **`LiveBridge` (`Scene` or `App`/`World` loops):**
  - Start with `LiveBridge::start(capacity, port, headless, interval)?` (`std::io::Result<Self>`).
  - Poll via `bridge.poll_command(&mut scene, &mut paused)` or `bridge.poll_command_with_custom(&mut scene, &mut paused, |name, args| -> Result<Value, String> { ... })` (note `Result<Value, String>`, unlike `Inspector::update_with_commands`'s `anyhow::Error`; custom replies defer until the fresh frame publishes).
  - Publish via `bridge.publish(&LiveTarget { scene, time, camera, view, paused }, fill)` or `bridge.publish_world(LiveWorldTarget { world, camera, view, paused, stats, systems }, fill)`; forward capture via `bridge.capture_surface(...)` / `bridge.occluded_target(...)`.
- **Custom host (no `App`/`Scene`):** use `Inspector::for_mode(cap, port, headless)?`, `inspector.poll_custom(|name, args| -> Result<Value, String> { ... })` + `inspector.finish_custom(pending, || frame)`, or service 1 `inspector.recorder.pending()` per tick even while paused (`Pause`, `Step`, `Resume`, `Command::Custom { name, args }`; reject unsupported `Command::Edit` with `Err(Error::msg("..."))`), then publish via `inspector.recorder.publish(frame, paused)` and reply `Ok(json!({"paused": paused, "capture": id, "frame": n}))`.

## Live Media & MCP Tools

```sh
base=http://127.0.0.1:53353
curl -fsS -H 'Content-Type: application/json' -d '{"include_nodes":false}' "$base/api/frame"
curl -fsS -X POST "$base/api/screenshot" > shot.png # bodyless POST or -d '{}' both work
curl -fsS -H 'Content-Type: application/json' -d '{"action":"step"}' "$base/api/control" # pause|step|resume
```

| Tool (`POST /api/<name>` / MCP) | Args | Output |
| --- | --- | --- |
| `screenshot` | `{}` or `{"capture":7}` | Next live frame (or retained ID) PNG; HTTP = raw `image/png` (auto-downscales above 36 Mi px) |
| `comic` | `{"frames":6,"columns":3,"skip":4}` | Row-major PNG collage (1–32 panels, auto-downscales above 64 Mi px) |
| `video` (`devtools-video`) | `{"frames":90,"fps":30,"skip":1}` | Silent H.264 MP4 via `ffmpeg` (1–600 frames, ≤32 MiB) |
| `timeline`/`frame`/`scene`/`inspect`/`diff`/`pick`/`command` | `scene {"parent":"<node_id>","recursive":true}` (`parent` is `Option<String>` matching `Node::id`, not int), `frame {"include_batches":true}`, `command {"name":...,"args":...}` | Live inspection + custom commands via `hub.register_command(spec)` & `update_with_commands` / `poll_command_with_custom` |

## Fallible `LiveBridge` Publication & Wake Hooks

- `bridge.publication_due(paused) -> bool` checks cadence before capturing a scene; `bridge.try_publish(...)` and `bridge.try_publish_world(LiveWorldTarget { .. }, |frame| ..) -> Result<bool, ViewError>` propagate probe/camera failures instead of ignoring them.
- `Hub::set_wake_hook` / `Audience::set_wake_hook` / `Media::set_wake_hook` register an `Arc<dyn Fn() + Send + Sync>` callback invoked when commands arrive or viewers subscribe.
