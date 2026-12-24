# DevTools: `Inspector`, `Probe`, MCP & Live Media

`Sample.triangles` counts indexed triangles, CPU-selected cluster runs and GPU cluster candidates per instance, before GPU rejection. Use renderer readback for actual GPU submissions. Historical picking retains the selected geometry even across same-aspect resizes.

Features: `devtools`, `devtools-capture` (default: `readback`/`capture_surface`/`occluded_target`/`screenshot`/`comic`), `devtools-video` (`ffmpeg`).
`use vela::devtools::{Action, Command, Error, Frame, Image, Inspector, Probe, Reply, json, web};`

## Invariants

- **`devtools` never auto-starts a listener:** retain `Inspector` + `web::listen_with_fallback(inspector.hub(), None)?` (`:53353` fallback) on the owner thread.
- **Call `capture_surface` on EVERY draw BEFORE publish-throttle early-returns & BEFORE `queue.present`.** Without `Frame::pixels(...)`, set `frame.size = Some([w, h])` explicitly.
- **Browser:** host and client share one thread. `hub.submit(command)?` returns a receiver to `try_recv` after the next `update`; `hub.send`, `next_frame` and `comic` of future frames are errors; no `web` listener.
- **`Inspector::update` closure gets immutable `&App`** and may be skipped on unwatched ticks (bool = "published").
- **`occluded_target` returns `Some` while `hub.media.active || hub.watch.watched()` (60 Hz cap), plus a one-shot frame-0 seed (`sequence == 0 && !occluded_seeded`)** so occluded launches publish frame 0 immediately without spinning — still use `WaitUntil` + `ResumeTimeReached` on macOS ([desktop.md](desktop.md)).
- **Wire details:** poll `GET /api/health` (zero-block liveness returning `{"ok":true,"frames":N,"paused":bool}`) or `GET /api/frame` during asset startup (`ECONNREFUSED`); static assets (`/`, `.css`, `.js`) serve immediately without waiting for `await_fresh`; **`POST /api/screenshot` accepts truly bodyless requests (no `Content-Length` or `Content-Type` required, e.g. `curl -fsS -X POST $base/api/screenshot > shot.png`) and returns raw `200 image/png`** (MCP `tools/call` returns base64 JSON); **`node.world` is a 16-float column-major array** (translation = `.world[12:15]`).
- **3D Debug Gizmos (`vela::debug_draw::DebugDraw`, feature `debug-draw`, included in `devtools`):** zero-alloc steady-state reverse-Z depth-tested (`GreaterEqual`) + X-ray (`Always`) wireframe lines (`line`, `ray`, `axes`, `transform`, `aabb`, `obb`, `sphere`, `capsule`, `joint_cone`, `contact`), `upload(&device, &queue, clip)`, `draw_in_pass(&mut pass)` or `encode_overlay(&mut enc, color_view, Some(depth_view))` (`ColorWrites::COLOR` preserves HDR alpha).
- **SIMD Readback (`vela::devtools::readback`, under `devtools`):** `read_rgb` / `read_rgb_with` / `read_rgba` / `save_image` / `save_image_with` / `save_ppm_rgb` auto-swizzle BGRA8/RGBA8 via NEON `vld4q_u8`+`vst3q_u8` & `vqtbl1q_u8` / SSSE3 `_mm_shuffle_epi8`. Saving `.png` (and standalone `encode_png_rgb(width, height, rgb) -> Result<Vec<u8>>`) requires `devtools-capture`.

## Structs & Host Wiring

```rust
// Inspector fields: recorder: Recorder, probe: Probe, paused: bool, fallback, staging
//   methods: new(cap), hub(), set_paused(bool), select(x,y), update(&mut app, dt, |&App, &Probe| -> Result<Frame,E>),
//            readback(&dev,&q,&tex) -> anyhow::Result<Readback>, capture_surface(&dev,&q,&tex), occluded_target(&dev,&cfg)
// Probe: watch_resource::<T>(|&T| Value), watch::<T>(|&T| Value), capture(&World, cam, &RenderList), capture_scene(&Scene, Time, cam, &RenderList)
// Frame { sample: Sample, camera, eye, clip: [f32;16], nodes: Vec<Arc<Node>>, batches: Vec<Draw>, systems: Vec<Span>, metrics, resources, warnings, size }
// Draw { start, count, vertices, triangles, bytes } · Node { id, name, parent, components, data, visible, inherited, position, rotation, scale, world: [f32;16], camera, mesh }
let mut inspector = Inspector::new(32);
let server = web::listen_with_fallback(inspector.hub(), None)?;
eprintln!("http://{}", server.addr);

// Every frame instead of `app.step(dt)` (even while paused):
inspector.update(&mut app, dt, |app, probe| {
    list.extract(&app.world.scene, camera, w, h)?;
    probe.capture(&app.world, camera, &list)
})?;
```

- **`LiveBridge` (`Scene` or `App`/`World` loops):** retain `LiveBridge::start(capacity, port, headless, interval)?` (returns `std::io::Result<Self>` so port bind conflicts propagate instead of panicking!) (`publish_while_paused`, `pause_on_edit`), call `bridge.poll_command[_with_custom](&mut scene, &mut paused, ...)` (defers custom command replies in `pending_payload` until the fresh frame publishes!), and publish with `bridge.publish(&LiveTarget { ... }, fill)` or **`bridge.publish_world(LiveWorldTarget { world, camera, view, paused, stats, systems }, fill)`**; forward capture via `bridge.capture_surface(...)` / `bridge.occluded_target(...)`.
- **Custom host (no `App`/`Scene`):** use `Inspector::for_mode(cap, port, headless)?`, `inspector.poll_custom(|name, args| ...)` + `inspector.finish_custom(pending, || frame)`, or manually service 1 `inspector.recorder.pending()` per tick even while paused (`Pause`, `Step`, `Resume`, `Command::Custom { name, args }`, and reject unsupported `Command::Edit` with `Err(Error::msg("..."))`), then publish via `inspector.recorder.publish(frame, paused)` and reply `Ok(json!({"paused": paused, "capture": id, "frame": n}))`.

## Live Media

```sh
base=http://127.0.0.1:53353
curl -fsS -H 'Content-Type: application/json' -d '{"include_nodes":false}' "$base/api/frame"
curl -fsS -X POST "$base/api/screenshot" > shot.png # bodyless POST or -H 'Content-Type: application/json' -d '{}' both work
curl -fsS -H 'Content-Type: application/json' -d '{"action":"step"}' "$base/api/control" # pause|step|resume
```

| Tool (`POST /api/<name>` / MCP) | Args | Output |
| --- | --- | --- |
| `screenshot` | `{}` or `{"capture":7}` | Next live frame (or retained ID) PNG; HTTP = raw `image/png` (auto-downscales above cap, default 36 Mi px) |
| `comic` | `{"frames":6,"columns":3,"skip":4}` | Row-major PNG collage (1–32 panels, auto-downscales above cap, default 64 Mi px) |
| `video` (`devtools-video`) | `{"frames":90,"fps":30,"skip":1}` | Silent H.264 MP4 via `ffmpeg` (1–600 frames, ≤32 MiB) |
| `timeline`/`frame`/`scene`/`inspect`/`diff`/`pick`/`command` | `scene {"parent":1,"recursive":true}` (`Node::id`, not name), `frame {"include_batches":true}`, `command {"name":...,"args":...}` | Live inspection + app custom commands via `hub.register_command(spec)` & `inspector.update_with_commands(...)` / `LiveBridge::poll_command_with_custom` |
