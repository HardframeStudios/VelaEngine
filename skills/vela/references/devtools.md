# DevTools: attach, capture, control

Feature `devtools` **doesn't start a listener**. On the owner thread, once:

```rust
use vela::devtools::{Inspector, web};
let mut inspector = Inspector::new(32); // retained capture count
let server = web::listen_with_fallback(inspector.hub(), None)?;
eprintln!("http://{}", server.addr);
```

Retain both for the session. Loopback, normally port 53353; use the printed address after fallback. In-process only: omit listener, keep recorder. `Inspector`/`Probe` live in `src/devtools/`; recorder, wire types, HTTP and MCP in `crates/vela-devtools/src/`, all via `vela::devtools`.

## App + Scene

Every frame, **instead of** `app.step(dt)`, even while paused:

```rust
inspector.update(&mut app, dt, |app, probe| {
    list.extract(&app.world.scene, camera, w, h)?;
    probe.capture(&app.world, camera, &list)
})?;
```

Retain a `RenderList` for the probe. On an unwatched tick the app can advance **without** calling the closure. Don't depend on it to draw or keep the displayed list current. The return bool means “published”, not “should render”. With a synchronized Scene but no App, `probe.capture_scene(&scene, time, camera, &list)?` builds a snapshot; you still own scheduling and commands. `inspector.set_paused(bool)` handles local hotkeys.

## Custom host: metrics only, no Scene

See `examples/embedded/main.rs`. Service **one** `inspector.recorder.pending()` request per host iteration, including when paused. Don't call blocking `Hub::send` from the thread that answers it. Start with `advance = !inspector.paused`. For `Command::Control(action)` retain `request.reply` and apply:

| `Action` | Advance this iteration | Remain paused |
| --- | --- | --- |
| `Pause` | no | yes |
| `Step` | exactly one simulation update | yes |
| `Resume` | yes | no |

`inspector.set_paused(!matches!(action, Action::Resume));` alone loses the step. Set `advance = !matches!(action, Action::Pause)` independently. Reject unsupported `Command::Edit(_)` explicitly: `let _ = request.reply.send(Err(vela::devtools::Error::msg("no editable scene")));`. Don't acknowledge an operation you didn't implement.

Run the update if due. Publish the **result** on first capture, on every accepted command, and periodically while `inspector.recorder.hub.watch.watched()`. Skipping expensive snapshots must never skip command handling. Example with `reply: Option<std::sync::mpsc::SyncSender<vela::devtools::Reply>>`:

```rust
use vela::devtools::{Frame, json};
let mut frame = Frame::default();
frame.sample.frame = frame_number;          // u64; display and simulation may differ
frame.sample.tick = tick;
frame.sample.elapsed_ms = sim_seconds * 1000.;
frame.sample.dt_ms = if advance { dt.as_secs_f64() * 1000. } else { 0. };
frame.sample.wall_ms = wall.as_secs_f64() * 1000.;
frame.camera = "main".into();
frame.eye = eye.to_array();
frame.clip = (projection * view).to_cols_array();
frame.size = Some([width, height]);
frame.metric("FPS", fps).metric("Tick", tick);
let paused = inspector.paused;
let capture = inspector.recorder.publish(frame, paused);
if let Some(tx) = reply {
    let _ = tx.send(Ok(json!({"paused": paused, "capture": capture, "frame": frame_number})));
}
```

Empty nodes/batches are valid here. No object picking, edits or screenshot data appear magically. `size` is not pixels. For CPU/GPU timing differences see [core](core.md); for readback see [embedding](embedding.md).

## Prove the connection

```sh
base=http://127.0.0.1:53353 # replace with server.addr
curl -fsS -H 'Content-Type: application/json' -d '{"include_nodes":false}' "$base/api/frame"
for action in pause step resume; do
  curl -fsS -H 'Content-Type: application/json' -d "{\"action\":\"$action\"}" "$base/api/control"
done
```

Check simulation progress **between** requests: held while paused, one advance and still paused after step, then continuous updates. A changing capture ID or successful `frame` response alone doesn't test control.

- `POST /api/<tool>` or `/mcp` → `tools/list` for schemas → `tools/call`. Start with `timeline {"limit":5}` then `frame`. In a scene host, `scene {"search":"lamp","limit":4}` → `inspect {"id":"…"}`. Stale ID? Search again. `pick` uses NDC [−1,1]², +Y up. `edit` in the App host pauses.
- `diff {"from":a,"capture":b}` uses **capture IDs**, not frame numbers. Old snapshots evict; refresh. Timeout? Check server lifetime, address, event-loop wakeups and that every command gets a reply even during pause or error.
