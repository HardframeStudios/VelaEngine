# DevTools & MCP

`devtools` alone opens no listener. Create once, retain server, use `server.addr` (loopback, fallback port). In-process only → omit listener.

```rust
use vela::devtools::{Inspector, web};
let mut inspector = Inspector::new(32);
let server = web::listen_with_fallback(inspector.hub(), None)?;
// every frame, even paused; replaces app.step(dt)
inspector.update(&mut app, dt, |app, probe| {
    list.extract(&app.world.scene, camera, w, h)?;
    probe.capture(&app.world, camera, &list)
})?;
```

Draw separately: capture closure can be skipped when unwatched. One command/update.

```sh
# Running app: substitute server.addr
curl -sS -H 'Content-Type: application/json' -d '{"include_nodes":false}' http://127.0.0.1:53353/api/frame
```

`POST /api/<tool>` or `/mcp` → `tools/list` for current schemas → `tools/call`:
- `timeline {"limit":5}` → `frame` → `scene {"search":"lamp","limit":4}` → `inspect {"id":"…"}`. Stale ID → search again. `pick` uses NDC ∈ [−1,1]², +Y↑.
- `diff {"from":a,"capture":b}` uses capture IDs ≠ frame numbers. Evicted → refresh. `screenshot` needs pixels. `edit` pauses; `control` action `step` stays paused, `resume` continues.
- HUD (`diagnostics`): retain `vela::diagnostics::FrameTimes::<120>::default()` → `record(wall_dt)` each frame → `summary()` gives `fps`, `mean_ms`, `p95_ms`. Wall time ≠ fixed Δt ≠ GPU time.
