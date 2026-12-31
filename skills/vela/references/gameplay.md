# Gameplay

Feature `gameplay` = `character + input + events + prefab + navigation + ui` (implies `spatial`); add `gamepad`/`replay` as needed.

## Native ONNX (`onnx`, independent of `gameplay`)

```rust
use vela::onnx::Model;
let mut ai = Model::load("enemy.onnx")?.worker::<f32>()?; // once during loading
// Each tick, consume the previous result before submitting again.
if let Some(result) = ai.poll()? { apply(result.tick, &result.output); }
ai.try_submit(tick, |input| input.copy_from_slice(&observations))?;
```

- Bundle a trusted ONNX Runtime with device discovery (1.23+) next to the executable (`onnxruntime.dll`, `libonnxruntime.dylib`, `libonnxruntime.so`), set `ORT_DYLIB_PATH`, or call `vela::onnx::Runtime::open(path)?` first. One library per process. Register vendor plugins via `runtime.env.register_ep_library(name, path)?` before `runtime.devices()?`. No automatic downloads.
- `Model::load(path)` / `Model::from_bytes(bytes)` try NPU then CPU, never request GPU. Inspect `.endpoint` and `.fallback`. For strict selection use `runtime.load(path, Target::Npu)` or `runtime.from_bytes(bytes, Target::Exact(endpoint))`; also `Cpu` and `Gpu`. A provider can internally schedule CPU work; endpoint selection alone does not prove NPU execution.
- `.worker::<T>()` requires one fixed, positive input and output shape of type `T` (`vela::onnx::half::f16` for FP16); inspect `.input_shape` and `.output_shape`. `try_submit(u64, fill)?` skips `fill` and returns `false` while busy. `poll()?` borrows the completed prediction once. `wait()` blocks; keep it out of the frame loop. For arbitrary tensors use `model.session` and `vela::onnx::ort` directly.

## Gameplay systems

```rust
use vela::prelude::*;
use vela::events::{Events, GameplayEvent, Sensor};
use vela::navigation::{Route, Steering};

struct Game { events: Events, sensor: Sensor, interact: bool, route: Route }

// app.add_system(Stage::FixedUpdate, tick);
fn tick(world: &mut World) {
    let Some(game) = world.resources.get_mut::<Game>() else { return; };
    let use_now = std::mem::take(&mut game.interact); // once per tick
    let scene = &mut world.scene;
    // move Character / Route::steer, write transforms (transform_mut -> Result)
    scene.update_world(); // sensors need synced nodes
    game.sensor.update(scene, use_now, &mut game.events);
    for event in game.events.drain() {
        match event {
            GameplayEvent::Enter { .. } | GameplayEvent::Exit { .. } => {}
            GameplayEvent::Interact { target, .. } => { /* use/toggle target */ }
            GameplayEvent::Animation { marker, .. } => { /* marker */ }
        }
    }
}
```

- **Input/fixed:** feed events; per rendered frame read direction, latch `game.interact |= actions.state(Use).pressed` while playing, let UI consume first, then call `actions.end_frame()`. `FixedUpdate` runs `0..N` times per frame — keep edge clears outside substeps, use `mem::take` latches, mutate transforms in `FixedUpdate` (`delta_seconds()` = fixed Δt, `alpha()` interpolates), and clear latches + `cancel()` on pause/focus loss.
- **Triggers/sensors:** `.with(Trigger { half, interactive })`; `half` is world-axis extents around owner's world position. One `Sensor::new(actor)` (fields `focus`, `inside`, `anchored_position` for `WorldPos` worlds); call `update(scene, interact, &mut events)` **after** `scene.update_world()`. `Exit` (leave/despawn) precedes `Enter`; closest `interactive` gets one `Interact` when `interact`; dirty/unsynced nodes have no position and exit. Keep `Object` handles.
- **Events:** `Events<T = GameplayEvent>` resource (`pending`, `send`, `drain`; inspect `pending`, drain once after consumers). Variants: `Enter { actor, target }`, `Exit { actor, target }`, `Interact { actor, target }`, `Animation { actor, marker }`.
- **Animation markers:** `Markers(&[(f64, u32)])` — `emit(self, actor, [start, end], duration, looping, &mut events) -> bool` and `advance(self, actor, &mixer, dt, &mut events) -> bool` (`animation-blending`, call before `AnimationMixer::update`, even when culled). Intervals exclude `old` and include `new` (`(old, new]` forward, `[new, old)` reverse); loop seam uses `0.`, not `duration`; invalid tracks or spans > `1024` loops (`(high - low) / duration > 1024.`) return `false`.

```rust
// Navigation (prelude above): cells are XZ (`agent_xz: Vec2`).
let Some(mut grid) = NavGrid::new([w, h], spacing) else { return; }; // Option, no Error::Invalid
grid.set([x, y], 0); // returns bool (false if OOB); 0 blocks; >0 multiplies cost; grid.origin: Vec2 offset
let mut search = Pathfinder::new(&grid);
let mut route = Route::default();
if let (Some(start), Some(goal)) = (grid.cell(agent_xz), grid.cell(goal_xz)) {
    let _cost = search.find(&grid, start, goal, &mut route); // None clears route
}
match route.steer(&grid, agent_xz, speed * dt) {
    Steering::Move(delta) => { /* apply; feed post-collision XZ next tick */ }
    Steering::Arrived | Steering::Idle => {}
    Steering::Blocked => { /* replan */ }
}
```

- **Navigation:** costs `u8`; bake agent clearance into the static grid. A* is 8-way without corner cutting; `steer` returns one straight segment with no corner shortcuts; `Blocked` = `>1` cell off waypoint, closed cell/corner, outside grid, `next == 0`, negative/non-finite distance, or landing-cell rounding mismatch; `find` cost is tenths of a cell. `grid.center(cell)`/`grid.cell(point)` convert; `vela::navigation::nearest(origin, &[[f32; 2]]) -> Option<usize>` picks targets.
- **Replay:** enable `replay` (implies `time`). `let mut log = Replay::<Input>::with_capacity(1024);` record per executed fixed tick: `log.record(world.time.simulation_tick(), input)` (`Err(input)` on earlier tick). Play `log.at(world.time.simulation_tick())`: exact tick, insertion order, multiple inputs allowed. Tick `0` is initial; only executed fixed updates advance it. Match initial state, seed, schedule, and fixed Δt (render splits do not enter the log).
- **Pitfalls:** mutate gameplay only in fixed systems; run sensors after `update_world()`; drain once; clear latches, not edges; check UI or `hit_test` before shared UI/gameplay clicks.
