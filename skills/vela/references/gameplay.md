# Gameplay, Native ONNX, Events, Navigation & Replay

Features: `gameplay` (`character + input + events + prefab + navigation + ui`; implies `spatial`), `onnx` (independent, sessions native-only), `gamepad`, `replay` (implies `time`).

## Native ONNX (`onnx`, native targets)

```rust
use vela::onnx::Model;
let mut ai = Model::load("enemy.onnx")?.worker::<f32>()?; // once during loading
// Consume previous result before submitting again; try_submit skips fill while busy or uncollected.
if let Some(result) = ai.poll()? { apply(result.tick, &result.output); }
ai.try_submit(tick, |input| input.copy_from_slice(&observations))?;
```

- **Runtime library:** bundle a trusted ONNX Runtime (`api-22`, 1.22+; 1.23+ for vendor EP plugin discovery) next to the binary (`onnxruntime.dll`, `libonnxruntime.dylib`, `libonnxruntime.so`), set `ORT_DYLIB_PATH`, or call `vela::onnx::Runtime::open(path)?` first.
  One library per process; no automatic downloads. Register vendor plugins with `runtime.env.register_ep_library(name, path)?` before `runtime.devices()?`.
- **Target selection:** `Model::load(path)` / `Model::from_bytes(bytes)` try NPU then CPU (never GPU); inspect `.endpoint` and `.fallback`. For strict selection use `runtime.load(path, target)` or `runtime.from_bytes(bytes, target)` with `Target::{Npu, Gpu, Cpu, Exact(endpoint)}` (`Target::Gpu` prefers native GPU EPs over WebGPU). A provider can still fall back internally to CPU.
- **Typed worker & sync:** `.worker::<T>()` / `.fixed::<T>()` (`predict(&input)`) require one fixed positive input and output shape sharing type `T` (`vela::onnx::half::f16` for FP16; inspect `.input_shape`/`.output_shape`).
  `try_submit(tick, fill)?` returns `Ok(false)` while running **or** while a completed output has not been consumed via `poll()?`. Avoid blocking `wait()` in the frame loop. For arbitrary tensors use `model.session` and `vela::onnx::ort`.

## Triggers, Events & Animation Markers

```rust
use vela::events::Sensor;
use vela::navigation::Steering;
use vela::prelude::*;

struct Game { events: Events, sensor: Sensor, interact: bool, route: Route }

fn tick(world: &mut World) { // Stage::FixedUpdate
    let Some(game) = world.resources.get_mut::<Game>() else { return; };
    let use_now = std::mem::take(&mut game.interact); // consume latch once per tick
    let scene = &mut world.scene;
    // move Character / Route::steer, write transforms
    scene.update_world(); // sensors require synced world matrices
    game.sensor.update(scene, use_now, &mut game.events);
    for event in game.events.drain() {
        match event {
            GameplayEvent::Enter { .. } | GameplayEvent::Exit { .. } => {}
            GameplayEvent::Interact { target, .. } => { /* act on target */ }
            GameplayEvent::Animation { marker, .. } => { /* marker */ }
        }
    }
}
```

- **Fixed-step latching:** latch `game.interact |= actions.state(Use).pressed` per rendered frame, consume via `mem::take` in `FixedUpdate` (which runs `0..N` times/frame), and clear latches + `actions.cancel()` on pause/focus loss.
- **Triggers & sensors:** attach `.with(Trigger { half, interactive })` where `half: Vec3` is world-axis **half-extents** (`|delta| <= half`). Retain `Sensor::new(actor)` (fields: `actor`, `inside`, `focus`; associated helper `Sensor::anchored_position(scene, anchors, id) -> Option<([f64; 3], [f64; 3])>` for `WorldPos` worlds).
  Call `sensor.update(scene, interact, &mut events)` **after** `scene.update_world()`; `Exit` precedes `Enter`, closest `interactive` gets one `Interact`, and dirty/unsynced nodes have no position and exit.
- **Events:** `Events<T = GameplayEvent>` (`pending`, `send`, `drain`; drain once after consumers). Variants: `Enter { actor, target }`, `Exit { actor, target }`, `Interact { actor, target }`, `Animation { actor, marker }`.
- **Animation markers:** `vela::events::Markers(&[(f64, u32)])`:
  - `emit(self, actor, [start, end], duration, looping, &mut events) -> bool`.
  - `advance(self, actor, &mixer, dt, &mut events) -> bool` (`animation-blending`, call before `AnimationMixer::update`, even when culled).
  - Intervals are `(old, new]` forward and `[new, old)` reverse; loop seam uses `0.` (not `duration`); invalid tracks or spans `> 1024` loops return `false`.

## Navigation (`navigation`) & Replay (`replay`)

```rust
// Cells are XZ (`agent_xz: Vec2`).
let Some(mut grid) = NavGrid::new([w, h], spacing) else { return; }; // Option
grid.set([x, y], 0); // returns bool; 0 = blocked, >0 = cost multiplier; grid.origin: Vec2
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

- **Navigation:** `u8` cell costs (bake agent clearance into the grid); 8-way A* without corner cutting; `find` cost is tenths of a cell.
  `steer` emits one straight segment without corner shortcuts and returns `Blocked` on `>1` cell off waypoint, closed current/next/corner cell, OOB, `next == 0`, `!(0. ..=f32::MAX).contains(&distance)`, or landing-cell rounding mismatch. Helpers: `grid.center(cell)`, `grid.cell(point)`, `vela::navigation::nearest(origin, &[[f32; 2]]) -> Option<usize>`.
- **Replay (`replay`):** `Replay::<Input>::with_capacity(1024)` — record per executed fixed tick via `log.record(world.time.simulation_tick(), input)` (`Err(input)` if earlier than last tick).
  Read back via `log.at(world.time.simulation_tick())` (exact tick, insertion order, multiple inputs allowed; tick `0` is initial; render splits do not enter the log). Match initial state, seed, schedule, and fixed Δt.
