# Gameplay

Feature `gameplay` = `character + input + events + prefab + navigation + ui` (implies `spatial`); add `gamepad`/`replay` on `vela` as needed. Schedule: [app.md](app.md); input: [input.md](input.md); collision: [physics.md](physics.md); scene: [scene.md](scene.md).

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

- **Input/fixed:** feed events; per rendered frame read direction, latch `game.interact |= actions.state(Use).pressed` while playing, UI consumes first, then `actions.end_frame()`. FixedUpdate runs 0..N/frame: never clear edges in substeps, use `mem::take` latches; transforms in FixedUpdate (`delta_seconds()` = fixed Δt, `alpha()` interpolates); pause/focus clears latches and calls `cancel()`.
- **Triggers/sensors:** `.with(Trigger { half, interactive })`; `half` is world-axis extents around owner's world position. One `Sensor::new(actor)`; call `update(scene, interact, &mut events)` **after** `scene.update_world()`. `Exit` (leave/despawn) precedes `Enter`; closest `interactive` gets one `Interact` when `interact`; dirty/unsynced nodes have no position and exit. Keep `Object` handles.
- **Events:** `Events<T = GameplayEvent>` resource: public `pending`, `send`, `drain`; inspect `pending`, drain once after consumers. Variants: `Enter { actor, target }`, `Exit { actor, target }`, `Interact { actor, target }`, `Animation { actor, marker }`. `Markers(&[(f64, u32)])`: `emit(self, actor, [start, end], duration, looping, &mut events) -> bool`; `advance(self, actor, &mixer, dt, &mut events) -> bool` (feature `animation-blending`) runs before `AnimationMixer::update`, even culled. Intervals are `(old, new]` (reversed too); seam uses `0.`, not `duration`; bad tracks return `false`.

```rust
// Navigation (prelude above): cells are XZ.
let Some(mut grid) = NavGrid::new([w, h], spacing) else { return; }; // Option, no Error::Invalid
grid.set([x, y], 0); // 0 blocks; >0 multiplies cost; grid.origin: Vec2 offset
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

- **Navigation:** costs `u8`; bake agent clearance into static grid. A* is 8-way without corner cutting; `steer` returns one straight segment, no corner shortcuts; `Blocked` = >1 cell off waypoint, closed cell/corner, or outside grid; `find` cost is tenths of a cell. `grid.center(cell)`/`grid.cell(point)` convert; `vela::navigation::nearest(origin, &[[f32; 2]]) -> Option<usize>` picks targets (SIMD).
- **Replay:** enable `replay` (implies `time`). `let mut log = Replay::<Input>::with_capacity(1024);` record per executed fixed tick: `log.record(world.time.simulation_tick(), input)` (`Err(input)` on earlier tick). Play `log.at(world.time.simulation_tick())`: exact tick, insertion order, multiple inputs allowed. Tick 0 is initial; only executed fixed updates advance it. Same initial state, seed, schedule and fixed Δt; render splits never enter the log.
- **Pitfalls:** gameplay mutates only in fixed systems; sensors after `update_world()`; drain once; clear latches, not edges; shared UI/gameplay clicks need UI or `hit_test` first.

Tests/examples: `tests/cpu/gameplay.rs`, `tests/cpu/simulation.rs`, `examples/gameplay.rs`, `examples/gameplay_sim/hud.rs`.
