# Input, physics & navigation

`gameplay` ⇒ input + UI + character + spatial queries + events + prefab + navigation.

1. `Actions::default()` → `bind` buttons / `axis` analog → `window_event(&event)` (`gamepad` → `gamepad_event`). Read `direction(x,y)` + edges; UI consumes first. Once per rendered frame, not per tick:
```rust
game.interact |= actions.state(use_key).pressed; // only while playing
actions.end_frame();
```
2. `Stage::FixedUpdate` × 0…N: `let activate = std::mem::take(&mut game.interact);` consumes once. `replay`: record input by nondecreasing `world.time.simulation_tick()`; play via `replay.at(tick)` with same seed + fixed Δt.
3. `SpatialWorld::new(colliders)` → `rebuild()` after moving statics; small moving set → `dynamic`. `Character::new(capsule)` → `player.step(&space, Vec3::new(dir.x, 0., dir.y) * speed * dt, jump, dt)` (ΔXZ, not velocity; owns gravity). Copy `player.body.center` to scene. `dynamics` adds swept spheres, not general rigid-body pairs.
4. AI: `NavGrid::new([w,h], spacing)` → costs 0=wall, >0=walkable. Reuse `Pathfinder` + `Route`; `search.find(&grid, start, goal, &mut route)` → `None` clears. `route.steer(&grid, xz, speed*dt)` → move by returned Δ, feed actual post-collision xz next; blocked → replan.
5. `scene.update_world()` **before** `Sensor::update` reads `Trigger` volumes; drain events once. Clear latched inputs on pause/focus loss.
