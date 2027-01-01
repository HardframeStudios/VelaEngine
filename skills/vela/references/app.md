# App and frame order

```rust
use std::time::Duration;
use vela::prelude::*;

#[derive(Default)]
struct Distance(f32);

let mut app = App::with_schedule(Schedule::new(
    Duration::from_secs_f64(1. / 60.), Duration::from_millis(250), 8,
)); // same schedule as App::new()
app.add_system(Stage::FixedUpdate, |world| {
    world.resources.init::<Distance>().0 += 3.0 * world.time.delta_seconds();
});
let stats = app.step(Duration::from_millis(20));
```

`step(dt)` → `Startup` → `PreUpdate` → `FixedUpdate` × `stats.fixed_steps` → `Update` → `PostUpdate` → `scene.update_world()` → `Extract`. It does not render. `app.run(stage)` runs just that stage without advancing time or synchronizing transforms.

- `Startup` handlers run once, including newly registered ones at the next step. Systems are `FnMut(&mut World) + Send + 'static`. `add_system_at(stage, priority, f)` runs lower `i32` first, ties in registration order; default priority `0`. Keep the returned ID for `remove_system(id)`.
- `world.time.delta()` is the fixed interval in `FixedUpdate`, accepted frame duration elsewhere. Use `tick()` for executed ticks, `frame()` for steps and `alpha()` in `Update` for interpolation. Zero fixed interval or `max_steps = 0` disables fixed updates. `FrameStats` reports `fixed_steps`, `skipped_ticks`, `clamped` duration and `transforms`.
- `Resources` stores one `Send + 'static` value per type. `insert(value)` replaces it; `get`, `get_mut` and `take` return `Option`; `init::<T>()` inserts `T::default()` if absent.
- `app.add_plugin(plugin)` calls `Plugin::build` once per concrete type. For borrowed host data define `Hook::Data<'a>`, register `app.on::<H>(priority, |world, data| …)`, then `app.emit::<H>(&mut data)` and `app.off::<H>(id)`.
