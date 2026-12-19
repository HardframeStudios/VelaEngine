# App, frame loop & host setup

## Install

```sh
cargo add vela-engine          # crates.io vela-engine; library vela (crates.io vela is unrelated)
cargo add vela-engine --no-default-features --features devtools,lighting,advanced-lighting,texture-rgba8,ibl,post
cargo install vela-bake        # --features animation|audio|profile-astc; --force to switch
```

Keep `devtools` on; defaults cover standard apps. Gates → [features.md](features.md). Examples/tests: crate source in cargo registry cache; `cargo doc -p vela-engine --open`.

`App`, `World` and `Schedule` are base APIs. [Feature gates](features.md) select optional subsystems.

`App::new()` owns `world.scene`, `world.resources`, `world.time`, `schedule`, systems, plugins and hooks — **not** the window, event loop, GPU device/queue/renderer or surface. Your host owns those: wire winit/surface/renderer with [desktop.md](desktop.md), or embed a custom renderer with [embedding.md](embedding.md). Working references: `examples/gameplay.rs` (simulation), `examples/studio.rs` (App + Inspector + HUD), `examples/afterlight/window.rs` (host loop).

```rust
use std::time::Duration;
use vela::prelude::*;

#[derive(Default)]
struct Game { speed: f32 }
impl Game {
    fn tick(w: &mut World) {
        let dt = w.time.delta_seconds(); // fixed Δt inside FixedUpdate
        if let Some(game) = w.resources.get_mut::<Self>() { let _ = (dt, game.speed); }
    }
}

let mut app = App::new();
app.world.resources.insert(Game::default());
let camera = app.world.scene.add("cam").at(0., 2., 6.)
    .look_at(Vec3::ZERO).with(Camera::perspective(55., 0.1, 200.)).id();
app.add_system(Stage::FixedUpdate, Game::tick);
app.add_system_at(Stage::Update, -10, |w| { /* lower priority runs first */ });
let stats = app.step(Duration::from_secs_f32(1. / 60.)); // host then extracts/renders/presents
```

- Global state → `app.world.resources.insert(game);`; read `get`/`get_mut`/`take`, or `resources.init::<T>()` for `Default` (`&mut T`). Per-object state → `app.world.scene.insert(id, health)?;` / `get`/`get_mut`/`take`. Missing type/key returns `None`; keep `Object` handles, not row indices.
- Systems: `add_system(stage, system)` or `add_system_at(stage, priority, system)` take `impl FnMut(&mut World) + Send + 'static` and return `HandlerId`; lower priority runs first, ties keep registration order; `remove_system(id) -> bool`. `app.add_plugin(Setup)` runs `Plugin::build` once per concrete type (call `add_plugin` inside `build` for dependencies; closures implement `Plugin`).
- Hooks are borrowed native payloads: implement `Hook` with `type Data<'a> = ...`; `let id: HandlerId = app.on::<Resize>(priority, |world, data| ...)` takes `impl for<'a> FnMut(&mut World, &mut H::Data<'a>) + Send + 'static` and returns `HandlerId`; `app.emit::<Resize>(&mut data)`, `app.off::<Resize>(id) -> bool`. Callbacks cannot retain borrows; wire them from your event loop. Example `tests/cpu/contracts.rs`.
- `app.step(dt)` order: `Startup` (runs once, then the list is cleared; systems added later run at the next step) → `PreUpdate` → `FixedUpdate` × `stats.fixed_steps` → `Update` → `PostUpdate` → `scene.update_world()` → `Extract`. `FrameStats { fixed_steps, clamped, skipped_ticks, transforms }`; `app.run(stage)` runs only that stage (does not advance clocks or sync the world).
- Clock: `world.time.delta()` is the fixed interval inside `FixedUpdate` and the accepted frame delta elsewhere; `Time::delta_seconds()`, `elapsed()`, `frame()` (per step), `tick()` (only executed fixed updates), `alpha()` (interpolation fraction, updated after `FixedUpdate` and before `Update`, for render interpolation), `simulation_tick()`. `elapsed` accumulates accepted simulation time.
- Fixed schedule: `Schedule` = `FixedStep`; default 1/60 s, `max_delta` 250 ms, `max_steps` 8. `App::with_schedule(Schedule::new(fixed, max_delta, max_steps))`; zero `fixed` or `max_steps` disables fixed updates. Wall delta is clamped to `max_delta` (`stats.clamped`), whole ticks execute up to `max_steps`, excess ticks are dropped (`stats.skipped_ticks`), and the remainder stays in `app.remainder`.
- `time` feature: `app.time_scale.speed` is Q16.16 (`TimeScale::NORMAL`, `TimeScale::PAUSED`); wall delta is clamped then scaled, with fractional nanoseconds carried across frames. `replay` adds `Replay` for tick-indexed input. More time utilities → [core.md](core.md).
- Host frame receipt: **one** `app.step(dt)` per rendered frame, or `Inspector::update(&mut app, dt, ...)` (replaces `step`; see [devtools.md](devtools.md)); then extract/render using the now-clean scene ([render.md](render.md)).
- Desktop loop with `vela::pacing::FramePacer`: call `pacer.window_event(&event)` for every incoming window event; in `about_to_wait` call `pacer.about_to_wait(events, vsync) -> bool`, which sets `ControlFlow` and returns `true` when you should draw now; after present call `pacer.presented(&window, vsync)`. vsync draws from `RedrawRequested`; uncapped draws from `about_to_wait` under `ControlFlow::Poll`. Skip W×H=0; `Lost`/`Outdated` → reconfigure; `Timeout`/`Occluded` → `pacer.starved(&window)`. Full window wiring → [desktop.md](desktop.md).
