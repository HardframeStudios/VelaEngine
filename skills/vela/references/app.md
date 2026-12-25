# App, Schedule & `vela-bake` Install

`use vela::prelude::*;` · Base: `App, World, Schedule, Stage, Time`; optional `time` (`TimeScale`), `replay` (`Replay`).
`App` owns **no** window/GPU/surface; `App::step` updates state and transforms only (never renders). Systems return `()` (store errors in a `Resource`). Call **either** `app.step(dt)` **or** `inspector.update(&mut app, dt, ...)` per frame.

```sh
cargo add vela-engine
# vela-bake default includes: devtools,obj,gltf,meshopt,hdr,png,profile-bc,ktx2
# audio = WAV/QOA only; add vorbis,opus,flac for extra codecs; baked-light for V6 lightmaps
cargo install vela-bake --features scene,animation,audio # +vorbis,opus,flac,baked-light,profile-astc|etc2 (omit texture-buckets for WebGPU 16-tex target)
```

```rust
use std::time::Duration;
use vela::prelude::*;

#[derive(Default)]
struct Game { speed: f32 }
impl Game {
    fn tick(w: &mut World) {
        let dt = w.time.delta_seconds(); // fixed Δt in FixedUpdate, accepted frame Δt elsewhere
        if let Some(g) = w.resources.get_mut::<Self>() { let _ = (dt, g.speed); }
    }
}
let mut app = App::new().with_schedule(Schedule::default());
app.world.resources.insert(Game::default()); // get/get_mut/take/init::<T>()
app.add_system(Stage::FixedUpdate, Game::tick);
let id = app.add_system_at(Stage::Update, -10, |_w| {}); // lower priority runs first; returns HandlerId
app.remove_system(id);
let stats = app.step(Duration::from_secs_f32(1. / 60.));
```

- **Step order:** `Startup` (once, cleared) → `PreUpdate` → `FixedUpdate × stats.fixed_steps` → `Update` → `PostUpdate` → `scene.update_world()` → `Extract`. Returns `FrameStats { fixed_steps, clamped, skipped_ticks, transforms }`. `app.run(stage)` runs one stage only (no clock/sync).
- **Schedule:** `Schedule::new(fixed, max_delta, max_steps)` (default `1/60s, 250ms, 8`; `0` disables fixed ticks; remainder in `app.remainder`).
- **Clock:** `world.time.{delta, delta_seconds, elapsed, frame, tick, alpha, simulation_tick}()`. With `time` feature, scale wall Δt via `app.time_scale` (`TimeScale` in `core.md`).
- **Hooks & plugins:** `impl Hook { type Data<'a> = ... }` → `app.on::<H>(prio, |w, d| ...)` / `emit` / `off`; `app.add_plugin(p)` runs once per concrete type (closures implement `Plugin`).
