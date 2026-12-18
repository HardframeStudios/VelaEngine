# App & frame loop

New dependency → from the app root (`crates.io/vela` ≠ VelaEngine):
```sh
git clone --depth 1 https://github.com/HardframeStudios/VelaEngine vendor/vela
cargo add --path vendor/vela
```
Already using Vela? Keep the existing source. Add e.g. `features = ["gameplay"]` to the `vela` dependency.

1. `App::new()` owns `world.scene`, resources + schedule, **not** the window, event loop or renderer. Desktop → `vela::winit`; GPU → `vela::gpu::wgpu`. See `vendor/vela/examples/studio.rs`.
2. Global state → `app.world.resources.insert(game);` Per-object → `app.world.scene.insert(id, health)?;` Systems → `app.add_system(Stage::FixedUpdate, Game::tick);` (`fn tick(w: &mut World)`). Lower `add_system_at` priority first. `add_plugin` installs once per type.
3. Window events → **one** `app.step(dt)` (`Duration`) **or** [Inspector::update](devtools.md) → render [scene](scene.md) → `queue.present(frame)`. `app.run(stage)` runs only that stage.
4. Startup once → PreUpdate → FixedUpdate × 0…N → Update → PostUpdate → world sync → Extract. `w.time.delta_seconds()` = fixed Δt only inside fixed stage; `w.time.alpha()` interpolates poses.
5. `FramePacer`: vsync → redraw; uncapped → `about_to_wait`. W×H=0 → skip; Lost/Outdated → reconfigure; Timeout/Occluded → `starved`.
