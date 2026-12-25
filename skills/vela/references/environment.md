# Environment: IBL `Probe` & Photometric Brightness Scale

Features: `ibl` (`hdr`, `vela::lighting::ibl::Probe`). Atmospheric fog/SSR → [atmosphere.md](atmosphere.md); post → [post.md](post.md).

## Math & Invariants

- **IBL replaces hemisphere fill (not background pixels):** `set_environment(&queue, Some(&probe))` resets yaw/gain to `0 / 1`; `set_orientation(&queue, yaw_rad, gain)` updates 16 B. Gain `0` keeps probe active (black indirect); pass `None` to restore `HemisphereLight` fill.
- **Several environments** (sky outside, a room inside): up to `MAX_ENVIRONMENTS = 16` cubes of one size, format and mip count in one array, no further binding. `mesh.with_environment(id)` picks one (default 0) for its diffuse light and reflection: opaque, `Blend`/`Glass`, virtual geometry; a surface seen in SSR keeps its own. No blending between them, no parallax. A place without an environment = hemisphere fill. Decals, crawlers, liquid and water take environment 0.
  - All at once: `renderer.set_environments(&queue, &[sky, room])?` with `EnvironmentData` from `asset.environment()?` or `gpu_ibl::with_probe(&probe, |data| ..)`.
  - As files arrive: `renderer.install_environment(Environment::new(&device, layout, places)?)`, then `renderer.environment.write(&queue, id, &data)?` at any time (also over an old one: only its objects change, bind groups stay); `.remove(&queue, id)`; `.set_orientation_of(&queue, id, yaw, gain)` (`write` resets to `0 / 1`). `set_environment` replaces all by one.
  - `Instance::emission_roughness[3]` = `±(roughness + 2·id)`: read `Instance::roughness()`, in a custom shader `mod(abs(glow.w), 2.0)`.
- **Equirectangular layout:** `+Y` up, `−Z` center (`u = 0.5`), `+X` at `u = 0.75`. `Probe::bake(&pixels, [w, h], face_size, samples)` requires `w*h` finite RGB, Po2 `face_size <= 2048`, `samples in 1..=65536`. `probe.irradiance_over_pi(n)` returns pre-divided diffuse irradiance (don't divide by `π` again).
- **Indoor transition:** `gain = outdoor_gain * (1 + t * (indoor_ratio - 1))` (`t in 0..1`) scales the whole view globally (not a local probe volume).
- **Optional EV100 photometric convention (`1 unit = 1 m`, fixed ref `E_0`, `k = 2^(-E_0) / 1.2`):**
  - Sun `DirectionalLight.intensity = lux * k` (e.g. `E_0=14`, `100_000 lux -> 5.09`)
  - `PointLight.intensity = cd * k` (`cd = lumens / (4π)`) · `SpotLight.intensity = peak_cd * k`
  - Camera stop: `pipe.settings.exposure = (reference_ev - camera_ev).exp2()` (`hdr.exposure = 1.`); leave `exposure = 1.` when `PostProcessor` owns exposure (fused resolve floors exposure at `0.01`).

## Procedural Sky `Probe` Recipe

```rust
use vela::{glam::Vec3, lighting::ibl::Probe};

fn sky(zenith: Vec3, horizon: Vec3, ground: Vec3) -> Option<Probe> {
    let mut px = Vec::with_capacity(128 * 64);
    for r in 0..64 {
        let y = (std::f32::consts::PI * (r as f32 + 0.5) / 64.).cos();
        let pole = if y >= 0. { zenith } else { ground };
        px.extend(std::iter::repeat_n(horizon.lerp(pole, y.abs()).to_array(), 128));
    }
    Probe::bake(&px, [128, 64], 32, 64)
}
let probe = sky(Vec3::new(0.12, 0.25, 0.55), Vec3::splat(0.4), Vec3::splat(0.06)).ok_or("sky")?;
pipe.renderer.set_environment(&queue, Some(&probe));
pipe.renderer.environment.set_orientation(&queue, 0., 0.8); // yaw rad, gain
```
- **Isolate when measuring:** start with `pipe.enable_post(PostSettings::linear())`, `DebugView::Lit`, unclipped linear values; verify sun → 1 lamp → IBL/fill → shadows/AO/fog → restore post.
