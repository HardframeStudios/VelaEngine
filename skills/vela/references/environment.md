# Image-based lighting (`ibl`)

`vela::lighting::ibl::Probe` is CPU-side. Add `gpu` for `gpu_ibl`, `LitRenderer` and `LightingPipeline`. A probe replaces hemisphere fill, **not** the sky background.

## Bake and install

`Probe::bake` takes `w * h` finite linear RGB pixels in equirectangular order, a power-of-two face size up to 2048 and `1..=65536` samples. `probe.irradiance_over_pi(n)` already divides by π.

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

`set_environment` resets yaw and gain to 0 and 1. A malformed mip chain returns false and preserves the previous environment. Gain 0 keeps a black probe active; pass `None` to restore hemisphere fill.

## More than one probe

- Allocate `1..=min(16, max_texture_array_layers / 6)` cubes with a common `EnvironmentLayout { size, format, mips }`. `renderer.set_environments(&queue, &data)?` rejects an empty slice. `asset.environment()?` returns `Option<EnvironmentData<'_>>` (`asset`, `textures`, `ibl`).
- For incremental writes use `renderer.install_environment(Environment::new(&device, layout, places)?)` and `renderer.environment.write(&queue, slot, &data)?`. `gpu_ibl::with_probe(&probe, |data| …)` returns `Option<T>`; write inside the closure because `data` is temporary.
- `mesh.with_environment(id)` selects a `u8` slot for diffuse and reflection, default 0. Empty slots use hemisphere fill. No parallax or cross-blending. Decals, crawlers, liquid and water use slot 0.
- Slot APIs take `u32`. `environment.set_orientation(&queue, yaw_rad, gain)` affects slot 0 only. `set_orientation_of(&queue, slot, yaw_rad, gain)` ignores empty slots and clamps gain nonnegative. A gain transition affects only objects using that slot.

## Optional photometric convention

For one world unit per metre choose `k = 2^(-reference_ev) / 1.2`. Sun intensity = lux × k, point intensity = lumens × k / (4π), spot intensity = peak candela × k. Set `settings.exposure = (reference_ev - camera_ev).exp2()` and `settings.hdr.exposure = 1`. The fused resolve floors their product at 0.01; post receives the unfloored product.
