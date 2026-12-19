# Environment lighting, sky & exposure

Use [LightingPipeline](lighting.md) with `devtools,lighting,ibl,post`. Three independent controls:

| Desired change | API | What stays unchanged |
| --- | --- | --- |
| Move highlights and cast shadows | `DirectionalLight` position and target | Background and probe direction |
| Change surface fill and reflections | `HemisphereLight` **or** `pipe.renderer.set_environment` | Visible sky, direct lights |
| Change empty pixels | `scene.background`, or [volumetric sky](atmosphere.md) when active | Surface IBL |

For a rotating sun, update the light **and** any directional feature in the environment. Keep a high-energy sun disk out of the probe if the directional light already represents it. A sky texture for reflections is not a skybox.

## Generate a three-color sky

`vela::lighting::ibl::Probe::bake` takes linear RGB, not display bytes. Row-major equirectangular input: +Y up, −Z at center, +X at u=.75. This gradient is symmetric around Y, so yaw won't change it. Use `examples/shared/outdoors.rs::skylight` for a directional glow.

```rust
use vela::{glam::Vec3, lighting::ibl::Probe};

fn sky(zenith: Vec3, horizon: Vec3, ground: Vec3) -> Option<Probe> {
    let mut pixels = Vec::with_capacity(128 * 64);
    for row in 0..64 {
        let y = (std::f32::consts::PI * (row as f32 + 0.5) / 64.).cos();
        let pole = if y >= 0. { zenith } else { ground };
        let rgb = horizon.lerp(pole, y.abs()).to_array();
        pixels.extend(std::iter::repeat_n(rgb, 128));
    }
    Probe::bake(&pixels, [128, 64], 32, 64)
}
```

Install once on the lit renderer. Inside the [lit scene](lighting.md), with `anyhow` for error reporting:

```rust
let probe = sky(Vec3::new(0.12, 0.25, 0.55), Vec3::splat(0.4), Vec3::splat(0.06))
    .ok_or_else(|| anyhow::anyhow!("invalid sky panorama"))?;
anyhow::ensure!(pipe.renderer.set_environment(&queue, Some(&probe)), "invalid probe");
pipe.renderer.environment.set_orientation(&queue, 0., 0.8); // yaw radians, gain
```

- `bake(pixels, [width,height], face_size, samples)` needs exactly `width × height` finite pixels, nonzero dimensions, power-of-two face size ≤2048 and 1…65536 samples. Cache by source content and bake parameters. [Baked assets](materials.md) can also supply the environment.
- Diffuse comes from nine spherical harmonic coefficients. `probe.irradiance_over_pi(Vec3::Y)` estimates upward diffuse lighting **before** gain and material; compare with `-Vec3::Y`. Don't divide by π again. Specular samples GGX-filtered cube mips by roughness. AO attenuates indirect lighting; [SSR](atmosphere.md) can replace part of the reflection.
- `set_environment` uploads and resets yaw/gain to 0/1. `set_orientation` updates just 16 bytes and does nothing without an installed probe. Gain **0** keeps the probe active with zero contribution. `set_environment(&queue, None)` restores hemisphere lighting. Extra hemispheres won't brighten an installed probe's surface response.
- For an indoor transition, use `gain = outdoor_gain × (1 + t × (indoor_ratio − 1))` with `t` in 0…1. This affects **all** surfaces in that view, including the exterior seen through a doorway. It is not a local probe volume. For spatially varying samples see [custom passes](embedding.md).

## Choose a consistent brightness scale

Vela takes **linear RGB × intensity**, not lux, lumens or a camera EV field. Use one world unit per meter for the following optional photometric convention. Pick a fixed reference EV `E₀` for the scene. With camera gain `2^(−EV100)/1.2`, factor out `k = 2^(−E₀)/1.2` to keep scene values in a useful range:

| Input | Value passed to Vela |
| --- | --- |
| Directional illuminance on a perpendicular surface | `DirectionalLight` intensity = `lux × k` |
| Point luminous intensity | `PointLight` intensity = `candela × k`; isotropic candela = `lumens / (4π)` |
| Spot on-axis intensity | `SpotLight` intensity = `peak_candela × k`. Total lumens alone require a beam distribution. The cone attenuates, it doesn't renormalize power. |
| Linear environment and emissive radiance in the same units | Scale by `k` once, not again if already normalized. Hemisphere colors represent diffuse fill, not lux. |
| Camera | `pipe.settings.exposure = (reference_ev - camera_ev).exp2()` for `f32` values; `pipe.settings.hdr.exposure = 1.` |

Example: `E₀=14`, 100,000 lux → intensity ≈5.09. At EV100 14 the multiplier is 1; at 15 it is 0.5. Leave the lights unchanged when changing the camera. This is a **chosen scale**, not a built-in conversion. Without measured inputs, start with the [reference scene](lighting.md) and adjust relative stops.

## Measure one contribution at a time

1. Lock camera, resolution and output transfer. Use a rough neutral nonmetal and a glossy surface. Enable `pipe.enable_post(vela::post::PostSettings::linear())` once with HDR and `DebugView::Lit`. This disables metering, filmic compression, bloom and temporal feedback. An sRGB target still encodes and clips: compare **unclipped linear** values, not byte ratios.
2. With indirect, emission, fog and shadows off, check the sun-facing surface, then one lamp at two distances well inside its range. For a zero-intensity sun, diagnose other terms instead of moving it. A black first visible sun still occupies the directional slot.
3. Isolate the hemisphere or probe. Inspect upward, downward and glossy surfaces, then move inside. Restore shadows, AO, fog and transparent objects separately. Finally restore [post and metering](post.md), reset history on cuts and warm both views equally.
4. The built-in fused lighting resolve floors exposure at `0.01`. Active post uses linear HDR instead, with its own meter and compensation; don't apply the exposure twice. Check `src/lighting.rs`, `crates/vela-lighting/src/{gpu_ibl,gpu_upload}.rs` and `tests/gpu/advanced_lighting.rs`.
