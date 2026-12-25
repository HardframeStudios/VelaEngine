# Optics: Analytic `Dielectric` Lenses, Transmission & Caustics

Features: `transmission` (`gpu,hdr`, `Dielectric`); add `rough-transmission`, `dispersion`, `iridescence`, `volume-scattering`, `transmission-shadows`, `caustics`, or umbrella `optics`.

## Math & Invariants

- **`Dielectric` is an analytic unit sphere** deformed by the node's full world transform (including nonuniform scale; no mesh/tessellation). Non-finite or singular transforms are skipped.
- **No recursive lens-on-lens refraction:** samples 1 pre-lens HDR snapshot at `probe_distance >= 0`; max 4 internal boundary exit tests; single-scatter only. Drawn after opaque, before transparents/post.
- **Beer–Lambert & Fresnel:** `attenuate(color, d)` sets `absorption = -ln(clamp(color, 1e-6..1)) / max(d, 1e-6)` (inverse world units, not tint); `extinction() = absorption + scattering`; `R = ((ior - 1) / (ior + 1))^2`; `direct() = transmission * (1 - R)^2`.
- **Activation:** requires `hdr.enabled && stage_enabled(STAGE_HDR) && debug_view == Lit` AND ≥1 lens, `panorama`, or `sky`. `pipe.optics.enabled = false` stops lens extraction only (clear `panorama`/`sky` to disable the pass). With `rough-transmission` + `mip-blur`, any lens with `roughness > 0.0` automatically enables `settings.hdr.hdr_blur_mips = true` (allocating the HDR mip pyramid).
- **Limits:** `transmission-shadows` supports directional sun only, first **16** visible casters (`casts_shadow == true`); `caustics` requires directional sun (`dir.y > 0`, `radiance.max_element() > 0.`) and `lens.material.focus > 0.` onto 1 horizontal plane `Receiver { y, resolution /* 4..256, mult of 4, def 64 */, albedo /* def 0.5 */ }`, `O(res^2)` photons/lens.

## Defaults, Clamps & Scene Setup

```rust
// Dielectric defaults (clamps): ior=1.5 (1..4), transmission=1 (0..1), roughness=0 (0..1),
//   absorption=ZERO, casts_shadow=true, focus=0 (0..1), dispersion=0 (0..20, 20/Abbe),
//   film_ior=1.35 (1..4), film_nm=0 (0..10000), scattering=0, anisotropy=0 (-0.95..0.95)
use vela::{lighting::STAGE_HDR, optics::photons::Receiver, prelude::*};

pipe.settings.set_stage(STAGE_HDR, true);
pipe.settings.hdr.enabled = true;
// pipe.optics.panorama = Some(equirect_view); // + pipe.optics.gain (scales panorama only)
// pipe.optics.sky = Some(vela::optics::gpu::SkyPass { pipeline, group }); // reverse-Z-far sky: CompareFunction::Equal, 4-vertex strip
pipe.optics.probe_distance = 5.;
let glass = Dielectric { ior: 1.52, roughness: 0.08, dispersion: 1.8, film_ior: 2.1, film_nm: 385., focus: 0.5, ..Default::default() }
    .attenuate(Vec3::new(0.57, 0.88, 0.98), 2.);
scene.add("lens").at(0., 1., 0.).scale(Vec3::splat(0.4)).with(glass);
pipe.optics.receiver = Some(Receiver { y: 0., resolution: 96, albedo: 0.24 }); // caustics
// Diagnostics: pipe.optics.{lenses, visible, photons, focusing, active}
```

- **Low-level (`vela::optics::{Lens, GpuLens, gpu}`):** `Lens::new(world, mat)` → `lens.shadow(sun, redirect)` / `lens.gpu(clip)` → `gpu::Renderer::new(&dev, size).encode_targets(...)`.
