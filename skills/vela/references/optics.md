# Analytic glass (`transmission`)

`Dielectric` transforms a unit sphere by the full node transform, including nonuniform scale. No mesh is required. Singular or nonfinite transforms are skipped. The pass runs after opaque geometry and before transparency and post. It samples one HDR snapshot, not recursive lens-on-lens refraction.

- Enable HDR, `STAGE_HDR` and `DebugView::Lit`. A lens, panorama or sky activates the pass. `pipe.optics.enabled = false` disables lens extraction only; clear `panorama` and `sky` to stop the entire pass.
- `probe_distance` is nonnegative. Offscreen rays use the panorama or hemisphere, not the IBL probe. Panorama `gain <= 0` selects hemisphere fill, not black.
- `attenuate(color, d)` sets absorption to `-ln(clamp(color, 1e-6, 1)) / max(d, 1e-6)`. `extinction()` adds nonnegative absorption and scattering. `direct()` uses `transmission * (1 - R)^2` with `R = ((ior-1)/(ior+1))²`, IOR clamped to `[1,4]`, transmission to `[0,1]`.

## Full example (`optics`)

`dispersion` adds dispersion, `iridescence` film IOR and thickness, `volume-scattering` scattering and anisotropy, `caustics` focus and receiver. `optics` includes these, not `mip-blur`.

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

- `rough-transmission` + `mip-blur`: positive lens roughness requests HDR blur mips for that frame only. Explicit scheduling may override allocation.
- `transmission-shadows` uses directional sunlight. The first 16 eligible shadow casters in component order consume the budget **before** the positive-focus test. Caustics require `casts_shadow`, positive focus, sun direction Y > 0 and positive radiance. One horizontal receiver; resolution rounds up to a multiple of 4 within 4–256. Cost scales with resolution squared.
- `vela::optics::Lens::new(world, material)` and `lens.gpu(clip)` return `Option`; the second can reject offscreen lenses.
