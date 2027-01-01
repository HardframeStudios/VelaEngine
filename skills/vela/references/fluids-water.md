# Fluid simulation and water rendering

`fluid` provides a 2D MAC grid (`Fluid::new(nx, ny, dx) -> Option<Self>`). `liquid` provides 3D parcels. `water` provides a surface with up to eight Gerstner waves. `hdr-water` enables neither `ripples` nor `gpu-water`.

## Tagged parcels (`liquid`)

`Liquid::new(capacity, spacing)` returns `Option<Liquid>`. `ball` returns the number inserted and rolls back the whole insertion if capacity runs out. Use `step_with_parcel` to distinguish coincident parcels by tag. Apply domain and collider projection yourself.

```rust
// Parcel { position: Vec3, velocity: Vec3, tag: u64 }
// Pair   { a: usize, b: usize, gradient: Vec3, weight: f32 }
// Liquid { parcels, scratch, buckets, pairs, spacing, iterations: 3, viscosity: 0.085, cohesion: 6., dropped_pairs }
use vela::fluid::{Liquid, liquid::Parcel};
use vela::prelude::*;

let mut liq = Liquid::new(1024, 0.08).ok_or("liquid")?;
liq.ball(Vec3::new(0., 1.2, 0.), 0.25, Vec3::ZERO, /*tag*/ 1);
liq.step_with_parcel(dt, |p| { // use step_with_parcel (not step) when coincident parcels have different tags
    Vec3::NEG_Y * 9.81 + if p.tag == 1 { (target - p.position) * 6. } else { Vec3::ZERO }
});
for p in &mut liq.parcels {
    if p.position.y < 0.05 { p.position.y = 0.05; p.velocity.y = p.velocity.y.max(0.); }
}
```

- Keep `max_speed * dt < spacing`. The acceleration callback sees a half-step-ahead position. Resting water can show downward speed near `g * dt / 2`.
- `refresh_neighbors()` after edits or compaction; `neighbors()` alone uses predicted positions. Unordered pairs have squared distance below `(2 * spacing)²`. The pair buffer starts at `32 * capacity`, does not auto-grow and reports `dropped_pairs`. Reserve missing capacity and refresh when exact pairs matter.
- For standalone point swarms use `vela::physics::SpatialHash3D` (`spatial`, not enabled by `liquid`).
- `liquid-surface`: publish `LiquidSurface::vertices` and `triangles` only if `surface.rebuild(&liq)` succeeds. Invalid inputs or exhausted budgets return false.

## GPU liquid

`gpu-liquid`: `vela::gpu::liquid::LiquidPass::new(&device, format, extent, capacity)` returns `Option`. `upload_layers` rejects orthographic views, no layers, invalid neighbor indices or capacity overflow. A nonempty slice of empty liquids succeeds with zero instances.

`hdr-liquid`: create `HdrLiquidResolve::new(&device, &pipe.renderer.lit_bgl)`. Inside the HDR effects callback upload before drawing; `draw_liquid_hdr` does not upload parcels. For clear water override both crimson absorption `[0.35, 5.5, 6.5]` and red scatter `[0.28, 0.015, 0.015]`.

```rust
if liquid_pass.upload(&queue, list, &liq) {
    pipe.draw_liquid_hdr(&mut liquid_pass, &mut resolve, &queue, enc, list, config);
}
```

## Ripples and surface passes

- `ripples`: `Ripples::new(width, height, spacing, depth)` returns `Option`. A one-cell halo makes stride `width + 2`. `splash(point, radius, speed)` skips solids, rejects nonfinite values, nonpositive radii and footprints without fluid. Minimum effective radius is two cells. `step(dt)` returns 0 if it would need more than 256 substeps.
- `shift_cells(dx, dy)` moves the origin and shifts the field. Refresh the obstacle mask with `set_solid_mask(&mask)` because newly exposed cells start as fluid. `write_water_cells` preserves dye and foam.
- `gpu-water`: `vela::gpu::effects::WaterPatch::new(&device, format, [w, h], spacing)` returns `Option`. `cells` store `[y, vy, dye, foam]`. Use `upload(&queue, &list, &water, t, true)` for initial or changed cells; false skips their upload. Then `draw(&mut pass)`.
- `hdr-water`: create `HdrWaterPass::new(&device, &pipe.renderer.lit_bgl)`. Use `ripples.pack_interior(&mut heights)` then `pass.upload_ripples(&device, &queue, width, height, &heights)` or `pass.set_shared_ripples(view, generation)`. Call `pipe.draw_water_hdr(&mut pass, &queue, enc, list, config)` inside HDR effects.
