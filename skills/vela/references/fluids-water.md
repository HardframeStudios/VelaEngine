# Fluids, 3D SPH `Liquid`, Spatial Hash & Water

Features: `fluid` (2D MAC `Fluid`), `liquid` (3D PBD/SPH `Liquid`), `gpu-liquid` (`LiquidPass`), `liquid-surface` (`LiquidSurface`), `water` (`Water`), `ripples` (`Ripples`), `droplet` (`Droplet`), `gpu-water` (`WaterPatch`), `hdr-water` (`HdrWaterPass`), `hdr-liquid` (`HdrLiquidResolve`). Bundle: `pelagia`.

## Formulas & Invariants

- **Kernel & hash geometry:** cell width & cutoff `h = 2 * spacing`; pairs are unordered (`a != b`, no `b < a` guarantee) with `|p_a - p_b|^2 < h^2`. CFL stability: `max_speed * dt < spacing`.
- **No world bounds:** enforce domain/collider projection on `liquid.parcels` after each step.
- **Acceleration callback:** `step`/`step_with_parcel` call it once per parcel with `position` half a step ahead, so throws do not depend on `dt`. `Parcel::velocity` of still water reads about `g * dt / 2` downwards; allow for it in foam or sleep thresholds.
- **Pair buffer never auto-grows:** initial cap = `32 * capacity`; overflow increments `liquid.dropped_pairs`. Reserve `liquid.pairs.try_reserve(dropped)` and re-hash when exact pairs matter.
- **`neighbors()` hashes `scratch[i].predicted`:** call `refresh_neighbors()` outside `step()` (copies `parcels[i].position -> scratch[i].predicted` first).
- **Depth and step:** pressure climbs a few layers in a step, so deep water of small parcels stands too low: eight layers lose 14 % of their height at `dt = 0.6 * spacing / sqrt(g * depth)`, 30 % without the 0.6. Take substeps by that number; a count by the largest speed, as for jets, does not see still water.
- **`LiquidPass::upload_layers`** returns `false` on ortho views (`view.parallel.is_some()`), empty slices, or capacity overflow.

## Structs & Tagged 3D Liquid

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

- **Tables:** leave `csr_*` and `sx`…`sorig` to `step`/`refresh_neighbors`. Tables of different lengths are started anew; changed `csr_counts`/`csr_non_empty` that lose a parcel panic.
- **`liquid::scan_liquid_pure`** panics if the range does not fit the slices. In a hot loop that has checked its ranges, call `unsafe scan_liquid_pure_unchecked`.

## Standalone 3D Spatial Hash (Swarms / PBD Chains)

For large or unbounded point swarms without SPH state, prefer `vela::physics::spatial_hash::SpatialHash3D` (zero steady-state allocs, unbounded coords). For bounded `Liquid`-backed hashing:

```rust
let mut hash = Liquid::new(n, radius * 0.5).ok_or("hash")?; // h = 2 * spacing = radius
hash.parcels.clear();
for (i, &pos) in positions.iter().enumerate() {
    hash.parcels.push(Parcel { position: pos, velocity: Vec3::ZERO, tag: i as u64 });
}
hash.refresh_neighbors();
if hash.dropped_pairs > 0 { let _ = hash.pairs.try_reserve(hash.dropped_pairs); hash.refresh_neighbors(); }
for pair in &hash.pairs { /* pair.a, pair.b within radius */ }
```

## Surface Mesh, GPU Splat & Water

- **`LiquidSurface` (`liquid-surface`):** `LiquidSurface::new(samples, cells, quads)` (`threshold: 0.55`, `dx = 0.78 * spacing`, `R = 2.4`), `rebuild(&liq) -> bool`, outputs `vertices`/`triangles`.
- **`LiquidPass` (`gpu-liquid`, `vela::gpu::liquid::LiquidPass`):** `LiquidPass::new(&device, format, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, cap) -> Option<Self>` (`absorption: (0.83, 0.29, 0.11)`, `ior: 1.333`, `shutter: 0.`), `resize`, `upload`/`upload_layers`, `accumulate(&mut enc, &depth)`, `draw(&mut pass)`.
- **Indoor linear-HDR water (`hdr-water`, `vela::lighting::{HdrWaterPass, HdrWaterConfig, HdrWaterWave}`):**
  - Construct via `HdrWaterPass::new(&device, &pipe.renderer.lit_bgl)` and invoke `pipe.draw_water_hdr(&mut pass, &queue, enc, list, HdrWaterConfig)` inside `effects`.
  - Group 0 lighting + `STAGE_HEIGHT_FOG` + `HdrExtraSpot`, 4 Gerstner `HdrWaterWave`s combined additively with capillary micro-ripples (`wave_amp`/`wave_freq`) + TAA distance fade, sliding bilinear `Ripples` patch rect (`ripple_origin`, `ripple_spacing`, `ripple_edge_fade_cells`, `set_shared_ripples`), `ColorWrites::COLOR` (preserves HDR alpha), `roughness` floor `0.02`, shoreline fade/meniscus, configurable SSR knobs, upward-weighted `ceiling_bounce`, optional `cull_frustum` (skips full-res HDR copy when off-screen via `basin_bounds()`), and a 2-slot dual-camera cache.
- **Indoor linear-HDR SPH liquid (`hdr-liquid`, `vela::lighting::{HdrLiquidResolve, HdrLiquidConfig}`):**
  - Construct via `HdrLiquidResolve::new(&device, &pipe.renderer.lit_bgl)` and call `pipe.draw_liquid_hdr(&mut liquid_pass, &mut hdr_resolve, &queue, enc, list, HdrLiquidConfig)` inside `effects` (Group 0 lighting + `ColorWrites::COLOR`).
  - **Default absorption trap:** `HdrLiquidConfig::default().absorption` is deep crimson `[0.35, 5.5, 6.5]` (not clear water like `LiquidPass`'s `[0.83, 0.29, 0.11]`). Override `absorption` for clear water or colored fluids.
- **Water after `scene.rebase_origin`:** waves depend on scene coordinates. Call `shift_origin(old_origin - new_origin)` once on `Water`, `WaterPatch` and a kept `HdrWaterConfig` instead of moving `level`/`origin` yourself; add the same to `Ripples::origin`.
- **2D Shallow-Water `Ripples` (`ripples`):** `Ripples::new(width, height, spacing, depth) -> Option<Self>` uses a 1-cell halo (`stride = width + 2`, `rows()` yields `height` interior rows; `max_elevation()`).
  - `splash(point: Vec2, radius, speed) -> bool` returns `false` on out-of-bounds or `radius <= 0` and skips solids; `step(dt) -> usize` substeps CFL-safely and returns `0` when required substeps exceed `256`.
  - Sliding patches: `ripples.shift_cells(dx, dy)` shifts elevation, velocity, and solid masks in place (zero alloc) and recomputes 4-neighbor degrees.
  - Obstacles & uploads: `set_solid_mask(&[u8])` (non-zero = solid, Neumann boundary; `clear_solid_mask()`, `is_solid(x, y)`), `pack_interior(&mut [f32])` (`R32Float`), and `write_water_cells(&mut [[f32; 4]])` (`WaterPatch::cells`).
- **Outdoor LDR Water & 2D MAC:** `Water` (≤8 Gerstner waves) + `vela::gpu::effects::WaterPatch::new(&device, format, [w, h], spacing) -> Option<Self>` (`cells: Vec<[f32; 4]>` = `[y, vy, dye, foam]`, `sides: bool`), `upload(&queue, &list, &water, t, dynamic)`, `draw(&mut pass)`. `Fluid::new(nx, ny, dx) -> Option<Self>` = 2D MAC grid.
