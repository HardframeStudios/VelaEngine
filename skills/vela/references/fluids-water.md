# Fluids, 3D SPH `Liquid`, Spatial Hash & Water

Features: `fluid` (2D MAC `Fluid`), `liquid` (3D PBD/SPH `Liquid`), `gpu-liquid` (`LiquidPass`), `liquid-surface` (`LiquidSurface`), `water` (`Water`), `ripples` (`Ripples`), `droplet` (`Droplet`), `gpu-water` (`WaterPatch`), `hdr-water` (`HdrWaterPass`). Bundle: `pelagia`.

## Formulas & Invariants

- **Kernel & hash geometry:** cell width & cutoff `h = 2 * spacing`; pairs are unordered (`a != b`, no `b < a` ordering guarantee) with `|p_a - p_b|^2 < h^2`. CFL stability: `max_speed * dt < spacing`.
- **No world bounds:** enforce domain/collider projection on `liquid.parcels` after each step.
- **Pair buffer never auto-grows:** initial cap = `32 * capacity`; overflow increments `liquid.dropped_pairs`. Reserve `liquid.pairs.try_reserve(dropped)` and re-hash when exact pairs matter.
- **`neighbors()` hashes `scratch[i].predicted`; call `refresh_neighbors()` outside `step()`** (copies `parcels[i].position -> scratch[i].predicted` first).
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

## Standalone 3D Spatial Hash (Swarms / PBD Chains)

For large/unbounded point swarms or PBD chains without SPH fluid state, prefer **`vela::physics::spatial_hash::SpatialHash3D`** ([physics.md](physics.md)) — SIMD-accelerated, zero steady-state allocations, and unbounded coordinates.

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
- **`LiquidPass` (`gpu-liquid`):** `LiquidPass::new(&device, format, wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 }, cap) -> Option<Self>` (`absorption: (0.83,0.29,0.11)`, `ior: 1.333`, `shutter: 0.`), `resize`, `upload`/`upload_layers`, `accumulate(&mut enc, &depth)`, `draw(&mut pass)`.
- **Outdoor vs Indoor Water:** `WaterPatch` (`gpu-water`) and `LiquidPass` (`gpu-liquid`) are outdoor LDR sky/sun shaders (opaque/sky-lit). For **indoor / physically-lit linear-HDR water**, use **`HdrWaterPass`** (`hdr-water`, `vela::lighting::{HdrWaterPass, HdrWaterConfig}`) inside `LightingPipeline::render_captured_with_effects` via `pipe.draw_water_hdr(&mut pass, &queue, enc, list, cfg)`: snapshots `hdr_texture` for depth-safe refraction & SSR, evaluates Group 0 clustered/area lights + local shadows, modulates Beer-Lambert scatter by actual scene light (pitch-black indoors with zero lights), and optionally reads an `R32Float` `Ripples` heightfield (`upload_ripples(&device, &queue, width, height, &heights)`).
- **SIMD 2D Shallow-Water `Ripples` (`ripples`):** `Ripples::new(width, height, spacing, depth) -> Option<Self>` uses a 1-cell halo (`stride = width + 2`, `rows()` yields `height` interior rows; `max_elevation()`). `splash(point: Vec2, radius, speed) -> bool` returns `false` (no-op) on out-of-bounds or invalid `radius <= 0` and skips solids; `step(dt) -> u32` substeps CFL-safely and returns `0` (no-op) when required substeps exceed `256`. Interior wall obstacles: call `set_solid_mask(&[u8])` (non-zero = solid, Neumann reflecting boundary, branchless 1-stream SIMD NEON/AVX2/SSE2 stencil with zero unmasked overhead; `clear_solid_mask()`, `is_solid(x, y)`). Zero-alloc upload helpers: `pack_interior(&mut [f32])` (for `R32Float` GPU textures) and `write_water_cells(&mut [[f32; 4]])` (for `WaterPatch::cells`).
- **Outdoor Water & 2D MAC:** `Water` (≤8 Gerstner waves) + `WaterPatch::new(&device, format, [w,h], spacing) -> Option<Self>` (`cells: Vec<[f32; 4]>` = `[y, vy, dye, foam]`, `sides: bool`), `upload(&queue, &list, &water, t, dynamic)`, `draw(&mut pass)`. `Fluid::new(nx, ny, dx)` = 2D MAC grid.
