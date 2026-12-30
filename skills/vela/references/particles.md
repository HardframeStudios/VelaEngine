# Particles, Granular Flow, Velocity Sprites, Aetherloom & GPU Particles

Features: `particles` (CPU `Pool`), `particle-sprites` (`gpu::effects::{Sprites, Stream, SpriteMode, SpriteLight, SpriteSpot}`), `aetherloom` (`vela::aetherloom`, inside `vela-particles`), `gpu-particles` (`particles::{Pipeline, Particles, Emitter, ParticleBlendMode}`).

## Granular surfaces (`sand`, `gpu-sand`)

- `vela::sand::StaticSand::new(grid, |xz| (metres, Kind::Sand.grain(shade_u8)))` builds a heightfield, one packed `i32` per column (1/1024 pitch elevation quantum). `Grid::default()` is closed; `Grid::globe(even_columns, radius)` wraps longitude. `Topology::Sector { meridians, datum, chart }` makes a closed, finer window with heights packed relative to `datum`. Use `Chart::Geographic` normally, `Chart::Polar` near the poles and `grid.reproject(xz, target_chart)` between them. `sample(xz)` interpolates triangles. Single-valued relief, not overhangs or buried strata.
- `DynamicSand::new(bed, Mixture::default())` adds a mobile layer. Configure each `mix[kind]` by diameter range (metres; aggregates for soil), cohesion, repose/sliding angles, albedo and glint. Share that mixture with the renderer. `deposit` returns accepted integer units (`grid.unit_volume()` m³ each on the unrolled grid); `land` also routes excess downhill. Call `step(visit_budget, |slide| …)` on fixed ticks until `frontier.is_empty()`. `freeze()` consumes the solver and keeps its surface without copying.
- `Rain::with_capacity(n)` coalesces flight into volume parcels. Call `emit(grid, &mut pour, dt)` then `advance(&mut field, dt, callback)` with the same seconds. `advance` returns rejected ceiling overflow, not landed mass.
- `vela::gpu::sand::SandPass`: capacity 0 for static; `prepare` before the reverse-Z pass with `SandFrame { dirty: field.take_dirty(), … }` (unchanged `Patch::default()`), then `draw`. Light cache updates on changed patches or key-light motion. For a replacement surface invalidate `cached_light`. `GrainPacket` seeds expand on the GPU, independently of physical mass.
- `pass.layer(device, grid)` reuses pipelines and the packet buffer for another surface; only one shared pass may have a non-empty stream per submission. `Spray.shutter` (seconds) stretches flying grains along their projected motion. For wind ripples, set `SandStyle.wind` and a positive `ripple_pitch` (metres). `SandStyle.mip_bias` controls procedural detail filtering in octaves (+1 doubles the pixel footprint); it requires no post-process or extra textures.
- The globe culls invisible strips and morphs to a coarser grid as the projected pitch falls below `SandStyle.cell_pixels` (0 keeps full resolution). This affects neither the simulation nor the cached surface. Local sectors cull at native resolution. For a moving sector over a parent surface, `SandStyle.skirt` lowers its border continuously; subtract `SectorSkirt::displacement(xz)` from probe heights to match.

## Invariants & Structs

- **`Style` lives in `vela::particles::Style` (not `gpu::effects`).** `Sprites::new` and `Particles::new` return `Option<Self>`.
- **Additive vs Lit Alpha Sprites:** `Sprites::new` renders additive HDR glow (`SpriteMode::AdditiveGlow`); `Sprites::new_alpha_lit` / `Sprites::new_with_mode` renders alpha-blended wet/dark droplets (`SrcAlpha/OneMinusSrcAlpha`, `ColorWrites::COLOR` preserving `hdr_view` alpha, directional + ambient `SpriteLight`, teardrop specular highlight). `sprites.instances: Vec<[[f32; 4]; 3]>` is public (`[[x, y, z, radius], [vx, vy, vz, shutter], [r, g, b, alpha]]`).
- **`SpriteLight` coordinate-space trap:** `SpriteLight::direction` is **view-space**, whereas `SpriteLight::spot.{position, direction}` are **world-space**. `SpriteSpot::from(HdrExtraSpot)` sets `intensity: 1.0`; `spot.range <= 0.0 || spot.intensity <= 0.0` disables the spotlight.
- **`Stream::with_targets`** supports 2 bindings (`0 = uniform`, `1 = storage`), reverse-Z `GreaterEqual`, vertex entry `"vertex"`, and default fragment entry `"fragment"`.

```rust
// CPU: Particle (48B, 16B-aligned) { position, age, velocity, lifetime, id, size, length }
//      Source { origin, shape, velocity, spread, cone_angle /* speed-preserving cone */, radial_speed, lifetime, size, length }
//      Style  { start: ONE, end: ZERO, radius: [0.04, 0.01], shutter: 0. } // scaled by Particle::{size, length}
//      Pool::new(cap, seed) -> burst(src, n), burst_ring(src, n) /* oldest-overwrite ring */, integrate(dt, acc, drag), step(dt, acc, drag), reset()
use vela::{
    gpu::{effects::{SpriteLight, SpriteMode, SpriteSpot, Sprites}, wgpu as w},
    particles::{Pool, Shape, Source, Style},
    prelude::*,
};

let mut pool = Pool::new(2048, 42);
let mut sprites = Sprites::new(&device, vela::lighting::gpu::HDR_FORMAT, 2048).ok_or("sprites")?;
let style = Style { start: Vec4::new(6., 2.5, 0.6, 1.), end: Vec4::new(1.5, 0.2, 0., 0.), radius: [0.03, 0.006], shutter: 0.016 };
pool.burst(Source { origin: muzzle, shape: Shape::Sphere { radius: 0.02 }, velocity: dir * 9., spread: Vec3::splat(2.5), lifetime: [0.08, 0.22], ..Default::default() }, 24);
pool.step(dt, Vec3::NEG_Y * 9.81, 1.5);

// Inside render_captured_with_effects `effects` hook (before post, onto screen.hdr_view + screen.depth_view):
sprites.instances.clear();
sprites.append(&pool.live, style);
sprites.upload(&queue, list);
let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
    label: Some("sprites"),
    color_attachments: &[Some(w::RenderPassColorAttachment {
        view: &pipe.renderer.screen.hdr_view, depth_slice: None, resolve_target: None,
        ops: w::Operations { load: w::LoadOp::Load, store: w::StoreOp::Store },
    })],
    depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
        view: &pipe.renderer.screen.depth_view, depth_ops: None, stencil_ops: None,
    }),
    ..Default::default()
});
// Optional spotlight on Sprites::new_alpha_lit: sprites.light.spot = SpriteSpot::from(extra_spot);
sprites.draw(&mut pass);
// Alpha-blended under TAA: Sprites::new_with_mode(.., SpriteMode::AlphaLitMask) and post.transparent = true each frame (post.md).
```

## `Aetherloom` (`aetherloom`) & GPU `Particles` (`gpu-particles`)

- **`Aetherloom` contacts:** with `Collision::Bounce`, contacts slower than `Emitter.rest_speed` (0.1 m/s) send no `Impact`: the particle lies or slides. Faster ones bounce at their moment within the tick, one per tick. Put gravity into `Emitter.acceleration`: as a `Module::Custom` it makes the height of a bounce depend on the frame rate.
- **`Aetherloom`:** `Fields` trait (`velocity`, `ceiling`, `surface -> Option<Contact>`, `sweep(from, to) -> Option<SweepContact>` for 3D raycast walls/ceilings/stairs carrying `collider_id: u32` onto `Event::collider_id` + `Event::normal`), `Module::{Vortex, Follow, Custom}`, `Collision::{Ignore, Kill, Bounce(e)}`, `Trigger::{Impact, Death}`, `Route`; `Emitter.ring_overwrite: bool` field + `emitter.burst_ring(source, count, fields) -> usize` (zero steady-state allocs).
- **GPU `Particles`:** `Pipeline::new` (additive) or `Pipeline::new_with_mode(&device, format, depth, ParticleBlendMode::{Additive, AlphaLit})` (`ColorWrites::COLOR` for `AlphaLit`). `Emitter { origin, half_extent, velocity, spread, gravity, lifetime, color, radius, emitting }` (no `Default`). `Particles::new(&device, &p, count /* 1..=1<<24 */, emitter) -> Option<Self>` → `reset(&mut enc)`, `simulate(&p, &queue, &mut compute_pass, clip /* list.view_projection().to_cols_array_2d() */, aspect, dt)`, `draw(&p, &mut pass)`. `Additive` fades the light, `AlphaLit` the opacity. With `emitting: false` both calls record nothing while no particle lives (`all_dead()`); call `simulate` every frame until then, and store 0 in `idle` after dropping its encoder.
