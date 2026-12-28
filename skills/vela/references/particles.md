# Particles, Velocity Sprites, Aetherloom & GPU Particles

Features: `particles` (CPU `Pool`), `particle-sprites` (`gpu::effects::{Sprites, Stream, SpriteMode, SpriteLight, SpriteSpot}`), `aetherloom` (`vela::aetherloom`, inside `vela-particles`), `gpu-particles` (`particles::{Pipeline, Particles, Emitter, ParticleBlendMode}`).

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
```

## `Aetherloom` (`aetherloom`) & GPU `Particles` (`gpu-particles`)

- **`Aetherloom` & time:** behaves alike at any frame rate. `Event::since` = seconds from the event to the end of the tick, right under any `drag`; `Emitter.rest_speed` (0.1 m/s): slower contacts send no `Impact`, the particle lies or slides; `Emitter.max_bounces` per tick. Events of routed particles route in the same tick while `events` has room, a loop of routes too: size `Aetherloom::new(_, events)` for it. Put gravity into `Emitter.acceleration`: a `Module::Custom` acts once per tick, with all rows, and once more for each newborn of the tick, with that row alone.
- **`Aetherloom` & a moving source** (rocket, torch, wheel): once a frame `emitter.move_to(point)` before `step`, and `rate` leaves an even trail. `emitter.source.origin = point` is a jump: a clump per frame, right only for a teleport. Speed is not inherited: set `source.velocity`.
- **`Aetherloom`:** `Fields` trait (`velocity`, `ceiling`, `surface -> Option<Contact>`, `sweep(from, to) -> Option<SweepContact>` for 3D raycast walls/ceilings/stairs carrying `collider_id: u32` onto `Event::collider_id` + `Event::normal`), `Module::{Vortex, Follow, Custom}`, `Collision::{Ignore, Kill, Bounce(e)}`, `Trigger::{Impact, Death}`, `Route`; `Emitter.ring_overwrite: bool` field + `emitter.burst_ring(source, count, fields) -> usize` (zero steady-state allocs).
- **GPU `Particles`:** `Pipeline::new` (additive) or `Pipeline::new_with_mode(&device, format, depth, ParticleBlendMode::{Additive, AlphaLit})` (`ColorWrites::COLOR` for `AlphaLit`). `Emitter { origin, half_extent, velocity, spread, gravity, lifetime, color, radius, emitting }` (no `Default`). `Particles::new(&device, &p, count /* 1..=1<<24 */, emitter) -> Option<Self>` → `reset(&mut enc)`, `simulate(&p, &queue, &mut compute_pass, clip /* list.view_projection().to_cols_array_2d() */, aspect, dt)`, `draw(&p, &mut pass)`.
