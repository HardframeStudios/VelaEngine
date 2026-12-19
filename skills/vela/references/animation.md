# Animation, skinning, state & particles

Features (`Cargo.toml`, `crates/vela-animation/Cargo.toml`): `animation` = skeleton/pose/clips/tracks; `animation-blending` = `AnimationMixer`; `animation-state` = `Locomotion` (`vela-animation/state-machine`); `root-motion`; `skinning` = `Skin`/`BonePalette`/`Influence`; `morph-targets` = `MorphTargets`; `animation-asset` = `.vanim` archive (`skinning + morph-targets`); `gpu-skinning` = `gpu::skinning` (needs `gpu`); `gpu-particles` = `vela::particles`; `animation-demo` = state/root-motion/gpu-skinning/morphs/character/particles/TAA/motion-vectors/devtools (does **not** include `animation-asset`).

Bake & read `.vanim`:
```sh
cargo install vela-bake --features animation
vela-bake actor.glb actor.vanim
```
```rust
use vela::animation::AnimationMixer;
let asset = vela::animation::archive::AnimationAsset::read(&bytes)?; // animation-asset
let g = Geometry::try_from(&mesh)?;                                  // each primitive in asset.meshes
let mixer = AnimationMixer::new(asset.skeleton, asset.clips[0].clone())?; // animation-blending
```
- `AnimationAsset { skeleton, clips, skins, meshes }`; `Primitive { vertices, indices, influences, morphs, weight_offset: u32, skin, node, envelope }` with `primitive.weights(&pose) -> &[f32]` slicing `pose.weights[weight_offset..]` by morph count (`crates/vela-animation/src/archive.rs`). Legacy bundles without `envelope` need a rebake for tight culling bounds. Rigid primitives with `skin: None` need a one-joint `Skin { joints: vec![mesh.node], inverse_bind: vec![Mat4::IDENTITY] }` and identity influences; see `examples/animation.rs::preview`. `Geometry::try_from` requires `animation-asset`.

Procedural rig:
```rust
use vela::animation::{AnimationClip, AnimationMixer, AnimationTrack, Channel, Interpolation, Pose, Skin, Skeleton};
use std::sync::Arc;
let skeleton = Arc::new(Skeleton::new(joints)?); // Joint { name, parent: Option<u32>, rest: Local }
let clip = Arc::new(AnimationClip::new("walk", tracks)); // AnimationTrack::compress(Channel::Rotation, joint, Interpolation::Linear, &times, &keys)?
let rest = Pose::new(skeleton.clone());
let skin = Skin::bind(&rest, joints_to_skin, Mat4::IDENTITY)?; // skinning
let mut mixer = AnimationMixer::new(skeleton, clip)?;           // animation-blending
```
- `Joint`s are parent-first; `Pose::compose` after local edits; `mixer.play(next, 0.35)` fades in seconds from last displayed pose; `mixer.speed`; `mixer.looping`; `mixer.seek(t)?`. `Influence { joints: [u16;4], weights: [f32;4] }`; CPU reference `influence.deform(point, &palette.current)?`; `MorphTargets::apply(weights, base, &mut out)?` runs before skinning.

Per-frame order (advance even when culled; call `BonePalette::update` once per displayed frame, not per view):
```rust
let due = mixer.update(dt, lod)?; // AnimationLod::for_screen_height(px, phase); visible false at 0 px
if lod.visible {
    palette.update(&skin, due.then_some(&mixer.pose), Mat4::IDENTITY)?;
}
```
- Pass `None` on held LOD frames (copies current→previous); reset `palette.initialized = false` on a cut or after invisibility. Shared poses use the most detailed visible follower LOD. `for_screen_height`: >= 160 px stride 1, >= 48 stride 2, else 4; still advance hidden mixers (`crates/vela-animation/src/mixer.rs`, `deform.rs`).

GPU skinning (`gpu-skinning`; `examples/animation.rs`, `examples/animation/live.rs`, `examples/animation/runner.rs`):
1. `let pipeline = Arc::new(gpu::skinning::SkinningPipeline::new(&device));` then one `let gpu_skin = GpuSkin::new(&device, pipeline.clone(), SkinSource { geometry: &g, bounds: g.bounds(), influences: &influences, bones, morphs })?;` per mesh (`GpuSkin::new` returns `Result`, `morphs` field only with `morph-targets`). Render followers with `Mesh::new(gpu_skin.geometry.clone(), mat)`.
2. Before capture: `gpu_skin.prepare(&mut scene, &followers, &palette, weights)?;` publishes CPU/GPU bounds and requires all followers to share `geometry.key()`. Do this before `capture_view` / `RenderList::capture`, but skip `prepare` on LOD holds (the displayed pose is unchanged).
3. After capture, render with `pipe.render_captured_with(&queue, &mut scene, camera, &view, |pipe, encoder| { let gpu = gpu::lock_scene(&pipe.scene_gpu); gpu_skin.dispatch(&device, &queue, &mut encoder.begin_compute_pass(&Default::default()), &gpu.pool).map_err(Into::into) }, |_| {})?;` — `dispatch` must run **after** capture in the compute hook, before shadows/color. The compute hook gets no `RenderList`.
- Share `GpuSkin.geometry` only across followers of one pose, never independent players. `dispatch` is a no-op with no pending pose; set `gpu_skin.history = false` on a cut to suppress TAA trails. `Geometry::clustered`/`virtualized` reject deformable geometry (`GeometryError::Deformable`); `prepare` after capture leaves stale culling, and transforms must not change between capture/render. See [render](render.md), [shaders](shaders.md).

State machine, root motion, collision:
- `Locomotion::new(skeleton, [idle, walk, run, jump])?` (`animation-state`); `graph.update(dt, speed, grounded, lod)?` switches with hysteresis (walk 0.15, run 3.0 m/s, fade 0.16 s; jump non-looping); read `graph.mixer.pose`. Source `crates/vela-animation/src/state.rs`.
- `root-motion`: call `mixer.extract_root(joint)?` once, then read `mixer.root.as_ref().map(|r| r.delta.translation)`. The mixer strips root from `pose`; apply the delta once to actor/physics body, not also to the skeleton (`examples/animation/runner.rs`; `crates/vela-animation/src/motion.rs`: `sample/between/advance`, `RootDelta`, `RootVelocity`). `collision`/`character` consumes `Pose` via `JointTransforms`.

## Water and effects

`cargo run --release --example pelagia` opens the meteor experiment (`pelagia` is enabled by default). Aim at the projected CORE marker. Left click launches liquid along the cursor ray (rapid throws queue until the previous slug clears the nozzle), B fires seven staggered missiles there (`--barrage 610 440`), right drag orbits, wheel zooms, Space pauses, H hides telemetry. R resets the meteor and camera. Water transfers volume and momentum, excites surface waves and ejects at most the coalesced volume into a moving sheet. The meteor is liquid throughout. An internal pulse can open a cavity, throwing the water outward in sheets and spray. No rigid pieces or phase changes. Reproduce a hit and a miss with `-- --frames 110 --throw 600 440 --throw 1490 110 --output /tmp/drift.ppm` (1600×900, top-left origin). After committing, use `-- --benchmark --save` plus those throws or `--barrage 610 440`.

- `particles` → `particles::Pool::new(capacity, seed)`, `burst(Source, count)`, `step(dt, acceleration, drag)`. IDs survive compaction; rejected births consume IDs. `particle-sprites` → `gpu::effects::Sprites`: clear `instances`, append each pool with its `Style`, upload once, draw in a reverse-Z pass.
- `aetherloom` → `aetherloom::Aetherloom::new(emitters, events)`. `add(Emitter::new(capacity, seed, source).with(Module::Follow { response: 2. }))` returns a route endpoint. Supply `Fields` for flow and contacts; `ceiling()` must bound **all** surface heights. `connect(Route { from, to, trigger: Trigger::Impact, count: 3, inherit_velocity: 0.2 })`. After `step(dt, &fields)`, read `events` and `lost_events`; routed births start updating next tick, including cycles.
- `fluid` → `fluid::Fluid::new(nx, ny, dx)` on a closed 2D staggered grid; `inject(point, radius, impulse, dye)`, `step(dt)`, `velocity(point)`, `density(point)`. `liquid` adds equal-volume 3D `Liquid::new(capacity, spacing)`; `ball(center, radius, velocity, tag)` returns zero if the whole ball cannot fit. Keep travel per `step(dt, acceleration_fn)` below one spacing; resolve boundaries after each substep. Monitor `dropped_pairs` on dense overlaps. `liquid-surface` adds `LiquidSurface::new(samples, cells, quads)`; `rebuild(&liquid)` computes a sparse indexed skin, or returns false on overflow (draw individual drops).
- `gpu-liquid` → `gpu::liquid::LiquidPass` for perspective cameras. After compaction call `liquid.refresh_neighbors()`, then `resize` and `upload` (or `upload_layers` for multiple resolutions of one material). Render into `scene` with stored reverse-Z depth, `accumulate` before `draw` into a separate colour target with that depth. Unit-determinant neighbourhood ellipsoids, minimum front depth, additive optical thickness and range-limited slope fit; screen-space refraction cannot see offscreen geometry.
- `water` → `water::Water::{still,lake,ocean,river}`. `vertex(anchor, t)` is parametric; `sample(xz, t)` inverts horizontal displacement for contacts. `ripples` adds `Ripples::splash` and `overlay(&mut surface)`; `step` subdivides at c·dt/dx ≤ 0.68, returns 0 on an invalid or excessive step. `gpu-water` → `gpu::effects::WaterPatch`, row-major `[height, vertical speed, dye, foam]`.
- `droplet` → `water::Droplet::new(resolution, radius_fn)` uses a welded radial surface (star-shaped, no overturning). Points are relative to `center`; `nearest` takes world positions. `contact(point)` returns the interpolated triangle hit, surface velocity and signed radial gap. `absorb(index, volume, velocity)` transfers equal-density momentum and excites waves; `eject(volume, mean_velocity)` applies recoil and fails atomically if the body would empty; `step(dt)` corrects mesh volume. Pelagia replaces the entire surface with bulk parcels when it can overturn. `cavity.rs` samples the current enclosed volume, sets `spacing = (volume/count)^(1/3)`, removes mean expansion velocity, and exchanges momentum with finer spray by the ratio of parcel volumes. The pressure pulse approximates a growing bubble, not compressible gas dynamics. `dispersal.volume_error_m3` includes retired fine parcels and excludes visual tracers.

Particles (`gpu-particles`; `examples/animation/live.rs`):
```rust
use vela::particles::{Emitter, Particles, Pipeline};
let effects = Pipeline::new(&device, w::TextureFormat::Rgba16Float, Some(w::TextureFormat::Depth32Float));
let emitter = Emitter {
    origin: [0.; 3], half_extent: [0.085, 0.012, 0.07], velocity: [-0.85, 0.54, 0.],
    spread: 0.4, gravity: -1.62, lifetime: 0.82, color: [0.82, 0.79, 0.74],
    radius: 0.024, emitting: false,
};
let dust = Particles::new(&device, &effects, 512, emitter)
    .ok_or_else(|| std::io::Error::other("particle capacity"))?;
```
- `Particles::new` returns `Option` (count > 0, <= 2^24, workgroup/storage limits). Update `emitter` each frame; `particles.reset(&mut encoder)` on a cut or floating-origin reset. In `render_captured_with_effects` the compute hook gets `(pipe, encoder)` only (no list; use it for `GpuSkin::dispatch`/resets), while the effects hook gets `(pipe, list, encoder)` and runs after transparent passes, before post: there call `particles.simulate(&effects, &queue, &mut pass, list.view_projection().to_cols_array_2d(), aspect, dt);` (jittered column-major clip from the list), then begin a render pass on the linear HDR target with reverse-Z depth (`pipe.renderer.screen.hdr_view`, `pipe.depth_view()`) and call `particles.draw(&effects, &mut pass);`. `Pipeline::new` uses additive billboards and `GreaterEqual` depth. Simulate before draw; submit once. For post-processed output, enable linear HDR + post (`PostSettings::linear()`, `hdr.enabled`, `STAGE_HDR`) as in `examples/animation/live.rs`. See [render](render.md), [post](post.md), [shaders](shaders.md).

Checks / symptoms: no pose updates → `update` skipped while culled or `lod.visible == false`; snap on transition → fade seconds > 0 from stored pose; double root motion → apply `root.delta` once; GPU mesh frozen → `dispatch` missing from `render_captured_with` or called before capture; `AnimationError::{Skin,Mesh,Transform}` → mismatched palette/bone count, non-invertible bind/mesh matrix, bad influence indices/weights, or follower geometry mismatch; particles absent → wrong HDR/depth format, non-jittered matrix, simulate/draw outside the effects hook, or no active HDR/post target; `Deformable` → do not cluster skinned geometry.
