# Animation, `.vanim` & GPU Skinning

Features: `animation` (`Skeleton`, `Pose`, `PoseSolver`, `AnimationClip`, `CompiledClip`, `AnimationTrack`, `AnimationLod`, `AnimationLodThresholds`), `animation-blending` (`AnimationMixer`, `AnimationLayer`, `LayerBlend`), `animation-state` (`Locomotion`), `root-motion` (`RootMotion`, `AnimationMixer::root`), `skinning` (`Skin`, `Influence`, `BonePalette`), `morph-targets` (`MorphTargets`), `animation-asset` (`AnimationAsset`), `gpu-skinning` (`GpuSkin`, `GpuSkinInstance`, `SkinMesh`, `SkinSource`, `SkinningPipeline`, `SkinBatch`, `SkinBatchId`).

## Invariants & Formulas

- **V5 pose reuse** stays disabled by default. Generate exact phase pairs offline with `vanim::certify::Verifier`. Call `BoundClip::can_hold` with that proof, the current perspective view and the same surface. Keep sampling on edits, wraps, IK, blends and unverified LOD. Observed speed alone cannot authorize reuse.

- **Streaming V5** with `vela-animation/streaming` uses `archive::v5::stream::Stream::open` with a ready rig and host `RangeSource`. Run `Ticket::load` on a worker, call `plan` and `publish` between frames and `seek` on jumps. Check HTTP headers with `Request::check_http` before reading the bounded body.
  Read `stream.pose` after `try_sample`. Only advance motion on `Ready`. `Pending` keeps rest and `Held` keeps the previous pose.

- **Key rate** defaults to `KeyRate::Auto` in `vela_bake::vanim`. Export original keys at their authored rate with `InputKind::Keys`. Use `Samples` for evaluated motion and `Sparse` to flag missing samples. Error is measured against supplied samples and their interpolation.

- **Tool export** with `vela-bake` feature `vanim` uses `vela-bake animation --input scene.json --output motion.vanim` or `vanim::input::Scene::read` and `Scene::bake`. Send only the baked archive to the player. See [dense input](../../../crates/vela-bake/animation-input.md).

- **Offline V5** uses the independent `vela-bake` feature `vanim`. Call `vela_bake::vanim::bake(&static_bundle, dense, &options)` with a `Prepared::bundle` and frame-major local poses and weights. Set `Options.max_surface_mm` and optional `rms_surface_mm` (defaults to max/4). Keep one `BakeCache` per asset when rebaking. The existing glTF importer is independent.
- **Attachments** keep all authored channels by default. Unweighted joints and their ancestors use the same max and RMS budgets at the origin and six axis tips after scaling and composition. Set `arm_m` (default 0.30 m in joint space) or `arms` per joint. Use `protected_mm` and `protected_rms_mm` for separate limits. Set `protected` or `arms` before opting into `allow_omissions`. Inspect `Baked.measured.protection`, `constant_channels` for motion reduced to a constant and `coverage.omitted` for dropped channels.

- **V5** (`vela_animation::archive::v5`, feature `archive`). Use `Archive::read` for V1–V5, or `Header::read` → `Index::from_toc` → `Index::clip` with a matching `Rig` → `BoundClip::request` → `page` or `raw`. Fetch and decode off the frame thread. Call `Page::sample_local` with a pose from the same skeleton. Pass attachment joints in `Access::protected` to protect ancestors too. Inspect `Clip::inspect(...).coverage.omitted` before opting in with `Access::permit` sorted by `Target::word`. Default denies every omission. Tools supply encoded tracks to `write_block` and sections to `Prepared::write_v5`.

- **`.vanim` V3/V4 archives:** preserve quantized `TEXCOORD_0` UVs (auto-attached by `Geometry::try_from(prim)?`) and prune/renormalize `>4` vertex joint influences to top-4 during baking. `asset.meshes` uses glTF pre-order DFS node order. Attach custom `.with_uvs()` **before** `SkinMesh::new`/`GpuSkin::new` (only needed when overriding V3/V4 UVs or loading V2).
- **Welded vertex order:** vertices of a baked primitive are compacted and welded over position, normal, UV, influences, and morph deltas, so counts need not match glTF accessors — build extra streams (tangents, colors) via `vela_bake::gltf::geometry`'s `corner_map`. Inspect `.vanim` via `AnimationAsset::read(&bytes)?` in Rust rather than hand-parsing bytes.
- **Skinning math:** `M_j = inv(mesh_world) * pose.world[skin.joints[j]] * skin.inverse_bind[j]`; `p' = Σ_{k=0..3} w_k * M_{j_k} * p`. For multi-part rigs under a moving parent, set child `Transform::IDENTITY` and pass `mesh_world = Mat4::IDENTITY` to avoid double-transforms.
- **`GpuSkin` limits & motion vectors:** `bones <= 65_536` (`u16`), `vertices` / morph targets / `base_vertex <= 1 << 24` (and within GPU buffer limits; limit failures return `AnimationError::Limit`); **all 4 `Influence.joints[k] < bones` even when `weights[k] == 0.`**; mount `gpu_skin.geometry.clone()`; `prepare` before `capture_view`; call `dispatch` in every view's compute hook (idempotent when `!pending`); set `gpu_skin.history = false` and `palette.initialized = false` on camera/pose cuts. Set `gpu_skin.deformation_motion = false` (or raise `deformation_motion_threshold`, default `1e-4`) so idle viewmodel breathing does not trigger full-screen shutter blur (thresholds control velocity history, not geometry uploads).
- **`AnimationMixer` fading & mask types:** `AnimationMixer::play` fades from the last sampled base pose before additive/override layers. **`Skeleton::subtree_mask(joint)` returns `Vec<bool>`, whereas `AnimationLayer::mask` expects `Vec<f32>`** — convert via `.into_iter().map(|b| if b { 1.0 } else { 0.0 }).collect()`.

## Types & `.vanim` + `GpuSkin` Pipeline

```rust
// AnimationAsset { skeleton: Arc<Skeleton>, clips: Vec<Arc<AnimationClip>>, skins: Vec<Skin>, meshes: Vec<Primitive> }
// Primitive { envelope: Option<[Vec3;2]>, node: u32, skin: Option<u32>, weight_offset: u32, vertices, indices, influences, morphs, uvs, material }
// Rigid (skin: None): Skin { joints: vec![prim.node], inverse_bind: vec![Mat4::IDENTITY] }, Influence { joints:[0;4], weights:[1.,0.,0.,0.] }
// AnimationMixer { pose, clip, time: f64, speed: f32, looping: bool, fade_duration, fade_elapsed, frame, visible, layers, #[cfg(root-motion)] root }
// AnimationLod::default() = full-rate; for_screen_height_with(px, phase, AnimationLodThresholds::default())
// Layers: AnimationLayer { blend: LayerBlend::{Override, Additive}, mask: Vec<f32>, .. }; mixer.add_layer(layer)
// BonePalette::update_trusted(...) skips per-bone det checks; bone socket world matrix: `mixer.pose.world[joint_idx]`
use std::sync::Arc;
use vela::animation::{
    AnimationLayer, AnimationLod, AnimationLodThresholds, AnimationMixer, BonePalette,
    Influence, LayerBlend, PoseSolver, archive::AnimationAsset,
};
use vela::gpu::skinning::{GpuSkin, GpuSkinInstance, SkinMesh, SkinSource, SkinningPipeline};
use vela::prelude::*;

let asset = AnimationAsset::read(&bytes)?;
let prim = &asset.meshes[0];
let base = Geometry::try_from(prim)?; // V3/V4 auto-attaches UVs; call `.with_uvs(custom)?` here BEFORE GpuSkin::new if overriding
// Single instance: GpuSkin::new(...). Crowds sharing 1 bind-vertex GPU buffer (N× VRAM reduction):
// let shared = Arc::new(SkinMesh::new(&device, pipeline, SkinSource { ... })?);
// let mut npc: GpuSkinInstance = GpuSkin::from_mesh(&device, shared.clone());
// Large crowds (>=2 chars sharing a SkinMesh; 1 shared pose buffer + 1 compute dispatch per chunk):
// let mut batch = SkinBatch::new(&device, shared.clone(), count); // starts batch pipeline compile in background (prewarm on web via `batch.pipelines()`)
// let id: SkinBatchId = batch.spawn(); // `batch.despawn(id)?` recycles the slot with reset history; stale/foreign ids return `AnimationError::Target`
// batch.prepare(id, &mut scene, &[actor], &palette, weights)?; // or batch.stage(id, &palette, [now, prev])?
// batch.encode(&device, &queue, &mut enc, &gpu.pool)?; // or batch.dispatch(&device, &queue, &mut pass, &gpu.pool)?; may repeat within one submission (view, new poses, next view)
let mut gpu_skin = GpuSkin::new(&device, Arc::new(SkinningPipeline::new(&device)), SkinSource {
    geometry: &base, bounds: base.bounds(), influences: &prim.influences, bones: asset.skins[0].joints.len(),
    #[cfg(feature = "morph-targets")] morphs: (!prim.morphs.deltas.is_empty()).then_some(&prim.morphs),
})?;
let actor = scene.add("actor").with(Mesh::new(gpu_skin.geometry.clone(), mat)).id();
let mut mixer = AnimationMixer::new(asset.skeleton.clone(), asset.clips[0].clone())?;
let mut palette = BonePalette::new(asset.skins[0].joints.len());

// Per frame (advance mixer even when culled; call BonePalette::update once per displayed frame):
let due = mixer.update(dt, AnimationLod::default())?;
let mut posed = palette.update(&asset.skins[0], due.then_some(&mixer.pose), Mat4::IDENTITY);
if due { posed = posed.and_then(|()| gpu_skin.prepare(&mut scene, &[actor], &palette, prim.weights(&mixer.pose)).map(drop)); }
// One bad skeleton must not cost the frame: print its error once (`told: bool` per actor), never `?`. It keeps its last pose.
let mut note = |error| if !std::mem::replace(&mut told, true) { eprintln!("actor: {error}") };
if let Err(error) = posed { note(error); }
pipe.capture_view(&mut scene, camera, &target)?;
pipe.render_captured_with(&queue, &mut scene, camera, &target, |pipe, enc| {
    let gpu = vela::gpu::lock_scene(&pipe.scene_gpu);
    // `Err` from this hook returns from `render` before anything is drawn.
    if let Err(error) = gpu_skin.dispatch(&device, &queue, &mut enc.begin_compute_pass(&Default::default()), &gpu.pool) { note(error); }
    Ok(())
}, |_| {})?;
```

## Procedural `GpuSkin`, `PoseSolver` & `.vanim` V4 Materials

- **Procedural `GpuSkin` (no `Skeleton`/`.vanim`):** build rest `Geometry` (+ `.with_uvs()`), `Influence`s (`joints[k] < bones`), `let mut pal = BonePalette::new(bones);`, write link matrices into `pal.current[b]`, then `gpu_skin.prepare(&mut scene, &[node], &pal, &[])?` + compute `dispatch`. Share `gpu_skin.geometry` only across identical-pose followers.
- **Direct world-space `PoseSolver`:** implement `PoseSolver::writes_world(&self) -> bool { true }` with `pose.solve_topological(...)` to write `pose.world` directly (skipping a second `compose()`), or use `pose.set_world_from_chain(joint, world)` / `pose.sync_local_from_world()` when blending back to clips.
- **`.vanim` V4 (`MAGIC_V4`):** stores optional `Primitive::uvs` and `Primitive::material: Option<PrimitiveMaterial>` (`name`, `base_color`, `roughness`, `metalness`, `emissive`, `double_sided`) baked from glTF materials. Convert by reference: **`Material::from(&prim_mat)`** (there is no owned `From<PrimitiveMaterial>`).
- **Procedural clips:** `Skeleton::new(parent_first_joints)?`, `AnimationTrack::compress(Channel::Rotation, j, Interpolation::Linear, &t, &k)?`, `Skin::bind(&rest, joints, Mat4::IDENTITY)?`, `mixer.play(next, fade_s)`, `mixer.seek(t)?`. Done check: `!mixer.looping && mixer.time >= f64::from(mixer.clip.duration)`. For hot crowd sampling over an immutable clip, pre-compile once via `let compiled = clip.compile();` and call `compiled.sample_local(t, &mut pose)?` / `compiled.sample(t, &mut pose)?`.
- **Long paths:** a track, baked or procedural, stores each axis in 16 bits over its whole range, so keys are off by up to range / 131000 (100 m → 0.8 mm, 1 km → 8 mm, 4 km → 3 cm). Split kilometre-long flights into clips or move a scene node instead.
