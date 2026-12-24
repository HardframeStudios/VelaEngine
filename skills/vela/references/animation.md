# Animation, `.vanim` & GPU Skinning

`AnimationMixer::play` fades from the last sampled base pose, before additive/override layers. Skin motion thresholds control velocity history, not geometry uploads.

Features: `animation`, `animation-blending`, `animation-state`, `root-motion`, `skinning`, `morph-targets`, `animation-asset`, `gpu-skinning`. Fluids → [fluids-water](fluids-water.md); particles → [particles](particles.md).

## Invariants & Formulas

- **`.vanim` V3 preserves quantized `TEXCOORD_0` UVs** (auto-attached by `Geometry::try_from(prim)?`) and automatically prunes & renormalizes `>4` vertex joint influences to top-4 during baking. `asset.meshes` uses glTF pre-order DFS node order; attach custom `.with_uvs()` **before** `GpuSkin::new`. Set `gpu_skin.deformation_motion = false` (or tune `deformation_motion_threshold`) to prevent idle viewmodel breathing from triggering full-screen shutter blur. Vertices of a baked primitive are compacted and welded over position, normal, UV, influences and all morph deltas, so their numbers need not match the glTF accessors: build extra streams (tangents, colors) through the `corner_map` of `vela_bake::gltf::geometry` and weld them along. Never hand-parse `.vanim` in Python — inspect via `AnimationAsset::read(&bytes)?`.
- **Skinning math:** `M_j = inv(mesh_world) * pose.world[skin.joints[j]] * skin.inverse_bind[j]`; `p' = Σ_{k=0..3} w_k * M_{j_k} * p`. For multi-part rigs under a moving parent, set child `Transform::IDENTITY` and pass `mesh_world = Mat4::IDENTITY` (avoids double-transform).
- **`GpuSkin` limits:** `bones <= 65_536` (`u16`); **all 4 `Influence.joints[k] < bones` even when `weights[k] == 0.`**; mount `gpu_skin.geometry.clone()`; `prepare` before `capture_view`; call `dispatch` in **every** view's compute hook (idempotent when `!pending`); set `gpu_skin.history = false` & `palette.initialized = false` on cuts.

## Types & `.vanim` + `GpuSkin` Pipeline

```rust
// AnimationAsset { skeleton: Arc<Skeleton>, clips: Vec<Arc<AnimationClip>>, skins: Vec<Skin>, meshes: Vec<Primitive> }
// Primitive { envelope: Option<[Vec3;2]>, node: u32, skin: Option<u32>, weight_offset: u32, vertices, indices, influences, morphs }
// Rigid (skin: None): Skin { joints: vec![prim.node], inverse_bind: vec![Mat4::IDENTITY] }, Influence { joints:[0;4], weights:[1.,0.,0.,0.] }
// AnimationMixer { pose, clip, time: f64, speed: f32, looping: bool, fade_duration, fade_elapsed, frame, visible, root }
// AnimationLod::default() = full-rate; for_screen_height_with(px, phase, AnimationLodThresholds::default())
// Masked / additive layers: Skeleton::subtree_mask(joint), AnimationLayer { blend: LayerBlend::{Override, Additive}, .. }, mixer.add_layer(layer); BonePalette::update_trusted(...) skips per-bone det checks
// Bone socket world matrix after mixer.update / pose.compose: `mixer.pose.world[joint_idx]`
use vela::animation::{AnimationLod, AnimationMixer, BonePalette, archive::AnimationAsset};
use vela::gpu::skinning::{GpuSkin, SkinSource, SkinningPipeline};
use vela::prelude::*;

let asset = AnimationAsset::read(&bytes)?;
let prim = &asset.meshes[0];
let base = Geometry::try_from(prim)?.with_uvs(matched_uvs)?; // UVs BEFORE GpuSkin::new!
// Single instance: `GpuSkin::new(...)`. Multi-instance crowds sharing 1 bind-vertex GPU buffer (`N×` VRAM reduction):
// let shared = Arc::new(SkinMesh::new(&device, pipeline, SkinSource { ... })?);
// let mut npc: GpuSkinInstance = GpuSkin::from_mesh(&device, shared.clone());
let mut gpu_skin = GpuSkin::new(&device, std::sync::Arc::new(SkinningPipeline::new(&device)), SkinSource {
    geometry: &base, bounds: base.bounds(), influences: &prim.influences, bones: asset.skins[0].joints.len(),
    #[cfg(feature = "morph-targets")] morphs: (!prim.morphs.deltas.is_empty()).then_some(&prim.morphs),
})?;
let actor = scene.add("actor").with(Mesh::new(gpu_skin.geometry.clone(), mat)).id();
let mut mixer = AnimationMixer::new(asset.skeleton.clone(), asset.clips[0].clone())?;
let mut palette = BonePalette::new(asset.skins[0].joints.len());

// Per frame (advance mixer even when culled; call BonePalette::update once per displayed frame):
let due = mixer.update(dt, AnimationLod::default())?;
palette.update(&asset.skins[0], due.then_some(&mixer.pose), Mat4::IDENTITY)?;
if due { gpu_skin.prepare(&mut scene, &[actor], &palette, prim.weights(&mixer.pose))?; }
pipe.capture_view(&mut scene, camera, &target)?;
pipe.render_captured_with(&queue, &mut scene, camera, &target, |pipe, enc| {
    let gpu = vela::gpu::lock_scene(&pipe.scene_gpu);
    gpu_skin.dispatch(&device, &queue, &mut enc.begin_compute_pass(&Default::default()), &gpu.pool).map_err(Into::into)
}, |_| {})?;
```

## Procedural `GpuSkin` & Rigs

- **Procedural `GpuSkin` (no `Skeleton`/`.vanim`):** Build rest `Geometry` (+ `.with_uvs()`), `Influence`s (`joints[k] < bones`), `let mut pal = BonePalette::new(bones);`, write link matrices directly into `pal.current[b]`, then `gpu_skin.prepare(&mut scene, &[node], &pal, &[])?` + compute `dispatch`. Share `gpu_skin.geometry` only across identical-pose followers.
- **Direct world-space `PoseSolver` & `.vanim` V4 materials:** implement `PoseSolver::writes_world(&self) -> bool { true }` with `pose.solve_topological(...)` to write `pose.world` directly (skipping the redundant second `compose()`), or use `pose.set_world_from_chain(joint, world)` / `pose.sync_local_from_world()` when blending back to clips. `.vanim` V4 (`MAGIC_V4`) stores optional `Primitive::uvs` and `Primitive::material: Option<PrimitiveMaterial>` (convert directly via `Material::from(prim_mat)`) (`name`, `base_color`, `roughness`, `metalness`, `emissive`, `double_sided`) baked automatically from glTF materials (V2/V3 emitted when no materials present).
- **Procedural clips:** `Skeleton::new(parent_first_joints)?`, `AnimationTrack::compress(Channel::Rotation, j, Interpolation::Linear, &t, &k)?`, `Skin::bind(&rest, joints, Mat4::IDENTITY)?`, `mixer.play(next, fade_s)`, `mixer.seek(t)?`. Done check: `!mixer.looping && mixer.time >= f64::from(mixer.clip.duration)`. `Locomotion` (`animation-state`), `RootMotion` (`root-motion`).
