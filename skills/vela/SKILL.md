---
name: vela
description: "VelaEngine (vela-engine, lib vela) and vela-bake — Scene/App/winit/wgpu, LightingPipeline (PBR, CSM, RectAreaLight, local shadows, IBL, fog, optics, TAA/AgX post), GpuSkin/animation, SpatialWorld physics, Liquid/water/particles, audio, UI kit, GLSL 450 ShaderContract, DevTools MCP."
---

`vela-engine` (0.1.13) → `use vela::prelude::*;` (crates.io `vela` unrelated; avoid `git =` on SHA-256 repos).
Re-exports: `use vela::{glam, bytemuck, wgpu, winit, font8x8, devtools::json};` · check: `cargo tree -e features -i vela-engine`.
Conventions: RH, `+Y` up, cam `−Z`, reverse-Z (`near→1, far→0`), linear RGB (`0xRRGGBB` sRGB→lin), tangent normals `+dP/dv` (`vela-bake` auto-flips glTF G).

## Hard Invariants

- `App::step` updates state/transforms only (no window/GPU/render). `#[cfg(feature = "...")]` in your binary checks *your* crate.
- Built-in GPU shaders read `Vertex { position, normal }` + `uvs` only (`with_colors`/`with_tangents` ignored); per-mesh shader code in `LightingPipeline` only as one function on opaque surfaces (`surface-shader`, [lighting.md](references/lighting.md)) (otherwise use GLSL `#version 450` + `ShaderContract` in `render_captured_with_effects`).
- `.vanim` V3/V4 preserves quantized `TEXCOORD_0` UVs (auto-attached by `Geometry::try_from(prim)?`), V4 optional `PrimitiveMaterial` PBR metadata, & auto-prunes `>4` influences; emits `asset.meshes` in glTF DFS node order; attach custom `.with_uvs()` **before** `SkinMesh::new`/`GpuSkin::new` (share `Arc<SkinMesh>` via `GpuSkin::from_mesh` for crowds); max `65_536` bones; all 4 `Influence.joints < bones` even when weight `0`.
- `prelude::Sphere` = `CloudSphere` (not `physics::Sphere`); `Capsule` is Y-only (use `OrientedCapsule` for arbitrary axes); `separation` returns `depth < 0` when separated; `SpatialWorld.dynamic` is O(N) (sync `PlanePatchCache::sync_dynamic` for SIMD OBB culling; use `query_batch` for multi-limb AABBs); `rebuild()` reorders `colliders`; `Dynamics` has no rotation/body-body (use opt-in `articulated` for Featherstone ABA ragdolls); `Liquid` has no world bounds.
- `world_matrix`/`is_visible` need `scene.update_world()`; input is `Actions<A>` (no `Input`); `SpotLight` angle = half-angle rad; `Camera::perspective` = vertical deg.
- Keep `devtools` on; verify via MCP/offscreen captures & `DebugView`; pass exact `references/*.md` paths to read-only subagents.

## References (1-Hop)

- **Core:** [features](references/features.md) · [app](references/app.md) · [scene](references/scene.md) · [core](references/core.md) · [desktop](references/desktop.md) · [web](references/web.md)
- **Geometry & Assets:** [geometry](references/geometry.md) · [procedural](references/procedural.md) · [assets](references/assets.md) · [streaming](references/streaming.md)
- **Rendering:** [render](references/render.md) · [lighting](references/lighting.md) · [materials](references/materials.md) · [material-arrays](references/material-arrays.md) · [environment](references/environment.md) · [atmosphere](references/atmosphere.md) · [optics](references/optics.md) · [post](references/post.md) · [shaders](references/shaders.md) · [embedding](references/embedding.md)
- **Animation & Sim:** [animation](references/animation.md) · [physics](references/physics.md) · [fluids-water](references/fluids-water.md) · [particles](references/particles.md)
- **Gameplay, Audio, UI:** [input](references/input.md) · [gameplay](references/gameplay.md) · [audio](references/audio.md) · [hud](references/hud.md) · [ui](references/ui.md) · [editors](references/editors.md)
- **Verify & Debug:** [devtools](references/devtools.md) · [capture](references/capture.md) · [coordinates](references/coordinates.md) · [troubleshooting](references/troubleshooting.md)
