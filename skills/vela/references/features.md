# Features, Prelude & Crate Layout

`vela-engine = { version = "0.1", default-features = false, features = [...] }` (lib `vela`). Never `git =` on SHA-256 repos.
Check effective gates: `cargo tree -e features -i vela-engine`; duplicates: `cargo tree -d`.
`glam 0.34`: no `Mat4::perspective_rh` → `Camera::perspective(fov, n, f).projection_matrix(aspect)?`; `f32::lerp`/`move_towards` → `use vela::glam::FloatExt;`.

## Recipes (`default-features = false`)

| Need | Features |
| --- | --- |
| Live PNG/comic; H.264 | `devtools-capture` (default); `devtools-video` (`ffmpeg`) |
| Offscreen HUD + editor | `devtools,ui-kit` (+ `input`, `ui-charts`, opt-in `ui-editor`, opt-in `hud-images`) |
| Custom passes + TAA | `devtools,taa` (`taa`→`post`→`gpu,hdr`) |
| Forward PBR RGBA8 | `devtools,pbr,texture-rgba8` |
| Lit scalar / +area & local shadows | `devtools,lighting` / `devtools,lighting,area-lights,local-shadows` |
| Textured lit + IBL + post | `devtools,lighting,advanced-lighting,texture-rgba8,ibl,post` |
| Baked V4 glTF scene (BC) | `devtools,asset-scene,texture-buckets,lighting,advanced-lighting,profile-bc,ibl,post` |
| DAG UVs + blend + TAA | `devtools,lighting,showcase,taa` |
| Lean height fog / decals / HDR liquid / QOA audio | `height-fog` (`STAGE_HEIGHT_FOG`, no `VELA_AERIAL`/froxels) · `decals` (`HdrDecalsPass`) · `hdr-liquid` (`HdrLiquidResolve`) · `audio-qoa` · `physics-serde` |
| Analytic haze + sky + blur | `devtools,aerial-perspective,sunset-clouds,mip-blur` |
| 3D liquid + sprites | `pelagia` (`devtools,glsl,spatial,droplet,gpu-liquid,aetherloom,particle-sprites`) |
| CPU muscle chains / HDR crawlers / interactive view | `crawlers` (`spatial`) / `gpu-crawlers` (`crawlers,hdr,gpu`) / `crawler-view` (`crawlers,devtools,preview`); `preview` = `desktop + anyhow` (no `devtools` or `pollster`) |
| Indoor HDR water / static voxel collider cache | `hdr-water` (`water,hdr,gpu`) / `voxel-cache` (`spatial`) |
| Build-time shader contracts (zero `wgpu`) / post serde | `shader-contracts` (`vela-post/contracts`, `vela-lighting/contracts`) · `post-serde` |
| Audio EFX (SIMD biquad + Padé limiter) / strict physics serde | `audio-efx` (`vela-audio/efx`) · `physics-serde-strict` (`deny_unknown_fields`) |
| Articulated Featherstone ABA ragdoll / 3D debug gizmos | `articulated` (`spatial`, opt-in) · `debug-draw` (`gpu`; included in `devtools`) |

Gotchas: `devtools`→`diagnostics,desktop,hud,debug-draw` (`desktop`→`gpu`; `glsl` and `software`/`softbuffer` are opt-in, NOT pulled by `devtools` or `gpu`); `clouds` gates QAVR sphere clouds and `virtual-geometry` gates meshlet/DAG clustering (`default` enables both); `water`/`fluid` enable explicit SIMD kernels in `vela-water`/`vela-fluid`; `lighting` **does not** pull `gpu,post,ibl,pbr`; `pbr` pulls `textures` (**not** `texture-rgba8`); `set_materials` needs `advanced-lighting`. `lighting` = `csm,shadow-cache,hdr,gtao,contact-shadows,clustered-lights,volumetric-fog` (`volumetric-fog` & `aerial-perspective` imply `height-fog`; prefer standalone `height-fog` for `STAGE_HEIGHT_FOG` without `VELA_AERIAL` or 3 froxel shaders). `parallax` compiles `VELA_PARALLAX` into lit fragment shaders even if `upload_materials` leaves `default_parallax_scale = 0.0` (only enable if setting parallax scale). `dag_cull.glsl` compiles under `gpu`; `gpu-driven` gates `MULTI_DRAW_INDIRECT_COUNT` for whole-instance Hi-Z culling as well as DAGs. `showcase` = `texture-rgba8,textured-geometry,ibl,hdr-transparency`. `gameplay` = `character,input,events,prefab,navigation,ui`.

## `vela::prelude::*` vs Explicit Imports

- **Always in `prelude`:** `App, Hook, Plugin, Resources, Schedule, Stage, Time, World`, `Object, Scene, SceneError, Transform`, `Camera, Hit, Light, RenderList, ViewError, frustum_planes`, `Bounds, Color, ColorHex, Geometry, Material, Mesh, SurfaceDetail, Vertex, VertexAttributes`, `DirectionalLight, HemisphereLight, PointLight, RectAreaLight, SpotLight`, `Clock, Group, InstancedMesh, Lod, LodGroup, LodGroupEntry, Raycaster`, `WorldPos`, `BoundingSphere`, `FixedStep, FramePacing, Interpolation, SimulationTick`, `glam::{Affine3A, Mat3, Mat4, Quat, Vec2, Vec3, Vec4}`.
- **Gated in `prelude`:** `clouds`: `CloudBatch, CloudData, CloudInstance, CloudSphere, Orbital, Sphere` *(cloud!)*, `SphereCloud`; `virtual-geometry`: `ClusterDag, DagBuildConfig`; `shader`: `CompiledShader, NodeMaterial, ShaderContract, ShaderError, tsl`; `Animation{Clip,Track,Mixer}, Pose, Skeleton, Skin, MorphTargets`; `Clip, Mixer, Voice, Playback, Audio{Bus,Command,Control,Error,Handle,Renderer,Listener,Source,Scene}, VoiceBudget, VoiceStats, TieBreaker, Emitter, Listener, Occlusion, OcclusionCacheConfig, OcclusionStats, Reverb*`; `Events, GameplayEvent, Trigger`; `Actions, Control`; `NavGrid, Pathfinder, Route`; `Prefab`; `Dielectric`; `Canvas`; `AlphaMode, MaterialTable, PbrMaterial`; `TimeScale, Replay`; `Ui, UiInput, button, column, menu, row, text, kit`; `csm|hdr`: `FogFalloffCurve, FogSettings, FroxelFogConfig, GodRayConfig, HeightFogLayer, LocalFogShape, LocalFogVolume, PhaseModel, WeatherZone, WeatherZoneShape`.
- **Import explicitly (NOT in `prelude`):** `vela::{physics, fluid, water, particles, aetherloom, gpu, lighting::LightingPipeline, post, asset, texture, devtools, hud, glam::FloatExt}`.

## Namespace → Gate → Guide

- `runtime, time, glam` (base; `time`, `replay`) → [app](app.md) · `scene, three, view, large_world, prefab` → [scene](scene.md) · `store, workers, simd, diagnostics` → [core](core.md)
- `geometry, clusters, dag, cloud` (`packed-vertices`) → [geometry](geometry.md) · [procedural](procedural.md)
- `obj, asset, texture, streaming` (`asset-scene`, `asset-light`, `profile-{bc,astc,etc2,plain}`, `texture-buckets`, `texture-buckets-4`, `texture-encode-bc`, `parallax`, `ktx2`, `resource-streaming`, `gpu-driven`, `mip-reuse`) → [assets](assets.md) · [materials](materials.md) · [material-arrays](material-arrays.md) · [streaming](streaming.md)
- `gpu, software` → [render](render.md) · [embedding](embedding.md) · `shader, vela_shader` (`shader`, `glsl`, `gpu`) → [shaders](shaders.md)
- `lights, lighting, optics, post` (`csm|hdr`, `height-fog`, `area-lights`, `local-shadows`, `spot-cookies`, `ssr`, `mip-blur`, `hdr-transparency`, `decals`, `gpu-crawlers`, `hdr-water`, `hdr-liquid`, `baked-light`, `ibl`, `transmission`, `post`, `taa`, `dynamic-resolution`) → [lighting](lighting.md) · [atmosphere](atmosphere.md) · [environment](environment.md) · [optics](optics.md) · [post](post.md)
- `animation` (`animation-asset`, `gpu-skinning`) → [animation](animation.md) · `fluid, water` (`ripples`, `hdr-water`) → [fluids-water](fluids-water.md) · `particles, aetherloom` → [particles](particles.md)
- `physics, collision` (`spatial`, `character`, `dynamics`, `voxel-cache`, `crawlers`, `fracture`, `physics-serde`) → [physics](physics.md) · `winit, pacing` (`desktop`) → [desktop](desktop.md)
- `input, events, navigation, audio, hud, ui, devtools` → [input](input.md) · [gameplay](gameplay.md) · [audio](audio.md) · [hud](hud.md) · [ui](ui.md) · [editors](editors.md) · [devtools](devtools.md) · [capture](capture.md)

## Source Layout (If Reading Crate Source)

Root `vela-engine/src/` is **flat** (no `src/gpu/`, `src/lighting/`, `src/prelude.rs`, `src/camera.rs`; no `vela-gpu`, `vela-scene`, `vela-view`, `vela-aetherloom` crates):
`lib.rs` (`prelude`), `scene.rs`, `view.rs` (`Camera`/`RenderList`), `geometry.rs`, `collision.rs`, `lights.rs`, `lighting*.rs`, `gpu_{skinning,effects,liquid,pool,pbr}.rs`, `skin_bounds.rs`, `input.rs`, `pacing.rs`, `shader.rs`, `audio_scene.rs`, `asset/*.rs`, `devtools/*.rs`.
Crates: `vela-physics`, `vela-fluid` *(not in physics)*, `vela-water`, `vela-animation` (`lib.rs`=`Pose`), `vela-particles` (`aetherloom.rs`), `vela-lighting` (`contracts.rs`, `shaders/common.glsl`=`pack/unpack_oct_normal`), `vela-post`, `vela-shader`, `vela-texture`, `vela-ibl`, `vela-optics`, `vela-devtools`, `vela-audio`, `vela-navigation`, `vela-ui`, `vela-time`, `vela-bake`.
