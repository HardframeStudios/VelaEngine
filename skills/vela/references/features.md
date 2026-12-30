# Features, Prelude & Crate Layout

`vela-engine = { version = "0.1.15", default-features = false, features = [...] }` (lib `vela`). Avoid `git =` on SHA-256 repos.
Check effective gates: `cargo tree -e features -i vela-engine`; duplicates: `cargo tree -d`.
`glam 0.34`: `Mat4::perspective_rh` / `look_at_rh` are gone — use `Camera::perspective(fov, n, f).projection_matrix(aspect)?` (reverse-Z) and `vela::glam::camera::rh::view::look_at_mat4`; `f32::lerp`/`move_towards` need `use vela::glam::FloatExt;`.

## Default-Feature Caveats

- **Pulled by `default` (may surprise lean apps):** `example-sound` (`audio-voices, audio-output` → `cpal`), `pelagia` (`devtools, glsl, spatial, droplet, gpu-liquid, aetherloom, particle-sprites`), `gpu-sand`, `clouds`, `virtual-geometry`. Use `default-features = false` unless you want them.
- **OFF in `default` (must opt in):** `pbr`, `pbr-parallax`, `pbr-glass`, `instance-uv-phase`, `texture-render-target`, `advanced-lighting`, `ibl`, `area-lights`, `local-shadows`, `spot-cookies`, `ssr`, `hdr-transparency`, `parallax`, `baked-light`, `surface-shader`, `decals`, `hdr-water`, `hdr-liquid`, `gpu-crawlers`, `asset`, `asset-compress`, `asset-scene`, `asset-light`, `animation`, `time`, `replay`, `texture-buckets`, `texture-buckets-4`, `profile-bc`, `hud-images`, `ui-editor`.

## Recipes (`default-features = false`)

| Need | Features |
| --- | --- |
| Live PNG/comic; H.264 | `devtools-capture` (default); `devtools-video` (`ffmpeg`) |
| Offscreen HUD + editor | `ui-kit` (+ `devtools`, `input`, `ui-charts` (implies `ui-kit`), opt-in `ui-editor`, opt-in `hud-images`) |
| Custom passes + TAA | `devtools,taa` (`taa` → `post` → `gpu,hdr`) |
| Forward PBR RGBA8 (+ POM / Glass / UV phase / per-instance mats / hooks / AO) | `devtools,pbr,texture-rgba8` (+ opt-in `pbr-parallax`, `pbr-glass`, `instance-uv-phase`, `instance-materials`, `texture-render-target`, `forward-ao`, `forward-transmittance`, `forward-hooks`; zero `hdr`/`vela-lighting`) |
| Shell cutting & `.vela` conforming volumes (CPU-only) | `shell-clip` (runtime clipper); `asset-volume` (`.vela` `VOLUME` stream) + `vela-bake/volume` (offline baker) |
| Lit scalar / +area & local shadows | `devtools,lighting` / `devtools,lighting,area-lights,local-shadows` |
| Textured lit + IBL + post | `devtools,lighting,advanced-lighting,texture-rgba8,ibl,post` |
| Baked V4/V6 glTF scene (BC) | `devtools,asset-scene,texture-buckets,lighting,advanced-lighting,profile-bc,ibl,post` (+ `baked-light` for V6 lightmaps) |
| Per-mesh opaque shader function | `devtools,lighting,surface-shader` |
| DAG UVs + blend + TAA | `devtools,lighting,showcase,taa` |
| Lean height fog / decals / HDR liquid / QOA / physics serde | `height-fog` (`STAGE_HEIGHT_FOG`, no `VELA_AERIAL`/froxels) · `decals` · `hdr-liquid` · `audio-qoa` · `physics-serde` |
| Analytic haze + sky + blur | `devtools,aerial-perspective,sunset-clouds,mip-blur` |
| 3D liquid + sprites | `pelagia` (`devtools,glsl,spatial,droplet,gpu-liquid,aetherloom,particle-sprites`) |
| Static sand, pouring and avalanches | `sand` (`vela-sand`, CPU) / `gpu-sand` (`sand,gpu`, in default; `vela::gpu::sand`) |
| CPU muscle chains / HDR crawlers / interactive view | `crawlers` (`spatial`) / `gpu-crawlers` (`crawlers,hdr,gpu`) / `crawler-view` (`crawlers,devtools,preview`); `preview` = `desktop + anyhow` |
| Indoor HDR water / static voxel collider cache | `hdr-water` (`water,hdr,gpu`) / `voxel-cache` (`spatial`) |
| Build-time shader contracts (zero `wgpu`) / post serde | `shader-contracts` (`vela-post/contracts`, `vela-lighting/contracts`) · `post-serde` |
| Audio EFX / strict physics serde | `audio-efx` (`vela-audio/efx`) · `physics-serde-strict` (`deny_unknown_fields`) |
| Articulated ragdoll / 3D debug gizmos | `articulated` (`spatial`, opt-in) · `debug-draw` (`gpu`; included in `devtools`) |

## Implication Gotchas

- `devtools` → `diagnostics, desktop, hud, debug-draw` (`desktop` → `gpu`); `glsl` and `software`/`softbuffer` are opt-in (not pulled by `devtools` or `gpu`).
- `lighting` = `csm, shadow-cache, hdr, gtao, contact-shadows, clustered-lights, volumetric-fog`; it does **not** pull `gpu`, `post`, `ibl`, or `pbr`.
- `pbr` pulls `textures`, **not** `texture-rgba8`; `LightingPipeline::set_materials` requires `advanced-lighting`.
- `volumetric-fog` and `aerial-perspective` imply `height-fog`; enable standalone `height-fog` when you want `STAGE_HEIGHT_FOG` without `VELA_AERIAL` or froxel shaders.
- `textured-geometry` (OFF in `default`) gives cluster hierarchies (`virtualized*`, `vela-bake --clusters`) their texture coordinates. Without it `LightingPipeline` draws such a mesh whole under a mapped material (slow when it is large) and names it once in `take_refused()` as `Refused::UntexturedClusters`.
- `pbr-parallax` (`pbr`, `vela-texture/parallax`) enables POM in forward `gpu::Renderer` without `advanced-lighting`/`hdr`; `parallax` composes `pbr-parallax` + `advanced-lighting` (`vela-lighting/parallax`). Both compile `VELA_PARALLAX` into lit fragment shaders even when `default_parallax_scale == 0.0` — enable only when using height relief.
- `pbr-glass` (`pbr`) enables forward `AlphaMode::Glass` dielectric reflection + optional back-lit diffuse transmission via `override FORWARD_GLASS` (zero cost on opaque/mask); `texture-render-target` (`textures`, `vela-texture/render-target`) enables renderable `D2Array` allocation and `LayerMipGenerator`.
- `instance-uv-phase` and `instance-materials` (both zero deps) add opt-in per-instance UV phase and material/array slot overrides on `InstancedMesh` (zero GPU overhead when unused).
- `forward-ao` (`gpu`), `forward-transmittance` (`pbr`), and `forward-hooks` (`pbr,glsl`) extend `gpu::Renderer` without `hdr`; `shell-clip` (zero deps) and `asset-volume` (`asset`) stay pure CPU.
- `dag_cull.glsl` compiles under `gpu`; `gpu-driven` gates `MULTI_DRAW_INDIRECT_COUNT` for both whole-instance Hi-Z culling and DAGs.
- `showcase` = `texture-rgba8, textured-geometry, ibl, hdr-transparency`; `gameplay` = `character, input, events, prefab, navigation, ui`.
- `water`/`fluid` enable explicit SIMD kernels in `vela-water`/`vela-fluid`.

## `vela::prelude::*` vs Explicit Imports

- **Always in `prelude`:** `App, Hook, Plugin, Resources, Schedule, Stage, Time, World`, `Object, Scene, SceneError, Transform`, `Camera, Hit, Light, RenderList, ViewError, frustum_planes`, `BeveledBoxOptions, Bounds, BoxFace, Color, ColorHex, Geometry, Material, Mesh, SurfaceDetail, Vertex, VertexAttributes`, `DirectionalLight, HemisphereLight, PointLight, RectAreaLight, SpotLight`, `Clock, Group, InstancedMesh, Lod, LodGroup, LodGroupEntry, Raycaster`, `WorldPos`, `BoundingSphere`, `FixedStep, FramePacing, Interpolation, SimulationTick`, `glam::{Affine3A, Mat3, Mat4, Quat, Vec2, Vec3, Vec4}`.
- **Feature-gated in `prelude`:**
  - `clouds`: `CloudBatch, CloudData, CloudInstance, CloudSphere, Orbital, Sphere` *(cloud, not physics!)*, `SphereCloud`
  - `virtual-geometry`: `ClusterDag, DagBuildConfig`
  - `shader`: `CompiledShader, NodeMaterial, ShaderContract, ShaderError, tsl`
  - `animation*`: `Animation{Clip, Track, Mixer}, Pose, Skeleton, Skin, MorphTargets`
  - `audio*`: `Clip, Mixer, Voice, Playback, Audio{Bus, Command, Control, Error, Handle, Renderer, Listener, Source, Scene}, VoiceBudget, VoiceStats, TieBreaker, Emitter, Listener, Occlusion, OcclusionCacheConfig, OcclusionStats, Reverb, ReverbSettings`
  - `gameplay*` / `ui*`: `Events, GameplayEvent, Trigger`, `Actions, Control`, `NavGrid, Pathfinder, Route`, `Prefab`, `Ui, UiInput, button, column, menu, row, text, kit`
  - `transmission` / `software` / `pbr` / `time` / `replay`: `Dielectric`, `Canvas`, `AlphaMode, MaterialTable, PbrMaterial`, `TimeScale`, `Replay`
  - `csm|hdr`: `FogFalloffCurve, FogSettings, FroxelFogConfig, GodRayConfig, HeightFogLayer, LocalFogShape, LocalFogVolume, PhaseModel, WeatherZone, WeatherZoneShape`
- **Explicit imports (not in `prelude`):** `vela::{physics, fluid, water, sand, particles, aetherloom, gpu, lighting::LightingPipeline, lighting_contracts /*shader-contracts*/, post, asset, texture, devtools, hud, vela_shader, glam::FloatExt}`.
- **Top-level crate re-exports:** `vela::glam`, `vela::time` (always); `vela::bytemuck` (`asset|gpu`); `vela::wgpu` (`gpu`); `vela::winit` (`desktop`, non-wasm/mobile); `vela::font8x8` (`hud`); `vela::devtools::json` (`devtools`).

## Workspace Crates

`vela-engine` (lib `vela`) re-exports subsystem crates behind feature flags. Companion workspace crates: `vela-animation`, `vela-audio`, `vela-bake` (CLI/library asset baker), `vela-devtools`, `vela-fluid` *(separate from physics)*, `vela-ibl`, `vela-lighting`, `vela-navigation`, `vela-optics`, `vela-particles` (includes `aetherloom`), `vela-physics`, `vela-post`, `vela-sand`, `vela-shader`, `vela-texture`, `vela-time`, `vela-ui`, `vela-water`, `vela-web` (wasm32 WebGPU host).
