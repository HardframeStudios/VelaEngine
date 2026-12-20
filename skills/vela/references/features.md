# Find an API or trim a build

`Cargo.toml` defines Vela's feature graph (`cargo add vela-engine`, lib `vela`; crates.io `vela` is unrelated). `src/lib.rs` defines the public namespaces and prelude. `#[cfg(feature = "taa")]` in your binary tests a feature of **your binary**, not Vela. Check effective features with `cargo tree -e features -i vela-engine`.

## Native app recipes (`default-features = false`)

`vela-engine = { version = "0.1", default-features = false, features = [...] }`, or `cargo add vela-engine --no-default-features --features devtools,taa`.

| Task | Dependency features (comma separated) |
| --- | --- |
| [Live PNG and comics](devtools.md#live-media), optional H.264 clips | `devtools-capture` (default); `devtools-video` adds FFmpeg pipe |
| Offscreen HUD + editor, no window created | `devtools,ui-kit` (add `input` for Actions; `ui-charts` includes `ui-kit`) |
| Custom wgpu passes with temporal post | `devtools,taa` |
| Forward `gpu::Renderer` + RGBA8 `MaterialTable` | `devtools,pbr,texture-rgba8` |
| Sun, shadows, clustered lamps, scalar meshes | `devtools,lighting` |
| Analytic aerial perspective, no volume compute passes | `devtools,aerial-perspective` (add `mip-blur` for distance filtering) |
| Directional sunset and wind-driven clouds in the HDR sky | `devtools,sunset-clouds` (no volume compute passes or cloud assets) |
| Layer handoff for streamed mesh LODs | `mesh-fade` (GPU coverage with nonzero `RenderList::lod_fade`) |
| Same, textured `LightingPipeline` + sky probe + post | `devtools,lighting,advanced-lighting,texture-rgba8,ibl,post` |
| Also DAG UVs, sorted Blend and temporal AA | `devtools,lighting,showcase,taa` |

`devtools` brings `diagnostics,desktop,hud,software` but doesn't start a server. `desktop` → `gpu` → `glsl`. `taa` → `post` → `gpu,hdr`. `lighting` **does not** imply `gpu`, `post`, `ibl`, or textured materials. `gameplay` bundles physics, input, events, navigation, prefabs and UI.

Missing `set_materials` with `pbr`? `advanced-lighting` adds the lit bindings and pulls `hdr,pbr`; `pbr` brings `textures` → `gpu`, **not** the RGBA8 format. Both `textured-geometry` and `hdr-transparency` pull `advanced-lighting`. `showcase` is just shorthand, not required for ordinary UV meshes. [Table setup](materials.md) · [array updates](material-arrays.md).

## Imports

`vela::` re-exports: `glam` (base), `bytemuck` (`asset` or `gpu`), `wgpu` (`gpu`), `font8x8` (`hud`), `winit` (`desktop`), `devtools::json` (`devtools`).

## Public namespace → gate → guide

All names are under `vela::`. **Base** means available with no default features; individual methods/types may need more. `prelude::*` is a convenience subset, not the full API.

| Namespace | Feature or scope | Task |
| --- | --- | --- |
| `runtime`, `time`, `glam`, `prelude` | base; `time` for scaling/deadlines, `replay` for logs | [Schedule](app.md) |
| `scene`, `three`, `view`, `large_world`, `prefab` | base except `prefab` | [Hierarchy, cameras, picking, origins](scene.md) |
| `store`, `workers`, `simd` | base | [Data & performance](core.md) |
| `diagnostics`, `simd_volumetric` | `diagnostics`; volumetric SIMD: `software` + (`hdr` or `csm`) | [Profiling & SIMD](core.md) |
| `geometry`, `clusters`, `dag`, `cloud` | base; `packed-vertices` for compact streams | [Mesh, LOD & clouds](geometry.md) |
| `obj`, `asset`, `texture` | `obj`, `asset`, `textures` respectively | [Import & bake](assets.md) |
| `streaming` | `gpu`; select streaming features below | [Residency & cache](streaming.md) |
| `gpu`, `software` | `gpu`, `software` | [Renderer choice](render.md) · [standalone](embedding.md) |
| `lights`, `lighting` | lights base; `csm` or `hdr` exposes lighting; add `gpu` for `LightingPipeline` | [Lighting](lighting.md) · [atmosphere](atmosphere.md) · [IBL](environment.md) |
| `shader`, `shader_contracts`, `vela_shader` | base; `glsl` for compiler, `gpu` for wgpu bridge | [GLSL & TSL](shaders.md) |
| `optics`, `post` | `transmission`, `post` respectively | [Glass](optics.md) · [HDR & TAA](post.md) |
| `animation`, `particles` | `animation`, `particles`, `aetherloom`, `gpu-particles`, `particle-sprites` | [Clips, poses & FX](animation.md) |
| `fluid`, `water` | `fluid`, `liquid`, `gpu-liquid`, `liquid-surface`, `water`, `ripples`, `droplet`, `gpu-water`, `pelagia` | [Flows & free surfaces](animation.md#water-and-effects) |
| `winit`, `pacing` | `desktop` on native desktop, not wasm/iOS/Android | [Window & pacing](desktop.md) |
| `input`, `events`, `navigation` | same-named features; `gamepad` adds controllers | [Input](input.md) · [Gameplay](gameplay.md) |
| `physics`, `collision` | `collision`; add `spatial`, `character`, `fracture` or `dynamics` | [Queries & movement](physics.md) |
| `audio`, `audio_scene` | `audio`, `audio-scene` | [Sound](audio.md) |
| `hud`, `ui`, `hud_kit` | `hud` for GPU; `ui` for both UI namespaces, `ui-kit`, `ui-charts` extend widgets | [Text](hud.md) · [Interaction](ui.md) |
| `devtools` | `devtools` | [Inspector, recorder & MCP](devtools.md) |

## Feature bundles

- **Lighting:** `lighting` bundles `csm,shadow-cache,hdr,gtao,contact-shadows,clustered-lights,volumetric-fog`. Separate: `area-lights` (native `RectAreaLight`), `local-shadows` (budgeted local shadow maps with static caching), `ssr`, `motion-vectors`, `temporal-upscaling`, `dynamic-resolution`. `optics` bundles `transmission` with `rough-transmission`, `dispersion`, `iridescence`, `volume-scattering`, `transmission-shadows`, `caustics`. Compiled ≠ enabled in settings.
- **[Materials](materials.md):** `pbr` for forward, `advanced-lighting` for lit materials. `showcase` groups `texture-rgba8,textured-geometry,ibl,hdr-transparency`. Texture containers (`ktx2`, `zstd`) ≠ GPU formats: choose `profile-bc`, `profile-astc`, `profile-etc2` or `texture-rgba8`, `texture-r8`, `texture-rg8`, `texture-r16`, `texture-rgba16f`, `texture-rgb9e5`, `texture-bc4`, `texture-bc5`, `texture-bc6h`, `texture-bc7`, `texture-etc2`, `texture-astc`, `texture-astc-hdr`. `texture-all` compiles all, not a guarantee of hardware support.
- **Streaming:** `asset-cache` → add `async-asset` for jobs. `resource-streaming` combines `range-streaming`, `texture-buckets`, `visibility-streaming` including `texture-streaming`. `mip-reuse`, `gpu-driven`, `pipeline-cache` are separate.
- **Animation:** `animation-blending`, `animation-state`, `root-motion`, `skinning`, `morph-targets`, `animation-asset`, `gpu-skinning` select different stages.
- **Sound:** `audio-voices`, `audio-output`, `audio-spatial`, `audio-hrtf`, `audio-occlusion`, `audio-room`, `audio-reverb`, `audio-asset`, `audio-stream` plus `audio-wav`, `audio-flac`, `audio-opus` or `audio-vorbis` as needed.
- `default`, `example-sound`, `atom`, `audio-demo`, `animation-demo`, `streaming-demo` are bundles, not module names.
