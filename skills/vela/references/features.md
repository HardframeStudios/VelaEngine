# Find an API or trim a build

Paths below are relative to **the Vela checkout your app uses**. For an existing app inspect `cargo tree -e features -i vela`, the dependency in its `Cargo.toml`, then Vela's `[features]` and `src/lib.rs` at that revision. Feature names go on the dependency; `#[cfg(feature = "taa")]` in your binary tests a feature of **your binary**, not Vela. Other dependencies can enable features too.

```toml
# In the app's [dependencies]; adjust path. Native, own loop, HUD, temporal post and live inspection.
vela = { path = "vendor/vela", default-features = false, features = ["devtools", "taa"] }
```

- Standard app: keep defaults, add e.g. `gameplay` for physics + input + events + navigation + prefab + UI. Minimal native lit app: `devtools,lighting,taa`. Minimal custom host: `devtools,taa`. Add `input` for `Actions`. `devtools` brings `diagnostics,desktop,hud,software` but doesn't start a server. `desktop` → `gpu` → `glsl`. `taa` → `post` → `gpu,hdr`. `lighting` **does not** imply `gpu`, `post`, `ibl`, or textured materials.
- Reuse `vela::glam`, `vela::gpu::wgpu` (30), `vela::winit` (0.30) and `vela::devtools::json`. `pollster`, `anyhow`, image decoders, etc. used by examples aren't automatically app dependencies. `glam` here uses `std` without its default features; use [Camera](scene.md) rather than assuming particular projection helpers exist.
- In the engine checkout run `cargo run --release --example embedded --no-default-features --features devtools,taa -- --headless`. In an external app `--features` targets the app; edit the dependency or qualify `vela/feature`. A reduced library check isn't a runnable application. Keep DevTools connected in demos.

## Public namespace → gate → guide

All names are under `vela::`. **Base** means available with no default features; individual methods/types may need more. `prelude::*` is a convenience subset, not the full API.

| Namespace | Feature or scope | Task |
| --- | --- | --- |
| `runtime`, `time`, `glam`, `prelude` | base; `time` for scaling/deadlines, `replay` for logs | [Schedule](app.md) |
| `scene`, `three`, `view`, `large_world`, `prefab` | base except `prefab` | [Hierarchy, cameras, picking, origins](scene.md) |
| `store`, `workers`, `simd`, `diagnostics`, `simd_volumetric` | base; `diagnostics` for profiling; volumetric SIMD: `software` + (`hdr` or `csm`) | [Data & performance](core.md) |
| `geometry`, `clusters`, `dag`, `cloud` | base; `packed-vertices` for compact streams | [Mesh, LOD & clouds](geometry.md) |
| `obj`, `asset`, `texture` | `obj`, `asset`, `textures` respectively | [Import & bake](assets.md) |
| `streaming` | `gpu`; select streaming features below | [Residency & cache](streaming.md) |
| `gpu`, `software` | `gpu`, `software` | [Renderer choice](render.md) · [standalone](embedding.md) |
| `lights`, `lighting` | lights base; `csm` or `hdr` exposes lighting; add `gpu` for `LightingPipeline` | [Lighting](lighting.md) · [atmosphere](atmosphere.md) |
| `shader`, `shader_contracts`, `vela_shader` | base; `glsl` for compiler, `gpu` for wgpu bridge | [GLSL & TSL](shaders.md) |
| `optics`, `post` | `transmission`, `post` respectively | [Glass](optics.md) · [HDR & TAA](post.md) |
| `animation`, `particles` | `animation`, `gpu-particles` | [Clips, poses & FX](animation.md) |
| `winit`, `pacing` | `desktop` on native desktop, not wasm/iOS/Android | [Window & pacing](desktop.md) |
| `input`, `events`, `navigation` | same-named features; `gamepad` adds controllers | [Input](input.md) · [Gameplay](gameplay.md) |
| `physics`, `collision` | `collision`; add `spatial`, `character` or `dynamics` | [Queries & movement](physics.md) |
| `audio`, `audio_scene` | `audio`, `audio-scene` | [Sound](audio.md) |
| `hud`, `ui`, `hud_kit` | `hud` for GPU; `ui` for both UI namespaces, `ui-kit`, `ui-charts` extend widgets | [Text](hud.md) · [Interaction](ui.md) |
| `devtools` | `devtools` | [Inspector, recorder & MCP](devtools.md) |

## Add only the capabilities you use

- **Lighting:** `lighting` bundles `csm,shadow-cache,hdr,gtao,contact-shadows,clustered-lights,volumetric-fog`. Separate: `ssr`, `motion-vectors`, `temporal-upscaling`, `dynamic-resolution`. `optics` bundles `transmission` with `rough-transmission`, `dispersion`, `iridescence`, `volume-scattering`, `transmission-shadows`, `caustics`. Compiled ≠ enabled in settings.
- **[Materials](materials.md):** `pbr` for forward, `advanced-lighting` for lit materials. `showcase` groups `texture-rgba8,textured-geometry,ibl,hdr-transparency`. Texture containers (`ktx2`, `zstd`) ≠ GPU formats: choose `profile-bc`, `profile-astc`, `profile-etc2` or `texture-rgba8`, `texture-r8`, `texture-rg8`, `texture-r16`, `texture-rgba16f`, `texture-rgb9e5`, `texture-bc4`, `texture-bc5`, `texture-bc6h`, `texture-bc7`, `texture-etc2`, `texture-astc`, `texture-astc-hdr`. `texture-all` compiles all, not a guarantee of hardware support.
- **Streaming:** `asset-cache` → add `async-asset` for jobs. `resource-streaming` combines `range-streaming`, `texture-buckets`, `visibility-streaming` including `texture-streaming`. `mip-reuse`, `gpu-driven`, `pipeline-cache` are separate.
- **Animation:** `animation-blending`, `animation-state`, `root-motion`, `skinning`, `morph-targets`, `animation-asset`, `gpu-skinning` select different stages.
- **Sound:** `audio-voices`, `audio-output`, `audio-spatial`, `audio-hrtf`, `audio-occlusion`, `audio-room`, `audio-reverb`, `audio-asset`, `audio-stream` plus `audio-wav`, `audio-flac`, `audio-opus` or `audio-vorbis` as needed.
- `default`, `example-sound`, `atom`, `audio-demo`, `animation-demo`, `streaming-demo` are bundles, not module names. Check each `[[example]].required-features`; don't prescribe `--all-features` to fix an unexplained import.
