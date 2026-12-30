---
name: vela
description: >-
  Build, optimize, modify, and debug Rust 3D/2D apps, games, renderers, shaders,
  simulations, and asset pipelines with VelaEngine (Cargo crate `vela-engine`,
  library `vela`), `vela-bake`, and `vela-web`. Use this skill whenever a task
  involves Vela scenes, `App`, `winit`/`wgpu` desktop or wasm32 WebGPU hosts,
  `LightingPipeline` (PBR, CSM, `RectAreaLight`, local shadows, baked light,
  IBL, fog/volumetrics, optics, TAA/AgX post), `GpuSkin`/animation,
  `SpatialWorld` physics/ragdolls, fluids/water/particles, spatial audio,
  `Actions` input, `ui`/HUD/editors, custom GLSL 450 `ShaderContract`/TSL,
  `.vela`/`.vanim`/`.vaud` baking, Cargo features, performance tuning, or DevTools MCP — even for
  quick API lookups or compile errors. Skip when working on other Rust engines
  (Bevy, Fyrox, Macroquad) or the unrelated `vela` crate on crates.io.
license: Vela Public License 1.0 (see repository LICENSE)
compatibility: Rust 2024; wgpu (desktop native and wasm32 WebGPU)
---

# Vela Engine

`vela-engine` (`0.1.15`, lib `vela`) → `use vela::prelude::*;` (crates.io `vela` is unrelated; avoid `git =` on SHA-256 repos).
Re-exports: `vela::{glam, time}` (base); `bytemuck` (`asset|gpu`), `wgpu` (`gpu`), `winit` (`desktop`, non-wasm/mobile), `font8x8` (`hud`), `devtools::json` (`devtools`). Check gates: `cargo tree -e features -i vela-engine`.
Conventions: RH, `+Y` up, cam `−Z`, reverse-Z (`near→1, far→0`, `GreaterEqual`), linear RGB (`0xRRGGBB` sRGB→linear), tangent normals `+dP/dv` (`vela-bake` auto-flips glTF G).

## Hard Invariants (Cross-Cutting)

- `App::step` updates state/transforms only (no window/GPU/render — keeps fixed-step and headless runs deterministic). `#[cfg(feature = "...")]` in your binary checks *your* crate, not `vela-engine`.
- `default` omits `pbr`, `advanced-lighting`, `ibl`, `hdr-transparency`, `asset`, `animation`, `baked-light` and pulls `example-sound` (`cpal`) + `pelagia` — prefer `default-features = false`.
- `world_matrix` / `is_visible` stay stale until `scene.update_world()`; never mutate transforms between `capture_view` and `render_captured`.
- `prelude::Sphere` is `CloudSphere`, not `physics::Sphere` (import `vela::physics::Sphere as PhysSphere`).
- Input uses `Actions<A>` (no `Input` struct). `SpotLight` cone = half-angle radians; `Camera::perspective` FOV = vertical degrees.
- Built-in GPU passes read `Vertex { position, normal }` + `uvs` only (`with_colors`/`with_tangents` ignored). Custom opaque mesh code in `LightingPipeline` uses one `surface-shader` function; full custom passes use GLSL `#version 450` + `ShaderContract` in `render_captured_with_effects`.
- Keep `devtools` enabled while developing; verify visually via MCP/offscreen captures and `DebugView`. Pass exact `references/*.md` paths when delegating to read-only subagents.

## References (1-Hop — Load Only What Applies)

- **Core & Platforms:**
  - [features.md](references/features.md) — Cargo feature recipes, default-feature gotchas, `prelude` vs explicit imports, `glam 0.34`, crates
  - [app.md](references/app.md) — `App`, `World`, `Resources`, `Schedule`/`FixedStep`, `Stage`, `Hook`, `Plugin`, `vela-bake` CLI install
  - [scene.md](references/scene.md) — `Scene`, `Object`, `Transform`, `Camera`, `RenderList`, picking, `Prefab`, `WorldPos` large worlds
  - [core.md](references/core.md) — `FrameTimes`, `workers` thread pool, `Column<T>`, `simd` dispatch, `TimeScale`, `app.profile`
  - [performance.md](references/performance.md) — feature pruning, batching/instancing, prewarming, shadow cache, pass reuse, picking/physics/CPU hot loops
  - [desktop.md](references/desktop.md) — `WindowHost`/`run_window_with`, raw `winit` + `Surface`, `FramePacer`, `Preview`, headless helpers
  - [web.md](references/web.md) — `vela-web` wasm32 WebGPU `Host`/`WebApp`, `wasm-bindgen` build, `fetch`, touch/pointer lock, 16-tex cap
- **Geometry & Assets:**
  - [geometry.md](references/geometry.md) — `Geometry` primitives/validation, `Mesh`, `InstancedMesh`, `LodGroup`, DAGs, packed vertices
  - [procedural.md](references/procedural.md) — `Geometry::surface` parametric meshes/terrain, live subtree swaps, parallel builds
  - [assets.md](references/assets.md) — `.vela` archives, `vela-bake` glTF/OBJ/KTX2/V6 lightmaps, `Component`, LOD instantiate, `ColorManagement`
  - [streaming.md](references/streaming.md) — `AssetLoader`, `ResidencyManager`, `ResourceBudget`, texture/range/visibility/instance streaming
- **Rendering, Lighting & Shaders:**
  - [render.md](references/render.md) — `gpu::Renderer`, `Canvas`, `RenderError`, frustum planes, hooks, browser `PipelineSet`, `PassTimings`
  - [lighting.md](references/lighting.md) — `LightingPipeline`, lights, CSM/local shadows, clustered lights, `ScreenViews`, `baked-light`, `surface-shader`, decals, `DebugView`
  - [materials.md](references/materials.md) — `PbrMaterial`, `MaterialTable`, `AlphaMode` (`Blend`/`Glass`), wrap modes, `SurfaceDetail`
  - [material-arrays.md](references/material-arrays.md) — `texture-buckets*`, `upload_materials_with_extra`, in-place layer edits, ORM+height POM
  - [environment.md](references/environment.md) — `ibl` probes, `Environment`/`EnvironmentLayout`, multi-environment slots, `Probe::bake`
  - [atmosphere.md](references/atmosphere.md) — height/froxel fog, god rays, aerial perspective, GTAO, contact shadows, SSR, `MipBlur`/`HdrBlurMips`, `MeshFade`
  - [optics.md](references/optics.md) — `Dielectric` lenses, dispersion, iridescence, rough transmission, caustics, `SceneOptics`, `SkyPass`
  - [post.md](references/post.md) — `PostProcessor`, `PostSettings`, TAA, AgX/PBR-Neutral grading, bloom/grain, pre-tonemap/display hooks, DRS
  - [shaders.md](references/shaders.md) — GLSL `#version 450` + `ShaderContract`, `CompiledShader` reflection, TSL `NodeMaterial`, shared `.glsl`, `build.rs`
  - [embedding.md](references/embedding.md) — custom `wgpu` passes in `LightingPipeline`, `ScreenTargets`, binding budgets, vis-buffer unpacking
- **Animation & Simulation:**
  - [animation.md](references/animation.md) — `.vanim` V3/V4, `GpuSkin`/`SkinMesh`, `AnimationMixer`/layers, `Skeleton`, `MorphTargets`, root motion
  - [physics.md](references/physics.md) — `SpatialWorld`, `Collider`/`Shape`/`Ray`, `PlanePatchCache`, `Dynamics`, `articulated` ragdolls, `Voronoi`, crawlers
  - [fluids-water.md](references/fluids-water.md) — `Liquid`, `LiquidSurface`, `LiquidPass`, `HdrLiquidResolve`, `HdrWaterPass`, `Ripples`, `WaterPatch`, `Fluid`
  - [particles.md](references/particles.md) — `sand` surfaces, pouring and avalanches, CPU `Particles`/`Style`, `Sprites`/`Stream`/`SpriteLight`, `Aetherloom`, GPU compute `Particles`
- **Gameplay, Audio & UI:**
  - [input.md](references/input.md) — `Actions<A>`, `Control`/`State`, mouse wheel, gamepad (`Gilrs`), `OrbitRig`/`OrbitInput`
  - [gameplay.md](references/gameplay.md) — `Events`/`GameplayEvent`, `Sensor`, `Markers`, `NavGrid`/`Pathfinder`/`Route`/`Steering`, `Replay<T>`
  - [audio.md](references/audio.md) — `AudioRenderer`, `Playback`, `SendGain`, HRTF (`Bank`/`with_hrtf`), `Reverb`/`Room`/`BiquadFilter`, `AudioScene`, `.vaud`/QOA
  - [hud.md](references/hud.md) — immediate `Hud`, `hud-images`, `MfdLayout`/`DockPointer`, `SoftwareHud`
  - [ui.md](references/ui.md) — retained `Ui`/`ui-kit`, `Paint`, `Command`, dropdowns, virtual lists, `ColorEditor`/`color_input`, charts
  - [editors.md](references/editors.md) — editor `Surface` (`ui`/`tree`/`origin`/`zoom`), hit-testing, `canvas_drag`, headless `--script` verification
- **Verify & Debug:**
  - [devtools.md](references/devtools.md) — `Inspector`, `LiveBridge`, `DebugDraw`, HTTP/MCP (`:53353`), readback PNG/PPM, video/comic, custom commands
  - [capture.md](references/capture.md) — headless offscreen capture setup, `Inspector::readback` limits, PNG/PPM saving
  - [coordinates.md](references/coordinates.md) — RH frames, reverse-Z, cubemap/UV/atlas orientation debugging, visual comparison protocol
  - [troubleshooting.md](references/troubleshooting.md) — symptom → fix lookup for compile errors, black frames, lighting, WebGPU limits, sim bugs
