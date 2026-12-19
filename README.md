# Vela

## Installation

```toml
[dependencies]
vela-engine = "0.1"
```

The library crate is named `vela`, so imports use `vela::...`. Companion crates are published separately as `vela-shader`, `vela-lighting`, `vela-audio`, `vela-physics`, `vela-animation`, `vela-optics`, `vela-post`, `vela-texture`, `vela-ibl`, `vela-time`, `vela-ui`, `vela-navigation`, `vela-particles`, `vela-devtools` and `vela-bake`.

## License

Vela is licensed under the **Vela Public License v1.0** (`LICENSE`), a custom copyleft license based on the GNU GPLv3. It is not the GNU GPL and is not published, approved or endorsed by the Free Software Foundation.

- **Commercial use is permitted** — sell copies, charge for services, or use Vela in commercial products and network services.
- **No hidden development** — every use of Vela (private, internal, commercial or as a network service) requires publishing the complete corresponding source under the Vela Public License within 30 days (section 2a).
- **Author exception** — the engine authors (Rinat, Yahook) are exempt from the license conditions and may use, relicense or dual-license their own work under any terms (section 18).

## Architecture & Invariants

- **Coordinates & depth:** right-handed, `+Y` up, `-Z` camera forward, radians, linear RGB, Reverse-Z `[1..0]`.
- **API & safety:** all engine modules, types, fields, and functions are `pub`; workspace denies `unwrap_used`, `expect_used`, `allow_attributes`, and `too_many_arguments` (`clippy.toml`).
- **Shaders:** unified **GLSL (`#version 450`) + TSL (`NodeMaterial` Rust arena) → `ShaderContract` → WGSL → `wgpu`** pipeline via `vela-shader`. Built-in engine shaders (`src/shaders/*.glsl`, `crates/vela-lighting/src/shaders/*.glsl`) compile and validate at build time in `build.rs` into `OUT_DIR` WGSL; shared headers (`lighting.glsl`, `lod.glsl`, `material_maps.glsl`) live in `crates/vela-shader/shaders` and resolve through `vela_shader::preprocess_file`; custom materials compile at build time or runtime through `vela::shader`, `NodeMaterial`, `Renderer::with_glsl`, and `Renderer::with_node_material`.

## Modules

| Module | Implementation |
| --- | --- |
| `scene`, `store` | Generational `Object` handles, sparse-set `TypeIdHasher` columns with a per-row change log, iterative dirty-subtree `Affine3A` sync. |
| `runtime` | Deterministic integer-ns `Schedule` (`Startup` → `PreUpdate` → bounded `FixedUpdate` → `Update` → `PostUpdate` → sync → `Extract`), `Plugin`, borrowed native `Hook`. |
| `view` | Reverse-Z `Camera`, count/prefix/scatter `RenderList` batching (`80 B` `Instance`), retained `InstanceTable` (structure-of-arrays world boxes + packed instances per mesh row, refreshed from `Graph::last_synced` and the `Column` change log), interned `MeshKinds` (rows that share geometry, levels, layers and flags share one `u32` kind, so `RenderList::classify` reads 8 B per visible row and `classify_parallel` splits the frame across `workers`), Jacobian singular-value `lod_pixels` bound, Möller–Trumbore + analytical sphere `pick`. |
| `clusters` | `Geometry::clustered` / `Mesh::with_clusters`: triangles reordered by median splits into compact runs with their own boxes. A clustered instance that crosses the frustum is culled cluster by cluster with the `simd` kernel and drawn as merged index ranges of the geometry pool, in one indirect multi-draw when the device allows it. Same shaders and depth as whole meshes. |
| `dag` | `Geometry::virtualized`: leaf meshlets from Morton slices, then per level a position weld that names a position by its first vertex (so the per-vertex tables of a level are read nearly in order), open borders (edges with a vertex private to one cluster are settled inside it), groups that share the most border (from each cluster's deduplicated vertex list), quadric simplification of every group with refitted normals, and a two-way sampled surface error as the group's bound. A group that is a sheet (`SheetTally`: all but a sixty-fourth of its area clearly faces one axis, so a zero-area face or an upright ear on a straight border has no say) keeps each such face facing that axis the same way and as clearly, which rules out folds and faces tilted upright; a mesh that is one sheet as a whole, as a terrain is, keeps that axis in every group of every level. On any mesh, a collapse may not leave a thin face between three locked vertices (`LOCKED_FACE_HEIGHT`): that is the ear along a straight group border, which nothing at that level could mend. A sample is first tried against the faces its neighbours landed on, then against the faces of its grid cell, in both cases only those it projects onto; the rest search the grid ring by ring (a tree only where faces stack up in a cell), and the bound is the same. An edge midpoint is sampled once for both of its faces, and a centroid that the normal refit already projected within the bound is not sampled again. The collapse queue (`EdgeHeap`) moves an edge when its cost changes instead of leaving a stale entry, the collapse check walks the faces around each end once, and the refit measures a point against the faces around a vertex eight at a time (`closest_distances2`, same bits as the scalar reference). The parallel stages run on `workers`; the DAG does not depend on their count. |
| `simd` | Box-vs-frustum and box-vs-cascade culling kernels, 8 boxes per step with AVX2 (detected at run time), 4 with SSE2 or NEON, scalar elsewhere; `cull_boxes` leaves a block once two planes reject all of it. A cull of 32,768 boxes or more is split across up to eight `workers` (`PARALLEL_CULL_BOXES`, one per 8,192 boxes, after `workers::admit`): at that size one core reads the six streams at memory speed. All paths return identical bits. |
| `workers` | Scoped pool for frame-sized jobs. The caller and the helpers claim worker indices under one lock, so a job never waits for a helper the scheduler has not woken; `admit` stops waking helpers after jobs that finished without them. `parallel_for` hands out indices, `parallel_map` collects their results in order and `parallel_concat` joins slices into one buffer, whose pages each worker touches first. |
| `cloud`, `gpu::cloud` | `32 B` `Sphere`, `Arc<CloudData>` instanced `SphereCloud` (`32 B` `CloudInstance`), stochastic prefix LOD, `aarch64` NEON 4-sphere culling, **QAVR v3** GPU pipeline (`dispatch_workgroups_indirect` `256`-particle `WorkTile`s, Mara–McGuire bounds, RGB565 + 16-bit IEEE Reverse-Z compute micro-splats `≤ 7 px`, exact ray-sphere macro quads with analytical `frag_depth`). |
| `shader` (`vela-shader`) | Unified `GLSL (#version 450)` + Three.js-style `TSL` (`NodeMaterial`, flat hash-consed CSE arena) pipeline targeting a common `ShaderContract` → WGSL → `wgpu`; build-time engine shader compilation plus runtime `compile_glsl_str`, `NodeMaterial::compile`, `Renderer::with_glsl`, and `Renderer::with_node_material`. `Background::spawn(|| device.create_render_pipeline(..))` compiles on its own thread and `finish()` joins it: the five pipelines that carry the whole lighting model (0.65–0.9 s each in the driver) build side by side, so a cold `LightingPipeline::new` takes 1.5 s instead of 3.6 s on an RTX 4060 Ti. |
| `gpu`, `hud`, `diagnostics` | `gpu::request_device` (adapter-sized buffer limits, optional features), `gpu::instance_descriptor` (release builds drop wgpu's indirect-draw validation pass; `WGPU_VALIDATION_INDIRECT_CALL=1` restores it), shared `GeometryPool` (one vertex and one index buffer for all geometry, also bindable as `STORAGE`), persistent `InstanceBuffer` (one record per mesh row, only changed rows uploaded; draws carry `u32` rows), `wgpu 30` forward + comparison shadow `Renderer`, TBDR `StoreOp::Discard` passes (`begin_pass_fast`), single-draw bit-packed `Hud`, async `PassTimer`, ring-buffered `FrameTimes<N>`. |
| `pacing` | `FramePacer` for `winit` loops. `Window::request_redraw` is paced by the display on Wayland whatever the present mode, so an uncapped loop draws from `about_to_wait` under `ControlFlow::Poll` (`pacer.about_to_wait(events, vsync)`), keeps `RedrawRequested` for vsync, and waits while the window is occluded or its surface has no image. Every windowed example uses it and takes `--vsync`. |
| `lighting` (`vela-lighting`) | `LightingPipeline::render(&queue, &mut scene, camera, &target)` (`render_with` appends overlay passes to the same submission); `forward_lit.glsl` shades through one `shade(Surface)`; optional `gpu::Occlusion` (`renderer.occlusion = Some(Occlusion::new(&device))`): two-phase GPU occlusion culling of cluster ranges against a `gpu::DepthPyramid` (`R32Float` farthest-depth mip chain of the reverse-Z depth). A compute pass writes the indirect draws: first what the previous frame's depth does not hide, then, after a pyramid of that depth, whatever else is in sight, so no visible range is ever skipped. Each phase is one pass: its stages chain through indirect arguments that single-thread `prepare_*` entries write into a second buffer (`gpu_cull::prepare`). Additive multi-stage UE-class lighting pipeline: Stage 1 closed-form CSM + dyadic circumsphere + texel snapping + NEON 4-wide light-box culling + tangential normal offset + receiver-plane PCF with blocker-dependent penumbrae (`csm`); Stage 2 dual-state static/movable shadow caching (`shadow-cache`); Stage 3 `Rgba16Float` HDR target + zero-overdraw prepass + orthogonal direct/indirect split (`hdr`); Stage 4 cosine-domain GTAO + analytical world Bent Normals + cross-bilateral filter, one invocation per raw texel so a `4×4` block is read once (`gtao`); Stage 5 early-out Reverse-Z screen-space contact shadows (`contact-shadows`); Stage 6 64-lane tile-column Forward+ light grid (`clustered-lights`). |
| `software` | Reverse-Z triangle + analytical sphere and orbital rasterizer. Scoped standard-library threads project cloud spans in parallel, then shade disjoint `16×16` tile rows. |
| `devtools` | Optional `vela-devtools` loopback inspector (`127.0.0.1:53353`) + stateless JSON-RPC 2.0 MCP (`/mcp`). The periodic frame capture runs only while a client asks for it (`Hub::watched`, `Audience`); an idle inspector costs the frame nothing. `Inspector::update` does the same for hosts that hand it their `App`: without a watcher it only steps. |


## Photographic post-processing (`post` / `vela-post`)

Optional Cargo features: `temporal-upscaling` reconstructs a full-resolution image from a smaller render target, `dynamic-resolution` adjusts that scale to a frame-time budget, `motion-vectors` exports per-pixel motion, and `ssr` enables screen-space reflections.

```sh
cargo run --release --example volumetrics -- --post rain
cargo run --release --example volumetrics -- --headless --post underwater --output /tmp/underwater.ppm
cargo run --release --example volumetrics -- --benchmark --post bodycam --save
```

**O** cycles Off → Clean → Bodycam → Rain → Underwater. The benchmark compares
all five on the same camera path, including submission and completion time. The
HUD's lighting timestamps stop before post; frame time includes it.

```rust,ignore
pipeline.enable_post(vela::post::PostSettings::bodycam()); // once
pipeline.post_delta_seconds = dt; // seconds, every frame
pipeline.render(&queue, &mut scene, camera, &target)?;
```

The default features include the crate, but a pipeline with `post = None` keeps
the fused lighting resolve. The chain runs in the same submission after meshes
and sphere clouds, before overlays. It requires the HDR stage and Lit view.
`PostSettings::linear()` starts neutral. For a custom curve **before** the chain:

```rust,ignore
pipeline.enable_post(vela::post::PostSettings::linear());
if let Some(post) = &mut pipeline.post {
    post.set_pre_tonemap(Some("return radiance / (1.0 + radiance);"))?;
}
```

This GLSL body receives `vec3 radiance` and `vec2 uv`. It runs before exposure;
set lighting exposure to 1 for passthrough. For an external chain instead, leave
`post = None` and set `settings.hdr.linear_output = true`: lighting writes raw
RGBA16F to `pipeline.renderer.screen.hdr_view`, **not** the display target.
For extended highlights use a float output and `color.peak_white > 1`; this is
linear display headroom, not PQ/HLG encoding. Leave `color.gamma = 1` for sRGB
attachments. The display transfer is then applied once by the attachment.

`PostProcessor::encode` also works standalone. Use one per view, supply actual
`jitter_uv` in `PostFrame` and use `jitter_projection` only for rasterization.
TAA stores unexposed, unblurred color and reverse depth. `LightingPipeline`
reuses visibility IDs for independent mesh and instance motion in TAA and shutter
blur. It uploads transforms only for moving rows, not a full-screen velocity
attachment. Standalone callers can use `encode_with_objects` or supply
`PostInputs.velocity` (current minus previous unjittered UV in XY, optional
previous reverse Z in Z). Explicit velocity takes precedence and also supports
vertex deformation. Call `reset_history()` on teleports. Resize, scene/camera
changes and rebases reset automatically in `LightingPipeline`.

A 256-lane GPU pass computes sun visibility and a center-weighted log-luminance
histogram. `exposure.percentiles` defaults to `[0.05, 0.95]` to reject deep
shadows and hot highlights; use `[0., 1.]` for the full range. Bloom uses
RG11B10F when enabled on the device, otherwise RGBA16F. The final pass combines
lens effects, refractive glass, depth-dependent water absorption and caustics
with a precomputed color matrix. `settings.color = settings.color.with_daylight(5000., 0.)`
neutralizes a 5000 K illuminant; `color.white_balance` applies additional RGB
gains. No pixel readbacks, CPU image loops or extra queue submissions are needed.

## Rendering ranges and budgets

- **Shadow precision:** The shadow rasterizer uses `f32` world coordinates. For cameras travelling more than roughly 250 m from the origin, use `Scene::spawn_at_world` or `Scene::set_world_pos` for world anchors (including the camera) and call `scene.rebase_origin(camera_world_position, 256.0)` before extraction. It shifts `WorldPos` nodes, not arbitrary local transforms, and invalidates cached pages only on a cell change. Smaller cells may be necessary for very fine shadow texels.
- **Light units:** `DirectionalLight::source_radius` and `SunLight::source_radius` are now angular radii in radians (default `0.00465`), not filter multipliers. A visible fog sun disk overrides this radius for shadows and shafts. Point and spot `decay` control distance power; `LocalLight::with_falloff_exponent` changes the range window separately.
- **Shadow caster detail:** `CascadeConfig::penumbra_lod` (default `0.25`) lets a caster drop detail finer than that fraction of the penumbra it casts on the receivers under it: the sun's angular radius blurs a canopy's shadow long before it reaches the ground. `0.0` holds every caster to one shadow texel, as before, at about 1.5× the shadow-pass cost in the garden.
- **Virtual geometry:** GPU cluster draws use self-contained DAG pages. Indexed fallbacks allocate the base mesh on first use. `quantize_vertices: false` stores full positions and normals per level. The LOD fade finishes at the requested pixel budget when pages are resident. Irreducible meshes can have multiple pinned coarsest pages, which take precedence over a smaller streaming budget.

## Garden · Wildwood

Explore a procedurally seeded forest with a moving 14×14 grid of 12 m plots.
Eight surrounding grids replay the same seeded trees at lower detail out to a 228 m
horizon. Follow the winding trail past mossy granite, bracken and seeding grass.
The sun illuminates both sides of leaves. Its angular size softens the shafts
cast by gaps in the canopy. Only the two crown layers sway; trunks and branch
forks stay in the static shadow cache.
WASD moves, left Shift accelerates, and holding Space climbs up to 36 m above eye level.
Release Space to land. Click once to capture the mouse for free look. Click again to walk toward the ground
at the centre of the view. WASD or Space cancels the walk. Esc releases the mouse,
then Esc exits. Dragging and arrow keys also work without capture.
Q/E rotates the sun, P pauses animation, 7 toggles sun shafts, 8 toggles edge
smoothing (`--no-aa` starts without it), I expands the live statistics and H hides
the HUD. The AA time uses the `tonemap` timing slot; ACES runs in the lighting pass.

The default preset runs GPU virtual geometry on the terrain, granite and trunks.
Leaves, twigs and grass stay instanced to preserve thin silhouettes. It uses
four 2048² shadow cascades, half-resolution shadow-marched shafts, two-pass Hi-Z
occlusion and uncapped presentation. `--shadow-size 4096` selects higher resolution shadows.

- Press `P` to freeze the wind. Press `G` to see the actual visible geometry clusters
  in colour against grey whole meshes. Move toward a trunk to inspect refinement.
- Press `C` to compare against whole meshes and `O` to toggle Hi-Z. The HUD shows
  asset LOD depth, submitted DAG tiles and occlusion counters. The CPU triangle
  count excludes GPU cut selection.
- Press `G` again for lighting, `T` to orbit the sun and `Tab` to cycle cascades,
  shadow cache, direct/indirect light, ambient occlusion and other debug views.
- For a reproducible cluster view run `cargo run --release --example garden -- --headless --frozen --show-clusters --output /tmp/clusters.ppm`.
  Use `--whole` for the whole-mesh baseline and `--no-occlusion` to disable Hi-Z.


Use `--scale 0 --shadow-size 1024` for lighter ground cover and smaller shadows.
Earlier sanctuary benchmark results use different geometry and camera settings.

```sh
cargo run --release --example garden                                             # ~95k meshes + DevTools/MCP (no fireflies)
cargo run --release --example garden -- --headless --altitude 26 --frozen --no-hud --output /tmp/canopy.ppm
cargo run --release --example garden -- --headless --benchmark --frames 90       # Stage sweep + A/B feature matrix + CPU/SIMD micro-benchmarks
cargo run --release --example garden -- --benchmark --save                       # Save benchmarks/<date>_<commit>_<hardware>.{json,md}
cargo run --release --example garden -- --benchmark --compare benchmarks         # Print before/after delta table vs latest saved baseline
cargo run --release --example garden -- --scale 2 --lights 4096                  # Dense ground cover, 4,096 opt-in Forward+ fireflies
```

## Shader Lab · GLSL `#version 450` ↔ TSL `NodeMaterial`

Interactive visual parity showcase and compiler/GPU benchmark comparing a custom animated PBR material authored in **GLSL `#version 450`** against the mathematically equivalent Three.js-style **TSL `NodeMaterial`** compiled through `vela::shader`'s common `scene_contract()` → WGSL → `wgpu` (`Renderer::with_glsl`, `Renderer::with_node_material`, and `Renderer::with_compiled_shader`), sharing one `SharedGpuScene`.

- Press `1` for zero-copy split-screen (`GLSL` left | `TSL` right), `2` for full-screen GLSL, `3` for full-screen TSL, and `D` to inspect the 16× amplified `|GLSL - TSL|` diff view with live PSNR parity readout.
- Press `P` / `Space` to pause animation, `H` to toggle HUD telemetry, `V` to toggle VSync, arrow keys to orbit/zoom, and `Esc` to quit.

```sh
cargo run --release --example shaders                                            # Aurelia: click a palette or shader mode, drag to orbit, scroll to zoom, R to reset
cargo run --release --example shaders -- --benchmark                             # Compile-time (µs), GPU pass (ms), and PSNR parity report
cargo run --release --example shaders -- --headless --mode split --output /tmp/shaders.ppm
cargo run --release --example shaders -- --headless --mode diff --output /tmp/shaders_diff.ppm
```
