# Vela

## Architecture & Invariants

- **Coordinates & depth:** right-handed, `+Y` up, `-Z` camera forward, radians, linear RGB, Reverse-Z `[1..0]`.
- **API & safety:** all engine modules, types, fields, and functions are `pub`; workspace denies `unwrap_used`, `expect_used`, `allow_attributes`, and `too_many_arguments` (`clippy.toml`).
- **Shaders:** WESL only (`src/shaders/*.wesl`), compiled at build time in `build.rs` into `OUT_DIR` WGSL.

## Modules

| Module | Implementation |
| --- | --- |
| `scene`, `store` | Generational `Object` handles, sparse-set `TypeIdHasher` columns with a per-row change log, iterative dirty-subtree `Affine3A` sync. |
| `runtime` | Deterministic integer-ns `Schedule` (`Startup` → `PreUpdate` → bounded `FixedUpdate` → `Update` → `PostUpdate` → sync → `Extract`), `Plugin`, borrowed native `Hook`. |
| `view` | Reverse-Z `Camera`, count/prefix/scatter `RenderList` batching (`80 B` `Instance`), retained `InstanceTable` (structure-of-arrays world boxes + packed instances per mesh row, refreshed from `Graph::last_synced` and the `Column` change log), Jacobian singular-value `lod_pixels` bound, Möller–Trumbore + analytical sphere `pick`. |
| `clusters` | `Geometry::clustered` / `Mesh::with_clusters`: triangles reordered by median splits into compact runs with their own boxes. A clustered instance that crosses the frustum is culled cluster by cluster with the `simd` kernel and drawn as merged index ranges of the geometry pool, in one indirect multi-draw when the device allows it. Same shaders and depth as whole meshes. |
| `simd` | Box-vs-frustum and box-vs-cascade culling kernels, 8 boxes per step with AVX2 (detected at run time), 4 with SSE2 or NEON, scalar elsewhere. All paths return identical bits. |
| `cloud`, `gpu::cloud` | `32 B` `Sphere`, `Arc<CloudData>` instanced `SphereCloud` (`32 B` `CloudInstance`), stochastic prefix LOD, `aarch64` NEON 4-sphere culling, **QAVR v3** GPU pipeline (`dispatch_workgroups_indirect` `256`-particle `WorkTile`s, Mara–McGuire bounds, RGB565 + 16-bit IEEE Reverse-Z compute micro-splats `≤ 7 px`, exact ray-sphere macro quads with analytical `frag_depth`). |
| `gpu`, `hud`, `diagnostics` | `gpu::request_device` (adapter-sized buffer limits, optional features), shared `GeometryPool` (one vertex and one index buffer for all geometry, also bindable as `STORAGE`), persistent `InstanceBuffer` (one record per mesh row, only changed rows uploaded; draws carry `u32` rows), `wgpu 30` forward + comparison shadow `Renderer`, TBDR `StoreOp::Discard` passes (`begin_pass_fast`), single-draw bit-packed `Hud`, async `PassTimer`, ring-buffered `FrameTimes<N>`. |
| `lighting` (`vela-lighting`) | `LightingPipeline::render(&queue, &mut scene, camera, &target)`; `forward_lit.wesl` shades through one `shade(Surface)`; optional `gpu::Occlusion` (`renderer.occlusion = Some(Occlusion::new(&device))`): two-phase GPU occlusion culling of cluster ranges against a `gpu::DepthPyramid` (`R32Float` farthest-depth mip chain of the reverse-Z depth). A compute pass writes the indirect draws: first what the previous frame's depth does not hide, then, after a pyramid of that depth, whatever else is in sight, so no visible range is ever skipped. Additive multi-stage UE-class lighting pipeline: Stage 1 closed-form CSM + dyadic circumsphere + texel snapping + NEON 4-wide light-box culling + tangential normal offset + 4-tap bilinear tent PCF (`csm`); Stage 2 dual-state static/movable shadow caching (`shadow-cache`); Stage 3 `Rgba16Float` HDR target + zero-overdraw prepass + orthogonal direct/indirect split (`hdr`); Stage 4 cosine-domain GTAO + analytical world Bent Normals + cross-bilateral filter (`gtao`); Stage 5 early-out Reverse-Z screen-space contact shadows (`contact-shadows`); Stage 6 64-lane zero-contention Forward+ froxel light grid (`clustered-lights`). |
| `software` | Reverse-Z triangle + analytical sphere and orbital rasterizer. Scoped standard-library threads project cloud spans in parallel, then shade disjoint `16×16` tile rows. |
| `devtools` | Optional `vela-devtools` loopback inspector (`127.0.0.1:53353`) + stateless JSON-RPC 2.0 MCP (`/mcp`). |

## three.js Names

| three.js | Vela |
| --- | --- |
| `new PerspectiveCamera(fov, aspect, near, far)` | `Camera::perspective(fov_degrees, near, far)`; the aspect comes from the viewport |
| `new BoxGeometry(w, h, d)`, `SphereGeometry(r, ws, hs)`, `PlaneGeometry(w, h)`, `CylinderGeometry(rt, rb, h, n)` | `Geometry::box_geometry`, `sphere_geometry`, `plane_geometry`, `cylinder_geometry` |
| `new MeshStandardMaterial({ color, roughness, metalness, emissive })` | `Material { color, roughness, metalness, emissive }`; `Mesh::new(geometry, 0x00ff00)` takes an sRGB hex color |
| `new Color(0xff8800)` | `Color::hex(0xff8800)` (linear `Vec3`) |
| `scene.getObjectByName(name)`, `object.traverse(f)` | `scene.get_object_by_name(name)`, `scene.traverse(object, f)` |
| `scene.background = new Color(0x204060)` | `scene.background = Color::hex(0x204060)` |
| `new DirectionalLight(color, intensity)` at a position, `new HemisphereLight(sky, ground, intensity)` | `DirectionalLight::new(color, intensity)`, `HemisphereLight::new(sky, ground, intensity)` as components of scene objects |
| `renderer.render(scene, camera)` | `canvas.render(&mut scene, camera)` (software), `renderer.render(&queue, &mut scene, camera, &target)` (`gpu::Renderer`, `lighting::LightingPipeline`) |

## Cargo Features

- `--no-default-features`: core only (`glam`, `scene`, `store`, `geometry`, `view`, `cloud`, `runtime`).
- `default`: `software`, `desktop`, `hud`, `diagnostics`, `obj`, `devtools`, `lighting`.
- Additive: `gpu` (`wgpu`, `bytemuck`, `wesl`), `desktop` (`gpu`, `winit`), `hud` (`gpu`, `font8x8`), `obj` (`tobj`), `atom`, `devtools`, `csm`, `shadow-cache`, `hdr`, `gtao`, `contact-shadows`, `clustered-lights`, `lighting`.

## Garden Lighting Benchmark

```sh
cargo run --release --example garden                                             # 55k+ meshes, 1,024 local lights + DevTools/MCP
cargo run --release --example garden -- --headless --benchmark --frames 90       # Stage sweep + A/B feature matrix + CPU/SIMD micro-benchmarks
cargo run --release --example garden -- --benchmark --save                       # Save benchmarks/<date>_<commit>_<hardware>.{json,md}
cargo run --release --example garden -- --benchmark --compare benchmarks         # Print before/after delta table vs latest saved baseline
cargo run --release --example garden -- --scale 2 --lights 4096                  # 110k+ meshes, 4,096 Forward+ lights
```

Benchmark runs are stored under `benchmarks/` (`benchmarks/<date>_<commit>_<hardware>.{json,md}`). Commit code changes before running `--benchmark --save` so the tested commit hash is recorded in the filename. Per-feature toggles: `--clusters`, `--clustered-shadows`, `--occlusion`, `--retained-table`, `--shadows`, `--warmup`, `--single`, `--micro`.

**Controls:** `1`–`6` toggle Stages 1–6 live (CSM, Shadow Cache, HDR Split, GTAO+Bent Normals, Contact Shadows, Forward+ Local Lights), `M`/`Tab` cycles diagnostic visualizers, `WASD`/Arrows fly and look, `Q`/`E` rotates the sun (triggering Stage 2 cache rebuild/hit), `[`/`]` scales local lights (`64`–`4,096`), `-`/`=` switches mesh density (`15k`/`55k`/`110k`), `V` toggles VSync, `H` toggles the HUD, `Space` pauses.

## Terrain Clusters

```sh
cargo run --release --example terrain                                            # 4.5M-triangle mountain range in one mesh + DevTools/MCP
cargo run --release --example terrain -- --benchmark --save                      # whole vs clusters vs clusters + occlusion (+ GPU pass timers & skipped readback)
cargo run --release --example terrain -- --benchmark --no-shadows --save         # main view only, saved into benchmarks/<date>_<commit>_<hardware>.{json,md}
cargo run --release --example terrain -- --benchmark --compare benchmarks        # compare against latest saved baseline in benchmarks/
cargo run --release --example terrain -- --size 3000 --cluster 256               # 18M triangles, clusters of 256
```

**Controls:** `C` switches between drawing the mesh whole and cluster by cluster, `O` toggles GPU occlusion culling of the cluster ranges, `WASD` walks, arrows look, `Space` pauses, `V` toggles VSync, `H` toggles the HUD. The HUD shows triangles in the frustum, clusters in view and the index ranges they form. Shadow cascades still draw the mesh whole.

## Atom

```sh
cargo run --release --example atom                                  # 1,024 Kr-84 atoms + DevTools/MCP
cargo run --release --example atom -- --atoms 1                     # full electron density
cargo run --release --example atom -- --element Ar --temperature 25 --atoms 256
cargo check --no-default-features
cargo test
```

**Controls:** arrows orbit and zoom, `1`–`4` select 1/64/1,024/4,096 atoms, `[` and `]` halve/double the count (1–16,384). `C` switches between crystal surfaces and full density clouds, `Space` pauses, `H` toggles the HUD and `V` toggles VSync. Changing the count starts a new crystal.

**Physics:** `--element Ne|Ar|Kr|Xe` selects a pure Ne-20, Ar-40, Kr-84 or Xe-132 crystallite. Centers start on a face-centered cubic (FCC) lattice with free surfaces, not springs or fixed sites. A 12–6 Lennard-Jones pair potential, shifted to zero energy and force at 2.5σ, drives velocity Verlet integration at 10 fs/step. `--temperature` sets the **initial** kinetic temperature (0–300 K, default 0.2 ε/kB). The simulation removes initial rigid motion and then conserves energy without a thermostat. Temperature changes as energy moves between vibrations and potential energy. A lone atom has no internal lattice motion.

**Visualization:** every atom renders the full valence electron density cloud and enlarged nucleus by default (14,336 dots per atom sampling a shared, normalized s + p valence density, not 14,336 electrons). Press `C` when viewing multiple atoms to toggle solid interaction-diameter (σ) surface spheres. The enlarged nuclei and four-orbital field are illustrative and run independently of the classical crystal. This is not an all-electron quantum calculation or a model for chemically bonded solids.

## Choosing a sphere-cloud rasterizer

```sh
cargo build --release --example atom
# Pause physics and motion for repeatable GPU captures. Omit --frozen for live simulation.
target/release/examples/atom --atoms 1000 --cloud --headless --frozen --no-hud --frames 800 --output gpu.ppm
# Both offline modes advance one lattice step per frame unless frozen.
# Software reuses one density snapshot. Compare images within each backend.
target/release/examples/atom --atoms 1000 --cloud --frozen --software --threads 8 --frames 80 --output cpu.ppm
```
