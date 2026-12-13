# Vela

Single-crate Rust `f32` scene graph, fixed-step runtime, frustum/LOD extractor, and rendering engine (`use vela::prelude::*`).

## Architecture & Invariants

- **Coordinates & depth:** right-handed, `+Y` up, `-Z` camera forward, radians, linear RGB, Reverse-Z `[1..0]`.
- **API & safety:** all engine modules, types, fields, and functions are `pub`; workspace denies `unwrap_used`, `expect_used`, `allow_attributes`, and `too_many_arguments` (`clippy.toml`).
- **Shaders:** WESL only (`src/shaders/*.wesl`), compiled at build time in `build.rs` into `OUT_DIR` WGSL.

## Modules

| Module | Implementation |
| --- | --- |
| `scene`, `store` | Generational `Object` handles, sparse-set `TypeIdHasher` columns, iterative dirty-subtree `Affine3A` sync. |
| `runtime` | Deterministic integer-ns `Schedule` (`Startup` → `PreUpdate` → bounded `FixedUpdate` → `Update` → `PostUpdate` → sync → `Extract`), `Plugin`, borrowed native `Hook`. |
| `view` | Reverse-Z `Camera`, count/prefix/scatter `RenderList` batching (`80 B` `Instance`), Jacobian singular-value `lod_pixels` bound, Möller–Trumbore + analytical sphere `pick`. |
| `cloud`, `gpu::cloud` | `32 B` `Sphere`, `Arc<CloudData>` instanced `SphereCloud` (`32 B` `CloudInstance`), stochastic prefix LOD, `aarch64` NEON 4-sphere culling, **QAVR v3** GPU pipeline (`dispatch_workgroups_indirect` `256`-particle `WorkTile`s, Mara–McGuire bounds, RGB565 + 16-bit IEEE Reverse-Z compute micro-splats `≤ 7 px`, exact ray-sphere macro quads with analytical `frag_depth`). |
| `gpu`, `hud`, `diagnostics` | `wgpu 30` forward + comparison shadow `Renderer`, TBDR `StoreOp::Discard` passes (`begin_pass_fast`), single-draw bit-packed `Hud`, async `PassTimer`, ring-buffered `FrameTimes<N>`. |
| `software` | Reverse-Z triangle + analytical sphere and orbital rasterizer. Scoped standard-library threads project cloud spans in parallel, then shade disjoint `16×16` tile rows. |
| `devtools` | Optional `vela-devtools` loopback inspector (`127.0.0.1:53353`) + stateless JSON-RPC 2.0 MCP (`/mcp`). |

## Cargo Features

- `--no-default-features`: core only (`glam`, `scene`, `store`, `geometry`, `view`, `cloud`, `runtime`).
- `default`: `software`, `desktop`, `hud`, `diagnostics`, `obj`, `devtools`.
- Additive: `gpu` (`wgpu`, `bytemuck`, `wesl`), `desktop` (`gpu`, `winit`), `hud` (`gpu`, `font8x8`), `obj` (`tobj`), `atom`, `devtools`.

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

Use the GPU path for interactive clouds. It packs pinned and LOD-selected particles into the same 256-lane workgroups, splits large batches to fit the adapter, and keeps one visibility buffer across launches. Small particles use compute; larger ones use exact hardware quads. `--split-px` adjusts the crossover (default 7). Watch `overflow`: the macro buffer holds 262,144 spheres by default. `--lod 0` disables particle decimation, not frustum culling.

Use `software` for a CPU-only canvas. Projection jobs write independent bins; row jobs read them in submission order so equal depths and orbital accumulation stay deterministic. Each bin retains capacity on the canvas. Inspect `canvas.cloud_scratch.retained_bytes()` or assign `Default::default()` to `canvas.cloud_scratch` to release it. Only occupied bins allocate particle storage. Set `canvas.cloud_scratch.threads` to limit workers (0 = automatic, 1 = serial). No additional dependencies.

```sh
cargo build --release --example atom
# Pause physics and motion for repeatable GPU captures. Omit --frozen for live simulation.
target/release/examples/atom --atoms 1000 --cloud --headless --frozen --no-hud --frames 800 --output gpu.ppm
# Both offline modes advance one lattice step per frame unless frozen.
# Software reuses one density snapshot. Compare images within each backend.
target/release/examples/atom --atoms 1000 --cloud --frozen --software --threads 8 --frames 80 --output cpu.ppm
```

### Historical rasterizer benchmarks (pre-crystal scene, 1,000 atoms)

- **GPU:** `vk_lod_clusters` routes work by projected size. Nanite uses tight pixel bounds and packs partial batches. Keeping Vela's existing 7 px split, clipping multi-pixel tests to sample centers and packing both spans reduced 4,471 workgroups to 4,329. A fixed 1280×720 Metal view on an Apple M3 scheduled 1,082,227 of 14,421,000 logical particles. The frame took 0.94 ms instead of 1.31 ms (median of three 900-frame runs).
- **CPU:** Filament's independent bins and Mitsuba's local work blocks and deferred shading fit this scene. Pixel bounds alone brought software rendering to 66 ms/frame; parallel projection, cached rays and 32-byte bin records brought it to about 16 ms. Three projection jobs per worker balanced the M3's unequal cores better than one, without the extra storage of six.
- **Storage:** As in VibeEngine, retain instance data and compare captures. A custom 32-entry block arena reduced peak memory but was slower than reused vectors (54.5 vs 56.7 FPS in the allocator prototype). Standard-library scoped workers matched a work-stealing pool within run-to-run variation. Neither a custom global allocator nor a job-system dependency was needed.
