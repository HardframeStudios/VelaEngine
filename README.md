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
| `cloud`, `gpu::cloud` | `32 B` `Sphere`, `Arc<CloudData>` instanced `SphereCloud` (`32 B` `CloudInstance`), stochastic prefix LOD, `aarch64` NEON 4-sphere culling, **QAVR v3** GPU pipeline (`dispatch_workgroups_indirect` `256`-particle `WorkTile`s, Mara–McGuire bounds, unlimited-particle RGB565 + 16-bit IEEE Reverse-Z compute micro-splats `≤ 7 px`, exact ray-sphere macro quads with analytical `frag_depth`). |
| `gpu`, `hud`, `diagnostics` | `wgpu 30` forward + comparison shadow `Renderer`, TBDR `StoreOp::Discard` passes (`begin_pass_fast`), single-draw bit-packed `Hud`, async `PassTimer`, ring-buffered `FrameTimes<N>`. |
| `software` | Reference Reverse-Z triangle + `16×16` multi-threaded tile-binned analytical sphere & orbital rasterizer. |
| `devtools` | Optional `vela-devtools` loopback inspector (`127.0.0.1:53353`) + stateless JSON-RPC 2.0 MCP (`/mcp`). |

## Cargo Features

- `--no-default-features`: core only (`glam`, `scene`, `store`, `geometry`, `view`, `cloud`, `runtime`).
- `default`: `software`, `desktop`, `hud`, `diagnostics`, `obj`.
- Additive: `gpu` (`wgpu`, `bytemuck`, `wesl`), `desktop` (`gpu`, `winit`), `hud` (`gpu`, `font8x8`), `obj` (`tobj`), `atom`, `reef`, `showcase`, `devtools`.

## Commands

All examples open a live visual GUI window by default (pass `--headless` for CLI benchmarks):

```sh
cargo run --release --features="devtools" --example atom  # Kr-84 TDDFT + Yukawa physical atoms (QAVR v3) + HUD + DevTools/MCP
cargo run --release --example atom -- --atoms 1           # single full-fidelity Kr-84 atom (up to --atoms 16384)
cargo run --release --example reef                        # 24k instanced swimmers + caustics + HUD
cargo run --release --example studio                      # Sun Garden GPU scene + click picking
cargo run --release --example garden                      # Sun Garden + shadows + HUD
cargo run --release --example capture                     # GPU scene + press C for capture.ppm
cargo run --release --example flock                       # 16,384 animated wave LOD spheres + HUD
cargo run --release --example phases                      # live ns/object hot-path profiler + HUD
cargo run --release --features="devtools" --example devtools
cargo check --no-default-features
cargo test --features="devtools"
```
