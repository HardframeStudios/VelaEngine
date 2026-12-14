# Debt

Resolved engineering debt log for Vela's virtual geometry, SIMD, GPU rendering, streaming, three.js parity, and hygiene roadmap.
Original numbers were from an i9-14900K + RTX 4060 Ti (Vulkan) at 1280×720; verified post-fix baselines and deltas are measured on Apple M3 (`aarch64-apple-darwin`, Metal, 1280×720) and saved under `benchmarks/`.

## 1. Never run or never checked — Resolved (Stage 0 + Wave 2)

All verification runs completed on Apple M3 (`aarch64-apple-darwin`, Metal) and saved under `benchmarks/`:

- **[Fixed / Verified] NEON kernels.** Executed `tests/contracts.rs` (`simd_box_culling_matches_scalar_reference_bit_for_bit`, `simd_box_transform_matches_scalar_reference_bit_for_bit`) and `tests/lighting.rs` (`batched_cascade_culling_matches_scalar_reference_bit_for_bit`, `simd_cascade_culler_matches_scalar_reference`) on Apple M3 ARM64: all pass bit-for-bit against scalar (`1.68×–1.80×` on `cull_boxes`, `3.35×–3.37×` on `cull_boxes_slabs` after vector mask accumulation + hoisted slab splats).
- **[Fixed / Verified] Windowed examples.** Exercised `atom`, `garden`, and `terrain` on macOS Metal with DevTools UI/MCP listeners live (`tests/devtools.rs` 4/4 pass). Fixed HUD box overflow in `garden` and `terrain`.
- **[Fixed / Verified] wasm32 & `simd128`.** Both scalar `wasm32-unknown-unknown` and `RUSTFLAGS="-C target-feature=+simd128"` (`Level::Wasm128` across `cull_boxes`, `cull_boxes_slabs`, `transform_boxes`, `CascadeBoundsSimd::cull_aabb_mask`, `f32_to_f16_ceil_x4`, `ray_boxes_x4`, `filter_triangles_x4`, software triangle & cloud SIMD kernels) compile cleanly across all non-desktop features (`gpu,software,obj,lighting`).
- **[Fixed / Verified] Occlusion edge paths.** Covered by `occlusion_edge_paths_and_skipped_range_readback` in `tests/gpu.rs` (odd resize `193×97`, no `INDIRECT_FIRST_INSTANCE` fallback, LDR path without `STAGE_HDR`).
- **[Fixed / Verified] `ClusterCull::run` vectorization & parallelism.** Zero-inverse local planes (`simd::transform_planes_to_local`) + `std::thread::scope` parallel `simd::cull_boxes` above `PARALLEL_CULL_BOXES = 65_536` cut `ClusterCull` on `140,625` clusters from `0.381 ms -> 0.219 ms -> 0.119 ms` (`3.20×` vs baseline).
- **[Fixed / Verified] Benchmark noise.** Quiet-machine baselines (`garden` + `terrain` with/without shadows + CPU/SIMD micro-benchmarks) with warmup, `p50`/`p95`, deterministic stepping, and `--save` / `--compare benchmarks` persisted under `benchmarks/`.

## 2. Known costs and regressions — Resolved

- **[Fixed (Wave 2 + 2.1)] Mesh edited every frame.** Replaced `Vec` change log + 513-call `queue.write_buffer` with a power-of-two ring change log (`RING_CAP = 8192`), O(1) `last_all_epoch`, bitset-deduplicated `InstanceTable::refresh_incremental`, and hybrid contiguous-run direct blit + single-pass GPU compute scatter (`src/gpu_instances.rs`, `src/shaders/instance_scatter.wesl`). On `garden` `ab: 512 mesh edits/frame`: upload dropped `4.52 MB -> ~335 KB` (`13.5×` less), `CPU p50` dropped `2.688 ms -> 0.510 ms` (`5.27×`), `Shd` dropped `0.78 -> 0.23 ms` (`3.39×`), and `Frm p50` dropped `8.189 -> 3.942 ms` (`247.0 FPS`).
- **[Fixed (Wave 2)] `Scene::get_mut` overhead.** Branchless power-of-two ring indexing (`RING_CAP = 8192`, `RING_MASK = 8191`) in `Column::touch_row` cut `Scene::get_mut::<Mesh>` to `4.26–4.30 ns/op` (`-15%` vs Stage 3/Wave 1).
- **[Fixed (Wave 2)] Change log capacity.** Doubled `RING_CAP` to `8192` in a zero-allocation ring buffer with exact `log_start` eviction tracking; structural mutations still rebuild in `0.167 ms` across 56.5k rows via scoped threads.
- **[Fixed (Stage 1/2)] Flat cluster culling on the CPU.** Zero-inverse `simd::transform_planes_to_local` + GPU compute culling & compaction (`cluster_cull.wesl` + `cluster_compact.wesl`).
- **[Fixed (Stage 2 + Wave 1)] Occlusion fixed cost.** Compact Pass-1 reject queues, cached `DepthPyramid` mip-0 bind groups, 1-RCP Mara-McGuire sphere Hi-Z, O(1) `firstLeadingBit` mip selection, 32-group Morton macro-BVH subtree Hi-Z with Pass-1 revival, and 1-draw virtual-cluster compaction (`draw_indexed_indirect`).
- **[Fixed (Wave 2)] Scenes without clusters.** Added `InstanceTable::any_clustered` and `any_lod` flags so non-clustered / non-LOD scenes enter a streamlined branch-free fast path in `RenderList::classify` (`0.295 ms` kinetic extract on 56.5k meshes).
- **[Fixed (Stage 2)] Terrain shadows.** Clustered CSM shadows run on GPU per cascade (`Shd 2.12 -> 0.06 ms`, `35.3×`).
- **[Fixed (Stage 1)] Terrain example memory.** Single `Arc`-shared geometry toggled via `Mesh::use_clusters` (~216 MB saved).

## 3. Virtual geometry — Complete (Stages 1–4 + Wave 1)

- **[Fixed (Stage 3 + Wave 1)] Level of detail in clusters.** Watertight `G = 8` cluster DAG (`src/dag.rs`, `src/dag_simplify.rs`, `src/dag_hierarchy.rs`, `src/dag_weld.rs`), Morton-sorted 32-group macro-BVH tiles (`src/dag_tiles.rs`) with subtree Hi-Z occlusion + Pass-1 revival (`dag_cull.wesl`), guaranteed 1-cluster root shortcut, `Level::sphere` / `Mesh::sphere` / `Geometry::bounding_sphere`.
- **[Fixed (Stage 3)] Meshlet builder.** Parallel 30-bit Morton radix sort + L2-windowed CSR adjacency growth (`<= 128` tris, `<= 256` verts) + small-fragment merge + 64-shard dyadic welding + 21-bit quantized vertex encoding (`12 B/vert`).
- **[Fixed (Stage 2 + Wave 1)] GPU-driven triangle generation & culling.** `cluster_compact.wesl` transforms up to 384 vertices cooperatively in `var<workgroup>` LDS, applies Olano–Greer 0-division homogeneous backface/zero-area culling + subpixel/small-triangle culling + 6-plane frustum culling, and emits `(vis_slot << 9) | local_v` indices for a single `draw_indexed_indirect` per pass.
- **[Fixed (Stage 2)] Wholly-inside clustered instances.** Skips early-return when `cluster_group > 0` or `gpu_clusters` is enabled.
- **[Fixed (Stage 2)] Per-cluster & whole-instance Hi-Z occlusion.** Covers both individual virtual/flat clusters (`cluster_cull.wesl`, `dag_cull.wesl`) and non-clustered batches (`instance_cull.wesl`).
- **[Fixed (Stage 2 + Wave 4)] Clusters across main view, shadows, picking, and software.** GPU clustered CSM shadows, SIMD cluster-box `RenderList::pick` (`src/view_pick.rs`), and CPU cluster-run rasterization in `software::Depth::draw_with_geo` (`src/software.rs`).
- **[Fixed (Wave 1)] Visibility buffer.** Unified `Rg32Uint` visibility buffer (`prepass.wesl` writes `(instance_row, packed_tri_id)` in the existing depth+normal prepass, consumed by `gtao.wesl`, `contact_shadows.wesl`, and `forward_lit.wesl` fused ACES resolve via `gpu_vis.rs`), cutting terrain 4.5M-tri shadows-ON GPU time from `2.17 -> 1.74 ms` (`2.55–2.68 ms` Frm p50).
- **[Fixed (Stage 1/4 + Wave 4)] Streaming and paging.** 7-stream `RangeFreeList` pool, `VirtualSlab` overflow, `StreamingPolicy::Budgeted` with 32-bit atomic `group_residency`, coalesced contiguous resident ref-bit clears (`src/gpu_pool_dag.rs`), cold-leaf age preference, top-down parent-first admission, and leaf-first LRU eviction without repacking.
- **[Fixed (Stage 3 + Wave 3)] Vertex format.** 12-byte quantized vertices in virtualized DAG clusters, plus optional `VertexAttributes` (`uvs`, `colors`, `tangents`) on `Geometry` preserved zero-copy across clustering and virtualization.
- **[Fixed (Stage 0)] Timers.** Full `PassTimings` occlusion/pyramid/prepass breakdown + non-blocking `OcclusionStats` readback.
- **[Fixed (Stage 1)] Shared GPU buffers.** `SharedGpuScene` (`GeometryPool` + `InstanceBuffer`) shared across `gpu::Renderer` and `LightingPipeline`.
- **[Fixed (Stage 1 + Wave 2.1)] `InstanceBuffer` upload heuristics.** Hybrid contiguous-run direct blits (`>= 64` rows) + single-pass GPU compute scatter (`instance_scatter.wesl`) for sparse edits.

## 4. three.js parity — Complete (Stage 5 / Wave 3 + Wave 4)

- **[Fixed (Wave 3)] Vertex attributes.** `VertexAttributes` (`uvs`, `colors`, `tangents`), analytical UVs on all primitives (`box`, `plane`, `cylinder`, `sphere`, `surface`), `Geometry::with_uvs`/`with_colors`/`with_tangents`, preserved across `clustered` and `virtualized`.
- **[Fixed (Wave 3)] Unified `render(scene, camera)`.** `gpu::Renderer::render` (`src/gpu_renderer.rs`) automatically extracts texel-snapped directional shadows when `DirectionalLight.cast_shadow && shadow_size > 1`, flushes GPU scatter writes, and lazily encodes/draws `SphereCloud`s in the same pass; `LightingPipeline::render` (`src/lighting.rs`) also renders `SphereCloud`s lazily with zero cost when absent.
- **[Fixed (Wave 3)] Lights.** `DirectionalLight` (`target`, `cast_shadow`, `shadow_extent`, `source_radius`), multi-`HemisphereLight` summation in `Light::from_scene`, and prelude `PointLight` & `SpotLight` extracted alongside `LocalLight` through SIMD sphere culling.
- **[Fixed (Wave 3)] Examples.** `atom`, `garden`, and `terrain` all author `DirectionalLight`, `HemisphereLight`, and `scene.background` in the scene graph and read them via `Light::from_scene` across both GPU and `--software` paths.
- **[Fixed (Wave 3)] Missing three.js types & methods.** Added `Camera::orthographic_off_center`, `Group` (`scene.group`), `Lod` + `Mesh::add_level`, `InstancedMesh` (unified extraction, rendering, shadows, picking), `Raycaster`, and `Clock` (`src/three.rs`, exported in `prelude`).
- **[Fixed (Wave 4)] DevTools JSON keys.** Renamed `Surface` and `Edit` fields & Web/MCP schemas to canonical `metalness` and `emissive` (with `#[serde(alias)]` backward compatibility for legacy `"metallic"` / `"emission"` payloads).
- **[Fixed (Wave 3)] `CloudSphere` & `BoundingSphere`.** Renamed cloud particle struct to `CloudSphere` (with `pub type Sphere = CloudSphere` alias) and exported both `CloudSphere` and `BoundingSphere` in `prelude`.

## 5. Audit findings — All Fixed

Lighting (`crates/vela-lighting`, `src/lighting.rs`):

- **[Fixed (Stage 2)]** All four `ShadowCache` bugs (`confirm_rendered`, `ShadowTargets::generation` sync, consistent cached basis, O(|moved|+|edited|) `RowCasterMeta` + `Column::changed_since`).
- **[Fixed (Stage 1)]** `checked_next_power_of_two` & storage-buffer limit clamping + compile-time stride assertions.
- **[Fixed (Stage 1/3)]** Single-sided `NormalCone` backface culling (`Mesh::double_sided`).
- **[Fixed (Wave 2)]** `CascadeBoundsSimd::cull_aabb_mask` implemented for NEON, SSE2, and WASM128 (`simd128`), plus batched SoA movable-caster fast path (`movable_rows >= 16`).
- **[Fixed (Wave 2)]** Local-light extraction uses `simd::cull_spheres` (NEON/SSE2/AVX2/WASM128) + `last_lights_digest` upload skip when unchanged.

Software and cloud paths:

- **[Fixed (Wave 4)]** `software_cloud.rs`: panic-safe `PhaseGate::abort()` + RAII `Phase1Guard` prevent peer worker deadlock if Phase-1 projection unwinds (`phase_gate_aborts_cleanly_on_worker_panic`).
- **[Fixed (Stage 1)]** `SphereCloud::push` updates `bounds` and `radius` incrementally.
- **[Fixed (Wave 4)]** CPU `shade_cloud` (`src/software_cloud_simd.rs`) matches WGSL `cloud_common.wesl::shade_pbr` (GGX + Hammon Smith + Karis env BRDF + AO + rim + subpixel normal + ACES), verified against GPU `CloudRenderer` in `tests/gpu.rs`.
- **[Fixed (Wave 4)]** Deduplicated `encode_timed` and `encode_inner` in `src/gpu_cloud.rs` into shared `encode_passes` (-100 lines).
- **[Fixed (Wave 4)]** `ProjectedSphere` bounds widened from `u16` to `u32`, matching `u32` tile binning without truncation past 65,535 px.
- **[Fixed (Wave 4)]** `cloud_render.wesl::micro_fs` bounds-checks `px >= frame.config.x || py >= frame.config.y`, and `cloud_compute.wesl` / `CloudStats::tile_overflow` explicitly reports work-tile overflows (never silent).
- **[Fixed (Wave 4)]** `Hud` (`src/hud.rs`) supports `with_depth_format(..., None)` and `draw_without_depth` for color-only passes without `Depth32Float`.

Assets and API:

- **[Fixed (Wave 4)]** OBJ import (`src/obj.rs` + `Cargo.toml`): preserves `vt` UVs, adds `decode_groups` preserving `name` and `material_id`, repairs zero explicit `vn 0 0 0` normals via adjacent face normals without rejecting the file, and enables `tobj/ahash` on native targets while keeping `wasm32` builds clean.
- **[Fixed (Stage 1)]** `Mesh::set_geometry` recomputes `bounds` and `radius`.
- **[Fixed (Wave 2)]** `Hit.triangle` maps back to original source triangle index via `Clusters::source_triangles`, alongside `Hit.raw_triangle` and `Hit.instance`.
- **[Fixed (Wave 3)]** `Scene`, `World`, `Resources`, and `App` are `Send` (`Scene: Sync`), compile-time asserted in `src/runtime.rs`, with `RenderList::extract_many` scoped parallel extraction.
- **[Fixed (Wave 2 + Stage 4)]** `Node` shrunk to `<= 80 B` (compile-time asserted) with cold `NodeMeta` and flat-root fast path; `f64` `WorldPos` + floating-origin rebasing in `src/large_world.rs`.
- **[Fixed (Wave 2 + Wave 3)]** Zero-clone pooled DevTools capture (`PickPool` / `PooledPick` + `copy_pick_from` + O(1) `hit.instance` lookup) and 4-wide SIMD cluster-box + division-free Möller–Trumbore `RenderList::pick` (`src/view_pick.rs`).

## 6. SIMD and `unsafe` — Complete

- **Implemented across NEON, SSE2/AVX2, WASM128 (`simd128`), and scalar fallback:**
  - `simd::cull_boxes`, `simd::cull_boxes_slabs` (vector mask accumulation + hoisted splats + `PARALLEL_CULL_BOXES = 65_536` scoped threading), `simd::cull_spheres`, `simd::transform_boxes`, `simd::f32_to_f16_ceil_x4`.
  - `src/simd_math.rs`: Newton-Raphson reciprocals (`rcp_nr_f32`, `rcp_nr_x4`), zero-inverse local planes/slabs, SIMD EPOS-14 spheres, division-free `NormalCone` & `lod_splits_perspective`, branchless octahedral normals.
  - `src/view_pick.rs`: hoisted `rcp_nr_x4`, 4-wide `ray_boxes_x4`, division-free 4-wide `filter_triangles_x4`.
  - `src/software.rs`: 4-wide coarse reject + exact `i64` top-left coverage + 4-wide SIMD early-Z depth interpolation (`raster_depth_x4`).
  - `src/software_cloud_simd.rs`: 4-wide SIMD cancellation-free Hearn–Baker perspective & orthographic ray-sphere tile intersections (`ray_sphere_perspective_x4`, `ray_sphere_ortho_x4`).
  - `crates/vela-lighting/src/csm.rs`: NEON/SSE2/WASM128 `CascadeBoundsSimd::cull_aabb_mask`.
- **Measured and intentionally skipped:** `Geometry::new` validation (memory-bound one-time load), AVX-512 (not available on Apple M3 / consumer targets; portable AVX2/NEON/WASM128 cover all deployed ISAs).

## 7. Process — Complete

- **[Fixed (Stage 0)]** In-repo headless A/B & micro-benchmark harnesses with `--save` / `--compare benchmarks` persistence under `benchmarks/`.
- **[Fixed (Stage 1 + Wave 4)]** Architecture design document `docs/virtual_geometry.md` kept in sync through Waves 1–4.
- **[Fixed (Waves 1–4)]** Clean, atomic per-wave code commits followed by `--benchmark --save` benchmark commits.

## 8. Staged roadmap — All Stages Complete

- [x] **Stage 0. Measurement harness** — Complete (`fe17300`)
- [x] **Stage 1. Resource model and design** — Complete
- [x] **Stage 2. GPU-driven visibility and shadows** — Complete (`c8b23b2`)
- [x] **Stage 3. Cluster hierarchy and levels of detail** — Complete (`1ded37c`)
- [x] **Stage 4. Streaming and paging** — Complete + Wave 1 Visibility Buffer & LDS/Olano-Greer (`2158edc`) + Wave 2/2.1 CPU SIMD & Hybrid GPU Scatter (`a849dc3`)
- [x] **Stage 5. API shell and multithreading** — Complete (`e3ae5a2`)
- [x] **Hygiene & Software/Cloud SIMD** — Complete (Wave 4)
