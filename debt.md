# Debt

What the virtual-geometry preparation session left undone, unverified or knowingly imperfect.
Numbers are from an i9-14900K + RTX 4060 Ti (Vulkan) at 1280×720 unless noted.
"Audit" items come from three read-only source audits and were **not reproduced** unless marked.

## 1. Never run or never checked — Resolved (Stage 0)

All Stage 0 verification runs were completed on an Apple M3 (`aarch64-apple-darwin`, Metal, quiet load ~3.7) and saved under `benchmarks/` (`benchmarks/<date>_<commit>_<hardware>.{json,md}`):

- **[Fixed / Verified] NEON kernels.** Executed `tests/contracts.rs` (`simd_box_culling_matches_scalar_reference_bit_for_bit`, `simd_box_transform_matches_scalar_reference_bit_for_bit`) and `tests/lighting.rs` (`batched_cascade_culling_matches_scalar_reference_bit_for_bit`, `simd_cascade_culler_matches_scalar_reference`) on Apple M3 ARM64: all pass bit-for-bit against scalar (`1.68×` on `cull_boxes`, `2.56×` on `cull_boxes_slabs`).
- **[Fixed / Verified] Windowed examples.** Exercised windowed `atom --frames 20`, `garden --frames 20`, and `terrain --frames 20` on macOS Metal with DevTools UI/MCP listeners live (`tests/devtools.rs` 4/4 pass). Fixed HUD box overflow in both `garden` and `terrain` (concise lines + dynamic box width clamped to viewport; `terrain` split into 3 lines with full GPU pass timings and GPU skipped range count).
- **[Verified] wasm32.** `cargo check --target wasm32-unknown-unknown` passes for both `--no-default-features` and `--no-default-features --features software,obj,diagnostics,gpu,hud,lighting` (scalar SIMD fallback; `simd128` remains deferred in Section 6).
- **[Fixed / Verified] Occlusion edge paths.** Added `occlusion_edge_paths_and_skipped_range_readback` in `tests/gpu.rs` covering target resize (including odd `193×97`), devices without `INDIRECT_FIRST_INSTANCE` (`Stream::candidates()` returns `None` and direct fallback draws bit-identically), and the LDR path (`STAGE_HDR` off silently bypasses occlusion with zero validation errors and zero skipped count).
- **[Fixed / Verified] `ClusterCull::run` vectorization.** ARM64 `objdump` showed the original loop was **not** vectorized (1-wide scalar loop with 12 bounds-check branches/cluster). Replaced with `simd::transform_boxes` (`NEON x4` / `SSE2 x4` / `AVX2 x8` + scalar fallback, verified `ldr q`/`fmul.4s`/`fadd.4s`/`str q` codegen); cut terrain `clusters` CPU p50 from `0.274 -> 0.156 ms` (`1.76×`) and `clusters + occlusion` from `0.330 -> 0.200 ms` (`1.65×`).
- **[Fixed / Verified] Benchmark noise.** Re-measured full quiet-machine baselines (`garden` + `terrain` with/without shadows + CPU/SIMD micro-benchmarks) with warmup, `p50`/`p95`, and deterministic stepping; stored under `benchmarks/` (`benchmarks/<date>_<commit>_<hardware>.{json,md}`).

## 2. Known costs and regressions

- **Mesh edited every frame.** `RenderList::extract` alone was 12–17% slower than HEAD in three of four stress configurations (e.g. 1.065 → 1.277 ms at 113k meshes); the whole frame was still faster.
- **`Scene::get_mut`** costs about 0.3–0.5 ns more (2.9–3.1 → 3.2–3.4 ns) for every component type because of the `Column` change log.
- **Change log covers value edits only.** Adding, removing or reordering mesh rows, `iter_mut`, `animate::<Mesh>` and more than `CHANGE_LOG` (4096) edits rebuild the whole `InstanceTable` (0.14 ms at 56k rows on 8 threads, 0.3–0.8 ms at 113k).
- **[Fixed (Stage 1/2)] Flat cluster culling on the CPU.** `ClusterCull::run` now transforms the 6 frustum planes once into local space via zero-inverse `simd::transform_planes_to_local` (eliminating `transform_boxes` scratch writes), and `LightingPipeline` offloads cluster frustum culling and triangle compaction entirely to the GPU compute pipeline (`cluster_cull.wesl` + `cluster_compact.wesl`).
- **[Fixed (Stage 2)] Occlusion has a fixed cost.** Replaced brute-force CPU range grouping and per-slot Metal `multi_draw_indexed_indirect` loops with compact Pass-1 reject queues, cached `DepthPyramid` mip-0 bind groups, 1-RCP algebraic Mara-McGuire sphere Hi-Z, O(1) `firstLeadingBit` mip selection, and 1-draw virtual-cluster triangle compaction (`draw_indexed_indirect`), plus batched whole-instance GPU occlusion for non-clustered meshes.
- **Scenes without clusters** may pay about 0.02 ms in `garden` for the cluster branch in `RenderList::classify`; one series showed parity, another +0.01–0.06 ms under load.
- **[Fixed (Stage 2)] Terrain shadows.** Shadow cascades now cull and compact clustered casters on the GPU per cascade (`clustered_shadows = true` by default) alongside static shadow caching, removing the full-mesh shadow redraw bottleneck.
- **[Fixed (Stage 1)] Terrain example memory.** `examples/terrain.rs` now keeps a single `Arc<[Vertex]>`/`Arc<[u32]>` clustered `Geometry` toggled between whole and clustered draws via `Mesh::use_clusters` (saving ~216 MB RAM + VRAM).

## 3. Virtual geometry: not built

- **[Fixed (Stage 3)] No level of detail in clusters.** Added `Geometry::virtualized` / `virtualized_with` (`src/dag.rs`, `src/dag_simplify.rs`, `src/dag_hierarchy.rs`, `src/dag_weld.rs`) with a watertight `G = 8` cluster DAG, locked cross-group boundaries, strictly monotone 4-ULP bounding spheres & weighted RMS QEM error, 64-group macro-BVH tiles, guaranteed 1-cluster root shortcut, `Level::sphere` / `Mesh::sphere` / `Geometry::bounding_sphere`, and GPU-driven continuous per-cluster DAG LOD selection (`dag_cull.wesl`).
- **[Fixed (Stage 3)] Cluster builder is a median split of triangle centers.** `build_lod0_meshlets` uses parallel 30-bit Morton 4-pass LSB radix sort + L2-windowed CSR adjacency frontier growth (`<= 128` tris, `<= 256` verts) + small-fragment merge + 64-shard parallel dyadic position welding + 21-bit dyadic quantized vertex encoding (`12 B/vert`, 0-ULP shared boundaries). `Geometry::clustered` remains available for Stage 2 flat contracts.
- **[Fixed (Stage 2)] The GPU decides but does not generate.** `cluster_cull.wesl` runs GPU-side local-space frustum culling + two-phase 1-RCP Mara-McGuire Hi-Z with compact Pass-1 reject queues, and `cluster_compact.wesl` performs 4-word atomic workgroup bitmask prefix-sum triangle compaction into `(vis_slot << 9u) | local_v` indices drawn via a single `draw_indexed_indirect` per pass (`vertex.buffers = &[]`). `OPTIONAL_FEATURES` is cleaned to `TIMESTAMP_QUERY | INDIRECT_FIRST_INSTANCE`.
- **[Fixed (Stage 2)] A clustered instance entirely inside the frustum is drawn whole.** Fixed `RenderList::classify_clusters` to skip the early return when `cluster_group > 0` and routed all `use_clusters` meshes to GPU cluster culling when `RenderList::gpu_clusters` is enabled.
- **[Fixed (Stage 2)] Occlusion tests cluster ranges only.** Individual GPU clusters are now Hi-Z tested in `cluster_cull.wesl`, and non-clustered whole-mesh batches are Hi-Z occluded per instance in `instance_cull.wesl` (`WholeInstSlotBuffers`).
- **[Fixed (Stage 2, GPU + pick)] Clusters are main-view only.** Shadow cascades (`CasterList` + `encode_shadows`) now cull and compact clusters per cascade on the GPU, and `RenderList::pick` (`src/view_pick.rs`) rejects clusters by local AABB before testing triangles (software rasterizer remains deferred).
- **No visibility buffer.** `forward_lit.wesl` has `shade(Surface)` ready for one; nothing calls it except the forward fragment.
- **[Fixed (Stage 1/4)] No streaming or paging.** `GeometryPool` uses coalescing 7-stream `RangeFreeList` hole reuse (`vertices`, `indices`, `clusters`, `cluster_verts`, `cluster_tris`, `dag_hierarchy`, `group_residency`), `VirtualSlab` overflow slabs under `max_slab_bytes`, and `StreamingPolicy::Budgeted` (`src/streaming.rs`, `src/gpu_pool_dag.rs`) with 32-bit `group_residency` (`bit 31` resident + `bit 0` GPU hardware reference bit + `atomicMax` priority requests), async non-blocking readback, top-down parent-first admission, and leaf-first LRU eviction without repacking.
- **[Partially Fixed (Stage 3)] Vertex format.** Virtualized DAG clusters encode vertices as 12 bytes (`21-bit` global dyadic positions + `snorm16x2` branchless octahedral normals) decoded inline in `cluster_compact.wesl` and virtual vertex shaders; base unvirtualized `Vertex` remains 24 B without UV/tangent/color attributes (deferred to Stage 5).
- **[Fixed (Stage 0)] Timers.** `PassTimings` now includes `occlusion_early_ms`, `pyramid_ms`, `occlusion_late_ms`, and `prepass_late_ms` (all included in `total_ms()`, plus `occlusion_ms()` / `occlusion_overhead_ms()` helpers), and `OcclusionStats` provides non-blocking GPU atomic readback of `candidates`, `early_drawn`, `late_drawn`, and `skipped` ranges shown in the terrain HUD, DevTools, and benchmark tables.
- **[Fixed (Stage 1)] Per-renderer buffers.** `gpu::Renderer` and `lighting::LightingPipeline` now share a `SharedGpuScene` (`Arc<Mutex<GpuScene>>`) holding one `GeometryPool` and one `InstanceBuffer` (`with_gpu_scene` / `share_gpu_scene`), verified by `shared_gpu_scene_uploads_geometry_and_instances_once_across_renderers`.
- **[Fixed (Stage 1)] `InstanceBuffer` upload heuristics.** Tuned to `MERGE_GAP = 64` with `MAX_UPLOAD_RUNS = 24` span coalescing so scattered per-frame edits (e.g., 512 spaced material edits) collapse into one contiguous `queue.write_buffer` instead of hundreds of driver calls.

## 4. three.js parity: still open

- **Vertex attributes.** No UV or other `BufferGeometry` attributes (deliberately skipped: no textures consume them).
- **`gpu::Renderer::render`** draws meshes without shadows and without sphere clouds.
- **Lights.** Only the first visible `DirectionalLight` and `HemisphereLight` are used; the directional target is fixed at the origin; point and spot lights are still `lighting::LocalLight` (not in the prelude, not named `PointLight`/`SpotLight`).
- **Examples.** `garden`'s GPU path still passes an explicit `SunLight` (only `--software` reads the scene lights); `atom` does not use scene lights or `render(scene, camera)`.
- **Not renamed or missing:** `OrthographicCamera(left, right, top, bottom, …)` (symmetric `Camera::orthographic` only), `Group`, `InstancedMesh`, `LOD.addLevel` (`Mesh::with_lod`), `Raycaster` (`RenderList::pick`), `Clock` (`runtime::Time`), object-style `scene.add(object)`.
- **DevTools JSON** still uses the keys `metallic` and `emission`.
- **`prelude::Sphere`** is the cloud particle, which collides with the three.js meaning of a bounding sphere.

## 5. Audit findings not fixed (unreproduced)

Lighting (`crates/vela-lighting`, `src/lighting.rs`):

- **[Fixed (Stage 2)]** Shadow cache marks a static layer valid only inside `ShadowCache::confirm_rendered` after `LightingPipeline::encode` records the rebuild pass (using `pending_valid` staging).
- **[Fixed (Stage 2)]** `ShadowTargets::generation` is synced into `ShadowCache::sync_target_generation`, auto-invalidating all cached layers whenever shadow target textures are recreated or resized.
- **[Fixed (Stage 2)]** On cache hits, `ShadowCache::evaluate` uses the cached light basis consistently across both `view_projection` and SIMD cull bounds (never mixing live and cached bases).
- **[Fixed (Stage 2)]** `SceneLightingExtractor::refresh_static_revision` uses per-row `RowCasterMeta` + `Column::changed_since` in O(|moved| + |edited|) so material-only `Mesh` edits neither scan all meshes nor invalidate static shadow layers.
- **[Fixed (Stage 1)]** `LitRenderer::ensure_targets`, `GeometryPool`, and `Stream` use `checked_next_power_of_two` and clamp storage buffers against `max_buffer_size.min(max_storage_buffer_binding_size)`.
- **[Fixed (Stage 1)]** Added compile-time `const _: () = assert!(...)` stride assertions matching `VERTEX_STRIDE` (24 B), `INSTANCE_STRIDE` (80 B), `GpuClusterMeta` (48 B), and `GpuWholeBatch` (64 B).
- Cascade planes and light-space boxes exist only on the CPU (cascade `view_projection` matrices are now sent to `cluster_cull.wesl` for per-cascade GPU cluster culling).
- **[Fixed (Stage 1/3)]** Explicit two-sided policy via `Mesh::double_sided` (default `true`) with packed `snorm8x4` `NormalCone` backface cone culling active in `dag_cull.wesl` for single-sided virtualized meshes (`Mesh::with_double_sided(false)`).
- `simd_cascade_culler_matches_scalar_reference` still compares scalar with itself on x86_64: `CascadeBoundsSimd::cull_aabb_mask` has no x86 path (a per-mesh SSE2 twin measured only 1.16× and was rejected).
- Local-light extraction is a scalar per-light loop and re-uploads every light each frame.

Software and cloud paths:

- `software_cloud.rs`: if `project` panics in a worker, the phase gate is never completed and the other workers block forever.
- **[Fixed (Stage 1)]** `SphereCloud::push` now updates `bounds` and `radius` incrementally (`src/cloud.rs`).
- CPU `shade` and WGSL `shade_pbr` for clouds differ; the software image is not a reference for the GPU cloud.
- `encode_timed` and `encode_inner` in `gpu_cloud.rs` are near-duplicates.
- Cloud projection clamps bounds to `u16` while binning uses `u32` (spheres past 65,535 px are dropped).
- The cloud resolve trusts the caller's width; cloud dispatch sizing is a CPU worst case and overflow tiles are dropped silently.
- The HUD pipeline requires a `Depth32Float` attachment.

Assets and API:

- OBJ import: `single_index` splits vertices at normal seams (no welded adjacency), UVs and material ids are dropped, one zero normal rejects the file, `tobj`'s `ahash` is disabled.
- **[Fixed (Stage 1)]** Added `Mesh::set_geometry` recomputing `bounds` and `radius`, and updated `examples/terrain.rs` to toggle `Mesh::use_clusters` on one shared geometry.
- `Hit.triangle` indexes the selected LOD's index list, and for a clustered geometry the reordered list.
- `Scene`, `World` and `App` are `!Send` (`Box<dyn Erased>`, `Box<dyn Any>`).
- `Node` is roughly 200 bytes with a `String` name per node; **[Fixed (Stage 4)]** large-world double-precision coordinates (`WorldPos([f64; 3])`) and quantized camera-relative floating-origin rebasing (`Scene::rebase_origin(anchor, quantum)` + `RenderList::world_hit_position` + automatic static shadow-cache invalidation) eliminate `f32` jitter at planetary coordinates (`src/large_world.rs`).
- DevTools capture clones the whole `RenderList`; **[Improved (Stage 1)]** `RenderList::pick` (`src/view_pick.rs`) now rejects clusters by local AABB before testing their triangles.

## 6. SIMD and `unsafe`: candidates

- **Done (Stage 0):** `simd::transform_boxes` (`NEON x4` / `SSE2 x4` / `AVX2 x8` + scalar fallback) wired into `ClusterCull::run`; verified 4-wide NEON vector codegen on ARM64 and reduced terrain `clusters` CPU p50 from `0.274 -> 0.156 ms` (`1.76×`).
- **Done (Stage 1/2):** Added `src/simd_math.rs` with NEON/SSE2/scalar Newton-Raphson reciprocals (`rcp_nr_f32`, `rcp_nr_x4`), zero-inverse local-space frustum/slab transforms (`transform_planes_to_local`, `transform_slabs_to_local`, eliminating `transform_boxes` from `ClusterCull::run`), SIMD EPOS-14 + Ritter `BoundingSphere` + monotone `merge_spheres`, division-free/`sqrt`-free `NormalCone` (`pack_snorm8x4`), division-free `lod_splits_perspective`, branchless octahedral `snorm16x2` normal encoding/decoding, and conservative `f32_to_f16_ceil`.
- **Measured and rejected:** `Geometry::new` validation (19.3 → ~12.3 ms per 8M triangles, memory-bound, one-time), SSE2 twin of the per-mesh cascade test, x86 sphere-cloud cull, lazy instance packing.
- **Done (Stage 3/4):** Parallel 64-shard L2-resident dyadic position welding & open-border detection (`src/dag_weld.rs`), parallel Probabilistic QEM (`Quadric` with 1-RCP NR $3\times 3$ Cramer solver), lazy pop-time stack-array Link Condition & `sqrt`-free normal-flip guard, zero-allocation `8x8` 2D bitmask Hammer-Stroud FEM $L^2$ normal refitting (`src/dag_simplify.rs`, `src/dag_hierarchy.rs`), 21-bit dyadic vertex quantization, and GPU-driven continuous DAG LOD culling (`dag_cull.wesl`, covering batched LOD selection).
- **Never prototyped:** the software triangle rasterizer, software cloud projection and tile shading, `RenderList::pick`, `Graph::sync`, local-light culling, `f32_to_f16` (F16C), wasm `simd128`, AVX-512.

## 7. Process

- **[Fixed (Stage 0)] Benchmark harnesses are in the repo and results stored under `benchmarks/`.** Headless A/B frame and CPU/SIMD micro-benchmark harnesses live in `examples/garden_sim/bench.rs`, `examples/terrain_sim/bench.rs`, and `examples/garden_sim/report.rs` with per-feature toggles (`--clusters`, `--clustered-shadows`, `--occlusion`, `--retained-table`, `--shadows`, `--warmup`, `--frames`, `--single`, `--micro`), `p50`/`p95` stats, `--save` (writing `benchmarks/<date>_<commit>_<hardware>.{json,md}`), and `--compare benchmarks` before/after delta tables.
- **[Fixed (Stage 1)] Design document.** Created `docs/virtual_geometry.md` documenting Stages 1–4 virtual geometry data model, math/SIMD foundations, GPU culling/compaction, DAG/BVH design, streaming residency, and pass order.
- **Nothing was committed during the session**; this commit contains all of it at once.

## 8. Staged roadmap (core capability first)

Sections 1-7 group the debt by kind; this order builds capability. Small
correctness fixes are not a stage: do them in the files a stage already touches
(see Hygiene at the end). Deferred until the skeleton stands: vertex attributes
and UVs, the remaining three.js parity renames (section 4), the software
rasterizer and cloud paths (section 5), SIMD candidates that only help those
(section 6), and wasm/NEON work beyond the verification runs in Stage 0.

### Stage 0. Measurement harness — Complete

Closed: section 7 (in-repo A/B & micro-benchmark harnesses + root result storage), section 3 Timers (`PassTimings` occlusion slots + GPU skipped-range readback), section 1 (NEON, windowed examples + HUD layout, wasm32, occlusion edge paths, `ClusterCull::run` vectorization, quiet-machine baseline).

- [x] In-repo headless A/B frame & CPU/SIMD micro-benchmark harnesses in `garden` (`examples/garden_sim/bench.rs`) and `terrain` (`examples/terrain_sim/bench.rs`) with shared `benchmarks/` persistence (`examples/garden_sim/report.rs`), per-feature toggles (`--clusters`, `--clustered-shadows`, `--occlusion`, `--retained-table`, `--shadows`), warmup, `p50`/`p95`, `--save`, `--json`, and `--compare benchmarks`.
- [x] Expanded `PassTimings` with `occlusion_early_ms`, `pyramid_ms`, `occlusion_late_ms`, `prepass_late_ms` (included in `total_ms()`), plus non-blocking GPU atomic `OcclusionStats` readback (`candidates`, `early_drawn`, `late_drawn`, `skipped`) wired to HUD, DevTools, and benchmarks.
- [x] Verified NEON kernels on Apple M3 ARM64, windowed `atom`/`garden`/`terrain` + DevTools listeners + HUD layout, `wasm32-unknown-unknown` builds, all three occlusion edge paths (`tests/gpu.rs`), and vectorized `ClusterCull::run` (`simd::transform_boxes`); stored baseline in `benchmarks/<date>_<commit>_<hardware>.{json,md}` (and enforced commit-first benchmarking in `AGENTS.md`).

Done: every later stage can commit first, run `--benchmark --save`, and run `--compare benchmarks` to show a before/after delta table directly from the repo.

### Stage 1. Resource model and design — Complete

Closed: section 3 "Per-renderer buffers", "Terrain example memory", "`InstanceBuffer` upload heuristics"; section 7 "No design document"; the stride, storage-limit, `SphereCloud::push`, `Mesh::set_geometry`, and `RenderList::pick` cluster-rejection items of section 5.

- [x] Authored `docs/virtual_geometry.md` covering cluster data model (`GpuClusterMeta` 48 B), mathematical/SIMD foundations (`src/simd_math.rs`), Metal/Vulkan/WebGPU 1-draw virtual compaction, DAG/BVH LOD, chunked streaming, and pass order.
- [x] Shared `SharedGpuScene` (`GeometryPool` + `InstanceBuffer`) across `gpu::Renderer` and `LightingPipeline` with 5-stream coalescing `RangeFreeList` hole reuse, `Arc<[Vertex]>`/`Arc<[u32]>` zero-copy cluster sharing, `Mesh::use_clusters` / `Mesh::double_sided` / `set_geometry`, compile-time stride assertions, and storage-buffer limit clamping.

### Stage 2. GPU-driven visibility and shadows — Complete

Closed: section 3 "A clustered instance entirely inside the frustum is drawn whole", "The GPU decides but does not generate", "Occlusion tests cluster ranges only", GPU shadow/pick cluster paths; section 2 flat CPU cluster culling, occlusion overhead, and terrain shadows; all four `ShadowCache` correctness & O(|moved|+|edited|) invalidation items of section 5.

- [x] GPU-driven cluster frustum culling + two-phase 1-RCP Mara-McGuire sphere Hi-Z with compact Pass-1 reject queues (`cluster_cull.wesl`), 4-word workgroup bitmask triangle compaction (`cluster_compact.wesl`) into a single `draw_indexed_indirect` per pass (`vertex.buffers = &[]`), cached `DepthPyramid` mip-0 bind groups, and cleaned `OPTIONAL_FEATURES`.
- [x] Batched whole-instance GPU Hi-Z occlusion (`instance_cull.wesl` / `WholeInstSlotBuffers`) covering non-clustered meshes, and GPU-clustered CSM shadow cascades (`clustered_shadows = true` default) with zero-pixel-diff verification.
- [x] Fixed all four `ShadowCache` bugs (`confirm_rendered`, `ShadowTargets::generation` sync, consistent cached basis, and O(|moved|+|edited|) `RowCasterMeta` + `Column::changed_since` static-only invalidation).
- **Measured on Apple M3 Metal (`c8b23b2` vs `fe17300`, `benchmarks/2026-12-15_c8b23b2_apple-m3-metal-aarch64.{json,md}`):**
  - `garden` `ab: 512 mesh edits/frame`: CPU `2.688 -> 0.850 ms` (**`-68.4%`**), Frame `8.189 -> 4.433 ms` (**`-45.9%`**, `115.7 -> 218.3 FPS`).
  - `garden` `ab: clusters + occlusion`: CPU `0.585 -> 0.530 ms` (**`-9.4%`**), Frame `5.143 -> 4.320 ms` (**`-16.0%`**, `159.0 -> 224.9 FPS`).
  - `terrain` (4.5M tris, shadows ON) `clusters + occlusion`: CPU `0.188 -> 0.055 ms` (**`-70.9%`**), Frame `6.779 -> 3.689 ms` (**`-45.6%`**), GPU Shadows `2.12 -> 0.06 ms` (**`35.3×`**), GPU Total `6.77 -> 3.56 ms`, `5204/9971` clusters occluded.
  - `terrain` (4.5M tris, shadows OFF) `clusters + occlusion`: CPU `0.192 -> 0.044 ms` (**`-76.8%`**), Frame `4.616 -> 3.475 ms` (**`-24.7%`**), GPU Total `4.18 -> 3.44 ms`.
  - `ClusterCull::run` CPU micro-benchmark (zero-inverse local planes): `0.097 -> 0.061 ms` (35k), `0.164 -> 0.104 ms` (62.5k), `0.381 -> 0.231 ms` (140.6k) — **`1.58×–1.65×` faster**.

### Stage 3. Cluster hierarchy and levels of detail — Complete

Closed: section 3 "No level of detail in clusters", "Cluster builder is a median split", and quantized cluster vertex encoding; section 5 single-sided backface cone culling; section 6 batched LOD selection.

- [x] Parallel L2-windowed Morton adjacency meshlets (`<= 128` tris, `<= 256` verts) + small-fragment merge, 64-shard parallel dyadic position welding & open-border detection (`src/dag_weld.rs`), and 21-bit global dyadic vertex quantization + `snorm16x2` octahedral normals (`12 B/vert`, 0-ULP shared boundaries, `> 90 dB` PSNR).
- [x] Watertight `G = 8` cluster DAG (`src/dag.rs`, `src/dag_simplify.rs`, `src/dag_hierarchy.rs`) using Probabilistic QEM (Trettner & Kobbelt 2020, 1-RCP NR Cramer solver), lazy pop-time stack-array Link Condition + locked-boundary half-edge guard + `sqrt`-free normal-flip guard, zero-allocation `8x8` 2D bitmask Hammer-Stroud FEM $L^2$ normal refitting, monotone 4-ULP spheres & error bounds, `Level::sphere` / `Mesh::sphere` / `Geometry::bounding_sphere`, 64-group macro-BVH tiles, and guaranteed 1-cluster root (`groups[0]`). Builds 4.5M-tri terrain in `1.72–1.78 s` (`~2.5–2.6M` tris/sec on Apple M3).
- [x] GPU-driven DAG traversal, $O(1)$ 1-cluster root shortcut, division-free/`sqrt`-free monotone cuts, single-sided `NormalCone` backface culling, and two-phase 1-RCP Mara-McGuire Hi-Z (`dag_cull.wesl`, strictly 8 storage bindings) feeding the 1-draw virtual compactor across main views and CSM shadows (`tests/dag.rs` + `tests/gpu.rs`).
- **Measured on Apple M3 Metal (`1ded37c` vs baseline `fe17300` & Stage 2 `c8b23b2`, `benchmarks/2026-12-15_1ded37c_apple-m3-metal-aarch64.{json,md}`):**
  - **Offline DAG build (4.5M tris):** `1.72–1.78 s` (`41,578` leaves, `9,146` groups, `143` tiles, `16` LODs; `12.7×` faster than initial `21.93 s` prototype).
  - `terrain` (4.5M tris, shadows ON) `clusters`: CPU `0.151 -> 0.064 ms` (**`-57.6%`**), Frame `6.928 -> 5.248 (Stage 2) -> 2.893 ms` (**`-58.2%` / `2.39×` vs `fe17300`; `1.81×` vs Stage 2**), GPU Total `7.50 -> 4.91 -> 2.21 ms` (**`3.39×` vs `fe17300`**).
  - `terrain` (4.5M tris, shadows ON) `clusters + occlusion`: CPU `0.188 -> 0.067 ms` (**`-64.2%`**), Frame `6.779 -> 3.689 (Stage 2) -> 2.904 ms` (**`-57.2%` / `2.33×` vs `fe17300`; `-21.3%` vs Stage 2**), GPU Total `6.77 -> 3.56 -> 2.17 ms` (**`3.12×` vs `fe17300`, `1.64×` vs Stage 2**; `Shd 2.12 -> 0.06 ms`, `Pre+Lt 1.15 -> 0.18 ms`, `Lit 1.41 -> 0.42 ms`), active cut `1,820` clusters (`281` occluded, `1,539` drawn vs `9,971` flat clusters — **`5.48×` cluster reduction**).
  - `terrain` (4.5M tris, shadows OFF) `clusters`: CPU `0.152 -> 0.056 ms` (**`-62.9%`**), Frame `4.790 -> 5.140 (Stage 2) -> 2.564 ms` (**`-46.5%` / `1.87×` vs `fe17300`; `2.00×` vs Stage 2**), GPU Total `4.62 -> 4.84 -> 2.57 ms` (**`1.80×` vs `fe17300`**).
  - `terrain` (4.5M tris, shadows OFF) `clusters + occlusion`: CPU `0.192 -> 0.054 ms` (**`-71.8%`**), Frame `4.616 -> 3.475 (Stage 2) -> 2.574 ms` (**`-44.2%` / `1.79×` vs `fe17300`; `-25.9%` vs Stage 2**), GPU Total `4.18 -> 3.44 -> 2.59 ms` (**`1.61×` vs `fe17300`, `1.33×` vs Stage 2**), `281/1,820` clusters occluded.
  - `garden` `ab: 512 mesh edits/frame`: CPU `2.688 -> 1.004 ms` (**`-62.6%`**), Frame `8.189 -> 4.707 ms` (**`-42.5%`**, `115.7 -> 186.9 FPS`); `ab: clusters + occlusion`: Frame `5.143 -> 4.490 ms` (**`-12.7%`**, `159.0 -> 187.5 FPS`), `17,505/20,470` clusters occluded.
  - CPU & SIMD micro-benchmarks: `simd::cull_boxes` **`1.66×`** (`NEON x4`), `simd::cull_boxes_slabs (4x)` **`2.59×`** (`NEON x4`), `ClusterCull::run` `0.069 ms` (41.6k) / `0.103 ms` (62.5k, **`1.59×`** vs `fe17300`) / `0.233 ms` (140.6k, **`1.64×`** vs `fe17300`).

### Stage 4. Streaming and paging — Complete

Closed: section 3 "No streaming or paging"; section 5 large-world `f32` coordinate jitter.

- [x] 7-stream coalescing `RangeFreeList` pool allocator (`GeometryPool`) with `VirtualSlab` overflow under `max_slab_bytes`, `StreamingPolicy::Immediate` & `StreamingPolicy::Budgeted { upload_bytes_per_frame, max_resident_bytes }` (`src/streaming.rs`, `src/gpu_pool_dag.rs`).
- [x] 32-bit atomic `group_residency` (`bit 31` resident + `bits 1..30` `cluster_offset` + `bit 0` GPU hardware reference bit via read-before-`atomicOr`, non-resident `(frame_stamp << 16) | prio` via `atomicMax`), non-blocking async readback, crack-free coarse parent fallback (including frame-0 pinned root), top-down parent-first admission, and leaf-first (`active_child_refs == 0`) LRU hole-reuse eviction without repacking (`tests/gpu.rs`).
- [x] Camera-relative `f64` large worlds (`WorldPos([f64; 3])`, `Scene::spawn_at_world`, `Scene::set_world_pos`, `Scene::world_pos`, quantized `Scene::rebase_origin(anchor, quantum)` with zero work inside cell and automatic static shadow-cache invalidation, `RenderList::world_hit_position` in `src/large_world.rs`).

### Stage 5. API shell and multithreading

Closes: section 4 three.js parity, section 5 `!Send`, `Node` size, DevTools
capture clone and `pick` cost.

- `render()` with shadows and clouds; scene lights in every example; `Send` for
  `Scene`/`World`/`App`; parallel extract; `Group`, `InstancedMesh`, `Raycaster`,
  `Clock`, the asymmetric orthographic camera.

Done when: the documented three.js surface works through one call path.

### Hygiene (in files a stage already touches)

- ~~`SphereCloud::push` stale bounds~~ **[Fixed Stage 1]**; ~~stale bounds after swapping `Mesh.geometry`~~ **[Fixed Stage 1 (`Mesh::set_geometry`)]**; remaining: the software_cloud phase gate on panic; the cloud projection `u16` clamp against `u32` binning; an OBJ zero normal; `Hit.triangle` indexing; DevTools JSON keys; HUD depth format.
