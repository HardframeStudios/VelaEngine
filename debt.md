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
- **Flat cluster culling on the CPU.** Every cluster of a partly visible instance is transformed and tested each frame: after `simd::transform_boxes` vectorization on Apple M3 NEON, about `0.098 ms` for 35,157 clusters, `0.165 ms` for 62,500, `0.382 ms` for 140,625 (down from ~0.6–0.7 ms pre-vectorization; GPU-driven culling in Stage 2 removes the flat CPU loop altogether).
- **Occlusion has a fixed cost** of roughly 0.2 ms per frame (two compute dispatches, one pyramid build, a second prepass part, two extra multi-draws) plus 0.16–0.4 ms CPU. It made a 4.5M-triangle frame 0.3–0.6 ms slower on an open camera path.
- **Scenes without clusters** may pay about 0.02 ms in `garden` for the cluster branch in `RenderList::classify`; one series showed parity, another +0.01–0.06 ms under load.
- **Terrain shadows.** The cascades redraw the whole clustered mesh every frame while the camera moves (about 2 ms at 4.5M triangles) and hide most of the cluster and occlusion gain in the shipped example.
- **Terrain example memory.** It keeps the whole and the clustered geometry loaded and pooled at once (two full vertex and index copies).

## 3. Virtual geometry: not built

- **No level of detail in clusters.** One fixed detail, no cluster hierarchy or DAG, no monotone error metric, no simplification with locked borders. `select_mesh_lod` is still per mesh and box-based; `Level` has no bounding sphere.
- **Cluster builder is a median split of triangle centers** (`clusters::partition`). No adjacency, no shared-border tracking, no vertex-count limit per cluster, vertices are duplicated whole (`vertices.to_vec()`) and never reordered or quantized.
- **The GPU decides but does not generate.** The CPU frustum-culls every cluster and uploads the candidate list; `occlusion.wesl` only sets each draw's instance count. No GPU-side frustum test, no compaction, no `multi_draw_indexed_indirect_count`. `OPTIONAL_FEATURES` requests `MULTI_DRAW_INDIRECT_COUNT`, `SHADER_INT64` and `SHADER_INT64_ATOMIC_MIN_MAX` that nothing uses yet.
- **A clustered instance entirely inside the frustum is drawn whole** (`RenderList::classify_clusters` returns early), so it gets neither cluster nor occlusion culling.
- **Occlusion tests cluster ranges only**, in groups of `OCCLUSION_GROUP` (16) clusters. Non-clustered meshes and whole-instance batches are never occlusion-culled. Only the main stream is covered.
- **Clusters are main-view only.** Shadow cascades (`CasterList`), the software rasterizer and `RenderList::pick` treat a clustered mesh as a whole.
- **No visibility buffer.** `forward_lit.wesl` has `shade(Surface)` ready for one; nothing calls it except the forward fragment.
- **No streaming or paging.** `GeometryPool` is one vertex and one index buffer with a bump cursor; holes are reclaimed only by a full repack that re-uploads every live geometry; a single buffer is capped by `max_buffer_size`.
- **Vertex format.** Still 24 bytes of position + normal: no UV, tangent or colour, no quantization. WGSL must read it as six `f32` (a struct of two `vec3f` is 32 bytes).
- **[Fixed (Stage 0)] Timers.** `PassTimings` now includes `occlusion_early_ms`, `pyramid_ms`, `occlusion_late_ms`, and `prepass_late_ms` (all included in `total_ms()`, plus `occlusion_ms()` / `occlusion_overhead_ms()` helpers), and `OcclusionStats` provides non-blocking GPU atomic readback of `candidates`, `early_drawn`, `late_drawn`, and `skipped` ranges shown in the terrain HUD, DevTools, and benchmark tables.
- **Per-renderer buffers.** `gpu::Renderer` and `lighting::LightingPipeline` each own a `GeometryPool` and an `InstanceBuffer`; using both uploads everything twice. Every `RenderList` owns its own `InstanceTable`.
- **`InstanceBuffer` upload heuristics** (`MERGE_GAP = 32`, full upload above half dirty) were chosen, not tuned.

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

- Shadow cache marks a static layer valid inside `ShadowCache::evaluate`, before anything is rendered; a dropped frame leaves it empty but "hit".
- Cache state lives in the extractor and the static texture in `LitRenderer`; recreating one without the other gives hits against an empty texture.
- A cache hit accepts a slightly rotated sun and then mixes the live and the cached light basis in the cull bounds.
- Any `Mesh` write bumps the column epoch and invalidates all four static shadow layers (`refresh_static_revision`). `Column::changed_since` now makes a per-row fix possible; not done.
- `max_culled_entries.next_power_of_two()` can overflow; storage buffers are not checked against `max_storage_buffer_binding_size`.
- `VERTEX_STRIDE` / `INSTANCE_STRIDE` duplicate `size_of` without a compile-time assertion.
- Cascade planes and light-space boxes exist only on the CPU.
- No back-face culling in any mesh pipeline (deliberate for two-sided shading; cluster pipelines should decide explicitly).
- `simd_cascade_culler_matches_scalar_reference` still compares scalar with itself on x86_64: `CascadeBoundsSimd::cull_aabb_mask` has no x86 path (a per-mesh SSE2 twin measured only 1.16× and was rejected).
- Local-light extraction is a scalar per-light loop and re-uploads every light each frame.

Software and cloud paths:

- `software_cloud.rs`: if `project` panics in a worker, the phase gate is never completed and the other workers block forever.
- `SphereCloud::push` leaves `bounds` and `radius` stale.
- CPU `shade` and WGSL `shade_pbr` for clouds differ; the software image is not a reference for the GPU cloud.
- `encode_timed` and `encode_inner` in `gpu_cloud.rs` are near-duplicates.
- Cloud projection clamps bounds to `u16` while binning uses `u32` (spheres past 65,535 px are dropped).
- The cloud resolve trusts the caller's width; cloud dispatch sizing is a CPU worst case and overflow tiles are dropped silently.
- The HUD pipeline requires a `Depth32Float` attachment.

Assets and API:

- OBJ import: `single_index` splits vertices at normal seams (no welded adjacency), UVs and material ids are dropped, one zero normal rejects the file, `tobj`'s `ahash` is disabled.
- Swapping `Mesh.geometry` in place leaves `bounds` and `radius` stale (the terrain example does exactly this; safe there only because both geometries share bounds).
- `Hit.triangle` indexes the selected LOD's index list, and for a clustered geometry the reordered list.
- `Scene`, `World` and `App` are `!Send` (`Box<dyn Erased>`, `Box<dyn Any>`).
- `Node` is roughly 200 bytes with a `String` name per node; world coordinates are plain `f32` with no camera-relative rendering.
- DevTools capture clones the whole `RenderList`; `pick` tests every triangle of every instance that passes the box test.

## 6. SIMD and `unsafe`: candidates

- **Done (Stage 0):** `simd::transform_boxes` (`NEON x4` / `SSE2 x4` / `AVX2 x8` + scalar fallback) wired into `ClusterCull::run`; verified 4-wide NEON vector codegen on ARM64 and reduced terrain `clusters` CPU p50 from `0.274 -> 0.156 ms` (`1.76×`).
- **Measured and rejected:** `Geometry::new` validation (19.3 → ~12.3 ms per 8M triangles, memory-bound, one-time), SSE2 twin of the per-mesh cascade test, x86 sphere-cloud cull, lazy instance packing.
- **Never prototyped:** the software triangle rasterizer, software cloud projection and tile shading, `RenderList::pick`, batched LOD selection (about 0.07 ms of `classify` at 56k meshes), `Graph::sync`, local-light culling, `f32_to_f16` (F16C), wasm `simd128`, AVX-512.

## 7. Process

- **[Fixed (Stage 0)] Benchmark harnesses are in the repo and results stored under `benchmarks/`.** Headless A/B frame and CPU/SIMD micro-benchmark harnesses live in `examples/garden_sim/bench.rs`, `examples/terrain_sim/bench.rs`, and `examples/garden_sim/report.rs` with per-feature toggles (`--clusters`, `--clustered-shadows`, `--occlusion`, `--retained-table`, `--shadows`, `--warmup`, `--frames`, `--single`, `--micro`), `p50`/`p95` stats, `--save` (writing `benchmarks/<date>_<commit>_<hardware>.{json,md}`), and `--compare benchmarks` before/after delta tables.
- **No design document** for the virtual-geometry path; the README rows are the only description.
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

### Stage 1. Resource model and design

Closes: section 3 "Per-renderer buffers"; section 7 "No design document"; the
stride and storage-limit checks of section 5.

- Write the design document for the visibility, LOD and streaming path: cluster
  data model, hierarchy and error metric, pool/residency and pass order.
- One `GeometryPool` and one `InstanceBuffer` shared by `gpu::Renderer` and
  `LightingPipeline`; stable slots and handles that streaming can free later;
  compile-time stride assertions and storage-buffer limit checks.

Done when: the design exists and the two renderers upload geometry once.

### Stage 2. GPU-driven visibility and shadows

Closes: section 3 "A clustered instance entirely inside the frustum is drawn
whole", "The GPU decides but does not generate", "Occlusion tests cluster ranges
only", remaining main-view-only paths; section 2 terrain shadows; section 1
occlusion edge paths; the shadow-cache correctness items of section 5.

- Drop the `classify_clusters` early return; GPU-side frustum test, compaction
  and `multi_draw_indexed_indirect_count`; occlusion for whole instances and
  non-clustered meshes; use or drop the requested `OPTIONAL_FEATURES`.
- Caster lists cull clusters per cascade through the same machinery, removing the
  fixed ~2 ms in the terrain frame.
- Shadow cache: mark a layer valid only after it renders, one owner for state and
  texture, do not mix a cached and a live basis, per-row invalidation via
  `Column::changed_since`.

Done when: the flat CPU cluster cost is gone, occlusion covers every draw type,
shadow cascades no longer draw whole clusters.

### Stage 3. Cluster hierarchy and levels of detail

Closes: section 3 "No level of detail in clusters" and "Cluster builder is a
median split".

- Adjacency-aware builder with locked borders and a vertex-count limit, monotone
  error metric, `Level` bounding sphere, cluster hierarchy/DAG, per-cluster
  selection replacing the per-mesh box choice (which also covers batched LOD
  selection of section 6).

Done when: terrain draws fewer triangles with no cracks and selection costs a
fraction of a millisecond.

### Stage 4. Streaming and paging

Closes: section 3 "No streaming or paging"; section 5 large-world items.

- Pool allocator with hole reuse and chunks under `max_buffer_size`, background
  upload with a per-frame budget, residency driven by LOD, camera-relative
  rendering for large worlds. Vertex attributes (UVs and the rest) arrive here
  only when a consumer needs them.

Done when: geometry loads and unloads without a frame hitch or a full repack.

### Stage 5. API shell and multithreading

Closes: section 4 three.js parity, section 5 `!Send`, `Node` size, DevTools
capture clone and `pick` cost.

- `render()` with shadows and clouds; scene lights in every example; `Send` for
  `Scene`/`World`/`App`; parallel extract; `Group`, `InstancedMesh`, `Raycaster`,
  `Clock`, the asymmetric orthographic camera.

Done when: the documented three.js surface works through one call path.

### Hygiene (in files a stage already touches)

- `SphereCloud::push` stale bounds; the software_cloud phase gate on panic; the
  cloud projection `u16` clamp against `u32` binning; an OBJ zero normal; stale
  bounds after swapping `Mesh.geometry`; `Hit.triangle` indexing; DevTools JSON
  keys; HUD depth format.
