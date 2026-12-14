# Debt

What the virtual-geometry preparation session left undone, unverified or knowingly imperfect.
Numbers are from an i9-14900K + RTX 4060 Ti (Vulkan) at 1280×720 unless noted.
"Audit" items come from three read-only source audits and were **not reproduced** unless marked.

## 1. Never run or never checked

- **NEON kernels.** `src/simd.rs` compiles and passes Clippy for `aarch64-apple-darwin`; it has never executed. Same generic kernel as SSE2/AVX2, six one-line primitives differ. Needs a run of `tests/contracts.rs` and `tests/lighting.rs` on ARM.
- **Windowed examples.** `garden`, `atom` and `terrain` were only run `--headless`. Window creation, resize, key handling, HUD layout (the garden HUD box was widened blind) and the terrain DevTools server (`Devtools::start` skips the listener when headless) were never exercised.
- **wasm32.** Only `cargo check` of the non-GPU features. The SIMD module falls back to scalar there; no `simd128` path exists.
- **Occlusion edge paths.** Not tested: window resize with occlusion on, a device without `INDIRECT_FIRST_INSTANCE` (occlusion silently turns off because `Stream::candidates` returns `None`), and the LDR path (no HDR prepass: occlusion is silently inactive).
- **`ClusterCull::run` vectorization.** The box transform loop in `src/clusters.rs` relies on the compiler vectorizing it; the generated code was not inspected and no explicit kernel was tried.
- **Benchmark noise.** Other processes (load average up to 33) ran during several measurement series. The last with-shadows terrain benchmark is unusable. Re-measure on a quiet machine before trusting small deltas (anything under about 0.05 ms).

## 2. Known costs and regressions

- **Mesh edited every frame.** `RenderList::extract` alone was 12–17% slower than HEAD in three of four stress configurations (e.g. 1.065 → 1.277 ms at 113k meshes); the whole frame was still faster.
- **`Scene::get_mut`** costs about 0.3–0.5 ns more (2.9–3.1 → 3.2–3.4 ns) for every component type because of the `Column` change log.
- **Change log covers value edits only.** Adding, removing or reordering mesh rows, `iter_mut`, `animate::<Mesh>` and more than `CHANGE_LOG` (4096) edits rebuild the whole `InstanceTable` (0.14 ms at 56k rows on 8 threads, 0.3–0.8 ms at 113k).
- **Flat cluster culling on the CPU.** Every cluster of a partly visible instance is transformed and tested each frame: about 0.15 ms for 62,500 clusters, 0.6–0.7 ms for 140,625.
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
- **Timers.** `PassTimings` has no slots for the occlusion dispatches, the pyramid build or the late prepass part, so the "gpu" figures in the terrain HUD exclude them. The HUD cannot show how many ranges the GPU skipped (needs a readback).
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

## 6. SIMD and `unsafe`: candidates not done

- **Measured and rejected:** `Geometry::new` validation (19.3 → ~12.3 ms per 8M triangles, memory-bound, one-time), SSE2 twin of the per-mesh cascade test, x86 sphere-cloud cull, lazy instance packing.
- **Never prototyped:** the software triangle rasterizer, software cloud projection and tile shading, `RenderList::pick`, batched LOD selection (about 0.07 ms of `classify` at 56k meshes), `Graph::sync`, local-light culling, `f32_to_f16` (F16C), a hand-written cluster box transform, wasm `simd128`, AVX-512.

## 7. Process

- **Benchmark harnesses are not in the repo.** The A/B frame benchmark, the cluster and occlusion proofs and the micro-benchmarks lived in `/tmp` and are gone. The offer to add the A/B frame benchmark as a headless `garden` mode was not taken up.
- **No design document** for the virtual-geometry path; the README rows are the only description.
- **Nothing was committed during the session**; this commit contains all of it at once.

## 8. Suggested order for the next session

1. Clusters in the shadow cascades (largest fixed cost in the terrain frame).
2. Hierarchical or GPU-side cluster culling with compaction (removes the flat CPU cost, feeds occlusion without a CPU candidate list).
3. Occlusion for instances entirely inside the frustum and for non-clustered meshes.
4. Cluster hierarchy with levels of detail.
5. Per-row static-shadow invalidation with `Column::changed_since`, and the shadow-cache commit ordering.
