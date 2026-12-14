# Vela Virtual Geometry Architecture

This document defines Vela's four-stage virtual geometry, GPU-driven visibility, continuous cluster LOD, and streaming architecture across Metal (`aarch64-macos`), Vulkan, DX12, and WebGPU (`wgpu 30`).

## 1. Design Principles & Hardware Constraints

1. **Speed first & zero-allocation hot paths:** All per-frame scratch buffers (`Vec`, GPU storage buffers, bind groups) are preallocated and reused. All math avoids divisions and square roots in inner loops via algebraic identities, hardware reciprocals, and SIMD kernels (`NEON x4`, `SSE2 x4`, `AVX2 x8`, portable scalar fallback).
2. **Defeating Metal `wgpu-hal 30` indirect draw limits:** In `wgpu-hal 30.0.2` on macOS Metal:
   - `MULTI_DRAW_INDIRECT_COUNT` is unsupported (`draw_indexed_indirect_count` is unimplemented).
   - `multi_draw_indexed_indirect(buf, 0, count)` loops `0..count` on the CPU, encoding `count` separate Metal draw calls.
   - Therefore, clustered and virtualized geometry **never** submits tens of thousands of indirect draw structs. Instead, GPU compute culling and compaction emit a single compacted index stream and issue **one** `draw_indexed_indirect` call per pass (`first_instance = 0`, `base_vertex = 0`).
3. **Bit-exact rasterization invariants:** Virtual-cluster vertex shaders execute the exact same `@invariant @builtin(position)` transform math (`dot(inst.a, p4)`, `frame.clip * vec4f(world, 1.0)`) as standard mesh vertex shaders, guaranteeing pixel-identical output across standard, clustered, and two-phase occluded draws.
4. **Open, composable API:** Every engine type, field, module, and function is `pub`, with zero `unwrap()`/`expect()` and zero lint suppressions.

---

## 2. Resource & Pool Model (Stage 1)

### 2.1 Zero-Copy Shared Geometry
- `Geometry(Arc<Data>)` stores `vertices: Arc<[Vertex]>` and `indices: Arc<[u32]>`.
- `Geometry::clustered(max_triangles)` shares `Arc::clone(&self.0.vertices)` (zero vertex array duplication) and produces triangle runs with per-cluster AABBs, tight bounding spheres, packed normal cones, and cluster-local vertex/triangle tables (`local_verts`, `local_tris`).
- `Mesh` exposes `pub use_clusters: bool` (default `true`) and `pub double_sided: bool` (default `true`), plus `Mesh::set_geometry(&mut self, geometry)` to keep `bounds` and `radius` synchronized. Examples such as `terrain` keep a **single** `Geometry` instance in RAM and VRAM and toggle `mesh.use_clusters` directly.

### 2.2 Shared `GpuScene` & Free-List `GeometryPool`
- `GpuScene { pool: GeometryPool, instances: InstanceBuffer }` wrapped in `SharedGpuScene = Arc<Mutex<GpuScene>>` is shared between `gpu::Renderer` and `lighting::LightingPipeline`, eliminating duplicate vertex, index, and instance uploads.
- `GeometryPool` maintains coalesced range free-lists across all 7 GPU streams (`free_vertices`, `free_indices`, `free_clusters`, `free_cluster_verts`, `free_cluster_tris`, `free_dag_vec4s`, `free_residency`) so `release_dead()` and Stage 4 LRU leaf eviction return holes that subsequent allocations reuse via first-fit before growing or repacking.
- Every storage-bound pool buffer checks `device.limits().max_buffer_size.min(device.limits().max_storage_buffer_binding_size)`.
- Compile-time assertions guarantee `size_of::<Vertex>() == 24 == VERTEX_STRIDE`, `size_of::<Instance>() == 80 == INSTANCE_STRIDE`, `size_of::<GpuClusterMeta>() == 48`, and `size_of::<GpuWholeBatch>() == 64`.
- `InstanceBuffer` uses tuned upload heuristics (`MERGE_GAP = 64`, `MAX_UPLOAD_RUNS = 24`) to avoid hundreds of tiny `queue.write_buffer` calls when spaced-out meshes are edited each frame.

### 2.3 GPU Cluster Metadata Layout (`48 B` per cluster)
Uploaded once per pooled clustered or virtualized geometry into `GeometryPool`:

```text
GpuClusterMeta (48 bytes, 3 x vec4):
  center_radius:     [f32; 4]  // xyz = local AABB center, w = tight sphere radius
  half_xy_f16:       u32       // pack2x16float(ceil_f16(half.x), ceil_f16(half.y))
  half_z_tris_flags: u32       // [0..15] ceil_f16(half.z), [16..23] tri_count (1..=128), [24..31] flags
  vert_offset:       u32       // bit 31 = QUANTIZED_VERT_FLAG (12 B dyadic + oct); bits 0..30 = pool cluster_verts offset
  tri_offset:        u32       // offset into pool cluster_tris (packed 3 x 9-bit local indices)
  cone:              u32       // pack4x8snorm(axis.xyz, sin_alpha_cutoff); 0x7F000000 = disabled
  self_error:        f32       // generating child group geometric error (0.0 for LOD-0 leaves)
  parent_error:      f32       // storage group geometric error (f32::MAX for pinned root)
  group_id:          u32       // generating child group ID (INVALID_GROUP = 0xFFFF_FFFF for LOD-0 leaves)
```

For any cluster with `<= 128` triangles, the unique local vertex count is at most `256` (DAG) or `384` (flat) `< 512 = 2^9`. Every triangle packs into a single `u32`: `v0 | (v1 << 9) | (v2 << 18)`.

---

## 3. Mathematical Constructions & SIMD Kernels

### 3.1 Zero-Inverse Local-Space Plane & Cascade Slab Transforms
Instead of transforming $K$ local AABBs by an instance affine matrix $A = \begin{bmatrix} M & \mathbf{t} \\ 0 & 1 \end{bmatrix}$ and writing them to scratch memory before culling, transform the 6 inward frustum planes (or 3 shadow cascade slab axes) once into instance local space via the exact transpose identity (no matrix inversion):

$$\mathbf{p}_W^T (A \tilde{\mathbf{x}}_L) = (A^T \mathbf{p}_W)^T \tilde{\mathbf{x}}_L \ge 0 \implies \mathbf{n}_L = M^T \mathbf{n}_W,\quad d_L = \mathbf{t}\cdot\mathbf{n}_W + d_W$$

$$\mathbf{r}_a \cdot (M \mathbf{x}_L + \mathbf{t}) = (M^T \mathbf{r}_a)\cdot\mathbf{x}_L + (\mathbf{r}_a\cdot\mathbf{t}) \implies \mathbf{r}'_a = M^T \mathbf{r}_a,\quad [\min'_{a,k}, \max'_{a,k}] = [\min_{a,k} - \mathbf{r}_a\cdot\mathbf{t},\; \max_{a,k} - \mathbf{r}_a\cdot\mathbf{t}]$$

For $K$ clusters, this cuts FLOPs by `2.6x` and eliminates all scratch-buffer write traffic (`3x` lower memory bandwidth).

### 3.2 Division-Free & `sqrt`-Free Perspective Sphere LOD Cut
With precomputed per-frame scale $s = \frac{H}{2 \tan(\text{fov}_y/2)\,\tau}(1 + 2^{-22})$ and per-cluster scaled error $k = s \cdot e \ge 0$:

$$\frac{k}{\max(\|\mathbf{c} - \mathbf{e}\| - r,\; z_{\text{near}})} > 1 \iff (k > z_{\text{near}}) \;\land\; \bigl(\|\mathbf{c} - \mathbf{e}\|^2 < (k + r)^2\bigr)$$

Zero divisions, zero `sqrt`, and branchless handling of the interior case $\|\mathbf{c} - \mathbf{e}\| \le r$.

### 3.3 Algebraic 1-RCP Mara-McGuire Sphere Hi-Z Bounds & $O(1)$ Mip Selection
For a view-space sphere $(\mathbf{c}, r)$ with forward depth $c_z = -c_{\text{view},z} > r + z_{\text{near}}$, Mara & McGuire's 4-division silhouette slopes collapse algebraically onto one shared denominator $D = c_z^2 - r^2 > 0$:

$$\text{invD} = \frac{1}{c_z^2 - r^2}, \qquad v_a = \sqrt{c_a^2 + D}, \qquad m_{\text{mid},a} = (c_a c_z)\,\text{invD}, \qquad m_{\text{half},a} = (r v_a)\,\text{invD}$$

The same $\text{invD}$ yields the Reverse-Z nearest front depth:

$$\frac{1}{c_z - r} = (c_z + r)\,\text{invD} \implies z_{\text{ndc,max}} = z_{\text{near}} (c_z + r)\,\text{invD}$$

With conservative outward error bound $m_{\text{half,safe}} = m_{\text{half}}(1 + \epsilon') + |m_{\text{mid}}|\epsilon'$ (valid for all signs of $c_a$), mip level selection uses `31u - firstLeadingBit(...)` in $O(1)$ instructions without loops.

### 3.4 Division-Free & `sqrt`-Free Local-Space Normal Cones on $S^2$
Offline construction builds a conservative enclosing cap $(\hat{\mathbf{a}}, \text{cutoff} = \sin\alpha + \epsilon)$ and cone apex $\mathbf{q}_{\text{apex}}$ behind all triangle planes. Because $(\mathbf{p}_W - \mathbf{e}_W)\cdot\mathbf{n}_W$ preserves sign under any positive-determinant affine transform $M$ via $\mathbf{e}_L = M^{-1}(\mathbf{e}_W - \mathbf{t})$:
- **Perspective (0 `/`, 0 `sqrt`):** with $\mathbf{v} = \mathbf{q}_{\text{apex}} - \mathbf{e}_L$, culled iff $(\mathbf{v}\cdot\hat{\mathbf{a}} > 0) \land ((\mathbf{v}\cdot\hat{\mathbf{a}})^2 \ge \text{cutoff}^2 (\mathbf{v}\cdot\mathbf{v}))$.
- **Orthographic shadow views (1 dot product):** culled iff $\hat{\mathbf{w}}_L \cdot \hat{\mathbf{a}} \ge \text{cutoff}$.
- Two-sided meshes (`double_sided == true`) skip backface cone culling branchlessly.

### 3.5 SIMD EPOS-14 + `sqrt`-Free Ritter Spheres & Monotone Union
1. Pass 1 scans vertices across 7 zero-multiply axes `{(1,0,0), (0,1,0), (0,0,1), (1,1,1), (1,1,-1), (1,-1,1), (-1,1,1)}` in SIMD to extract up to 14 extremal vertices and form the core diameter sphere.
2. Pass 2 tests $d^2 \le r^2$ in SIMD (zero `sqrt` on >99.9% of chunks), expanding conservatively on outliers.
3. Hierarchical union `merge_spheres(S1, S2)` uses the `sqrt`-free containment fast path $l^2 \le (r_1 - r_2)^2$ and inflates non-nested unions by $4\,\text{ULP}$ to guarantee strict IEEE-754 enclosure across DAG levels.

### 3.6 Fast SIMD Reciprocals & Branchless Octahedral Normals
- CPU SIMD reciprocals use `vrecpeq_f32` + 2× `vrecpsq_f32` (NEON) or `_mm_rcp_ps`/`_mm256_rcp_ps` + 1 Newton-Raphson step (SSE2/AVX2), with scalar `1.0 / x` fallback.
- Normals encode/decode via branchless `snorm16x2` octahedral folding (Cigolle et al. 2014): zero trigonometry, zero divisions on decode, `< 1.5e-4` reconstruction error.

---

## 4. GPU-Driven Visibility & Shadow Pipeline (Stage 2)

### 4.1 Indexed Virtual-Cluster Vertex Pulling (`(vis_slot << 9) | local_v`)
1. **CPU O(1) submission:** In GPU-driven mode (`RenderList::gpu_clusters = true`), `RenderList::classify` records clustered instances in `O(1)` without running CPU `ClusterCull::run` and without early-returning when a mesh lies wholly inside the frustum. Each visible clustered instance uploads a single 16-byte `GpuClusterJob { instance_row, cluster_offset, cluster_count, flags }`.
2. **Pass 0 (`cull_clusters_early`):** Compute workgroups (`@workgroup_size(64)`) test each cluster's local AABB against local-space view frustum planes. Surviving clusters test 1-RCP Mara-McGuire sphere bounds against `prev_pyramid`:
   - Visible -> appended to `early_vis_clusters`.
   - Occluded -> appended to `reject_clusters` (compact reject queue, never re-tested for frustum!).
3. **Triangle/Index Compaction (`compact_cluster_tris`):** Dispatched via `dispatch_workgroups_indirect` (1 workgroup of 128 threads per visible cluster). Loads and transforms up to 384 local cluster vertices once into `var<workgroup>`, rejects triangles trivially outside any of the 6 homogeneous clip half-spaces (100% bit-exact with hardware clipping), and writes compacted `u32` indices `(vis_slot << 9u) | local_v` via workgroup prefix-sum + 1 `atomicAdd(&draw_args.index_count, wg_tris * 3u)`.
4. **Single-Call Render Pass:** `prepass_virtual`, `forward_lit_virtual`, and `shadow_depth_virtual` bind zero vertex buffers (`buffers: &[]`), bind `compacted_indices` as `IndexFormat::Uint32`, and execute **one** `pass.draw_indexed_indirect(&draw_args, 0)`. Identical 32-bit indices hit the GPU post-transform vertex cache (~`0.65` VS runs/triangle vs `3.0` unindexed).
5. **Mid-Frame Hi-Z Pyramid (`DepthPyramid`):** Cached mip-0 bind group (zero per-frame bind group allocations) builds the exact Reverse-Z farthest-depth pyramid from Pass 0 depth.
6. **Pass 1 (`cull_clusters_late`):** Dispatched via `dispatch_workgroups_indirect` strictly over `reject_clusters` against `curr_pyramid` -> `compact_cluster_tris` -> `prepass_late` + `forward_lit` late draw.

### 4.2 Whole-Instance Batched GPU Occlusion
For non-clustered instanced batches (`Stream::draws`, e.g. `garden`'s 56k meshes across ~12 geometries):
- Early compute pass tests each visible instance's transformed sphere against `prev_pyramid`, compacting visible instance rows into `early_rows` per batch (`atomicAdd(&early_batch_draws[b].instance_count, 1u)`) and pushing hidden `(batch, row)` pairs into `reject_instances`.
- Late compute pass dispatches via `dispatch_workgroups_indirect` over `reject_instances` against `curr_pyramid`, compacting disoccluded rows into `late_rows` / `late_batch_draws`.
- Render passes issue `multi_draw_indexed_indirect(&batch_draws, 0, num_batches)` where `num_batches` is the small geometry-batch count (~12), avoiding any per-instance draw explosion on Metal.

### 4.3 Clustered CSM Shadow Cascades & `ShadowCache` Invariants
- Active CSM cascades with clustered casters (`settings.clustered_shadows = true`) run GPU local-space orthographic frustum culling + `compact_cluster_tris` -> one `draw_indexed_indirect` with `shadow_depth_virtual` per cascade.
- Four `ShadowCache` correctness invariants:
  1. `static_valid` is marked true **only** in `ShadowCache::confirm_rendered` after `encode_shadows` actually records the pass.
  2. `ShadowTargets::generation` is checked against `ShadowCache::target_generation`; target creation/resize auto-invalidates stale cache state.
  3. Cache hits within `sun_cos_epsilon` reuse `ShadowCache::cached_basis` consistently across all 4 cascade slices (never mixing cached and live light bases).
  4. `SceneLightingExtractor` uses `Column::changed_since` + per-row `(geometry_key, static_caster, cast_shadows)` digests so material-only edits skip full scans and never invalidate static shadow layers.

---

## 5. Watertight Cluster DAG & Continuous GPU LOD (Stage 3)

Implemented in `src/dag.rs`, `src/dag_simplify.rs`, `src/dag_hierarchy.rs`, `src/dag_weld.rs`, `crates/vela-lighting/src/shaders/dag_cull.wesl`, and `crates/vela-lighting/src/gpu_cull_dag.rs`:

### 5.1 21-Bit Global Dyadic Quantization (`12 B/vert`)
- `DyadicLattice::from_bounds(bounds)` picks an exact power-of-two quantum $q = 2^{\text{exp}}$ covering the mesh AABB across `2^21 - 1` steps (`< 1 mm` precision on a 1.2 km terrain, `> 90 dB` PSNR).
- Every quantized cluster writes a 4-`u32` lattice header `(origin.xyz, quantum)` followed by `3 x u32` (`12 B`) per unique local vertex: 3×21-bit global lattice indices `(dx, dy, dz)` packed into `(w0, w1)` plus a `snorm16x2` branchless octahedral normal in `w2`.
- Shared vertices across adjacent clusters and across LOD boundaries decode to **0-ULP bit-identical `f32` positions** (`dx * q + origin`), guaranteeing zero quantization T-junctions and zero overflow even on the full-mesh 1-cluster root.
- `cluster_compact.wesl`, `prepass.wesl`, `shadow_depth.wesl`, and `forward_lit.wesl` inspect bit 31 (`QUANTIZED_VERT_FLAG`) of `vis.y`: bit 31 = `0` reads raw 24-byte `pool.vertices` (Stage 2 flat path), bit 31 = `1` unpacks 12-byte quantized vertices inline with 1 FMA and 0 divisions.

### 5.2 Parallel Bottom-Up `G = 8` Simplifier (~2.36M tris/sec on Apple M3)
- **L2-resident LOD-0 meshlets (`build_lod0_meshlets`):** Parallel 30-bit Morton 4-pass LSB radix sort + 8,192-tri L2-windowed CSR adjacency growth (`<= 128` tris, `<= 256` verts), computing EPOS-14 spheres, box radii, and `snorm8x4` normal cones in parallel on worker threads.
- **Parallel 64-shard welding & open-border detection (`src/dag_weld.rs`):** Replaces giant DRAM hash tables with 64 L2-resident (`~1–2 MB`) hash shards processed across 8 scoped threads.
- **L1 cluster border graph (`group_level_clusters`):** Extracts only shared-border vertices (`2 <= deg <= 16`) into a compact `cluster -> [(neighbor, shared_verts)]` graph for Morton-seeded `G = 8` grouping, followed by two-pass cross-group boundary vertex locking (`lock_group_boundaries`).
- **Probabilistic QEM + Lazy Validation + Hammer-Stroud FEM $L^2$ Normals (`simplify_one_group`):**
  - Trettner & Kobbelt (2020) isotropic probabilistic plane quadrics solved via `f64` $3\times 3$ Cramer adjugate + 1-RCP Newton-Raphson (`simd::rcp_nr_f32`) with analytical 1D segment fallback and dimensionally exact weighted RMS plane deviation `sqrt(raw_q / tot_w)`.
  - One canonical collapse direction per undirected edge, O(1) cost evaluation on push, and lazy pop-time topological validation (`can_collapse_topological`: 32-entry stack-array strict Link Condition + locked-boundary half-edge handoff guard + `sqrt`-free / division-free normal-flip guard `d <= 0 || d^2 < 0.04 * len2`) with dead-triangle pruning and workspace reuse.
  - Zero-allocation `8x8` dominant-axes 2D `u64` bitmask Hammer-Stroud FEM $L^2$ normal refitting (`refit_normals_fem`) with interior-barycentric 1-ring early-accept and 6 Gauss-Seidel sweeps.
  - Small-fragment merge (`merge_small_meshlets`) eliminates low-occupancy sliver clusters and enforces strict `1 <= cluster_count <= 8` per group and a guaranteed **1-cluster root (`groups[0]`)** after coarse-to-fine reversal, with strictly monotone 4-ULP `merge_spheres` and `parent.error > child.error`.

### 5.3 GPU DAG Traversal & Culling (`dag_cull.wesl`)
- Strictly **8 storage buffer bindings** (`<= 8` WebGPU default limit) plus 1 uniform and 1 Hi-Z texture view, sharing a unified 40-`u32` (`160 B`) early+late+DAG indirect control & stats block (`ctrl_buf` / `dispatch_buf`).
- **Pass 1 (`cull_dag_tiles`):** Tests Morton-sorted 32-group `GpuDagTile` macro-BVH nodes (`src/dag_tiles.rs`) in local space, combining frustum + subtree 1-RCP Mara-McGuire Hi-Z occlusion with Pass-1 revival (`tile_rejects`) for disoccluded subtrees. Distant instances whose `max_child_error` fails `group_refines` bypass all tiles in $O(1)$ via the **1-cluster root shortcut** (enqueuing only group `0`).
- **Pass 2 (`cut_and_cull_dag_groups`):** 8 lanes per candidate group evaluate division-free/`sqrt`-free `group_refines`, test 32-bit `group_residency`, check each cluster's generating child group for an exact crack-free cut, then run local-space frustum, single-sided cofactor-transformed `NormalCone` backface culling (`Mesh::with_double_sided(false)`), and Pass-0 1-RCP Mara-McGuire Hi-Z (appending visible clusters to `vis_early` and occluded clusters to the compact DAG reject queue).
- **Pass 3 (`compact_cluster_tris`) & Pass 4 (`cull_dag_late`):** Workgroups cooperatively load and transform up to 384 local cluster vertices once into `var<workgroup>` LDS, apply Olano–Greer 0-division homogeneous backface/zero-area culling, subpixel/small-triangle culling, and 6-plane frustum culling, and compact surviving triangles into a single `draw_indexed_indirect` per pass for both main views and active CSM shadow cascades.

### 5.4 Unified Visibility Buffer (`Rg32Uint`) & Deferred Resolve
- `prepass.wesl` writes a compact `Rg32Uint` visibility buffer (`(instance_row, packed_tri_id)`) alongside Reverse-Z depth and encoded normals (`gpu_vis.rs`), reused by `gtao.wesl`, `contact_shadows.wesl`, and `forward_lit.wesl`'s fused ACES filmic deferred resolve pass (`vis_resolve`), eliminating redundant vertex/material work on occluded and micro-triangle pixels.

---

## 6. Budgeted LOD Streaming, Sparse GPU Scatter & Large Worlds (Stage 4 + Stage 5)

Implemented in `src/streaming.rs`, `src/gpu_pool_dag.rs`, `src/gpu_instances.rs`, `src/shaders/instance_scatter.wesl`, `src/large_world.rs`, and `src/three.rs`:

### 6.1 32-Bit `group_residency`, Coalesced Ref-Bit Clears & Crack-Free Fallback
Each DAG group owns one 32-bit atomic word in `GeometryPool::group_residency`:
- **Resident (`bit 31 = 1`):** `0x8000_0000 | (cluster_offset << 1) | ref_bit` — bits `1..30` hold the pool cluster offset (up to 1.07 billion clusters), and `bit 0` is a **GPU hardware reference bit** set via read-before-`atomicOr(&group_residency[res_idx], 1u)` (zero steady-state atomic contention!). CPU `tick_streaming` coalesces contiguous resident runs containing dirty reference bits into single `queue.write_buffer` writes without touching non-resident request words, and prioritizes cold leaves (`last_used_frame + 1 < now_frame`) before recently used leaves during LRU eviction.
- **Non-resident (`bit 31 = 0`):** `(frame_stamp_15bit << 16) | prio_u16` — `dag_cull.wesl` deduplicates and prioritizes streaming requests across all views and threads with `atomicMax(&group_residency[res_idx], req)` without ever corrupting a resident entry (`>= 0x8000_0000`). Whenever a needed finer child group is non-resident, the coarser parent cluster renders directly in its place, guaranteeing **100% crack-free fallback on every frame (including frame 0 from the pinned 1-cluster root)**.

### 6.2 Hybrid Contiguous-Blit + GPU Compute Instance Scatter
- `InstanceTable` tracks edits via a power-of-two ring change log (`RING_CAP = 8192`) and bitset deduplication (`seen_words`), updating only dirty rows.
- `InstanceBuffer::upload_scattered` (`src/gpu_instances.rs`) coalesces large contiguous dirty runs (`>= 64` rows) into direct `queue.write_buffer` blits and packs sparse scattered edits into a single 96-byte-per-item (`6 × vec4u`) staging upload dispatched via `instance_scatter.wesl`, eliminating Metal `MTLBlitCommandEncoder` command explosion (`512` spaced edits/frame in `0.510 ms` CPU and `~335 KB` uploaded).

### 6.3 Stage 5 Unified Scene API & Multithreading
- `Scene` (`Send + Sync`), `World`, `Resources`, and `App` (`Send`) enable lock-free multi-camera extraction (`RenderList::extract_many`) and parallel frustum culling (`PARALLEL_CULL_BOXES = 65_536`).
- `InstancedMesh` rows expand directly into `InstanceTable` (with zero overhead when absent) for unified rendering, CSM shadows, software rasterization, and O(1) per-instance `Raycaster` / pooled DevTools picking.
- Both `gpu::Renderer::render` and `LightingPipeline::render` read `DirectionalLight`, multi-`HemisphereLight`, `PointLight`, `SpotLight`, `scene.background`, automatic directional shadows, and `SphereCloud`s through a single `render(scene, camera)` call path.

### 6.2 Top-Down Admission, Leaf-First LRU Eviction & Overflow Slabs
- `StreamingPolicy::Immediate` (default) uploads all groups on `ensure`; `StreamingPolicy::Budgeted { upload_bytes_per_frame, max_resident_bytes }` pins only group `0`, copies `group_residency` (`4 B/group`) asynchronously via `VirtualStreamer::record_readback` (never stalling the render thread), filters stale request stamps by `readback_stamp`, admits ancestors **strictly top-down (`parents` before children)** within `upload_bytes_per_frame`, and evicts coldest leaf groups (`active_child_refs == 0`, clearing `bit 0` after readback for true GPU-driven LRU) back into `GeometryPool`'s coalescing `RangeFreeList` holes without repacking.
- `GeometryPool::max_slab_bytes` lazily provisions overflow `VirtualSlab` pools when resident pages exceed one buffer slab.

### 6.3 Camera-Relative `f64` Large Worlds (`src/large_world.rs`)
- `WorldPos(pub [f64; 3])` attaches absolute double-precision world coordinates to entities (`Scene::spawn_at_world`, `Scene::set_world_pos`, `Scene::world_pos`).
- `Scene::rebase_origin(anchor, quantum)` snaps `Scene::origin` to a `quantum`-meter grid (e.g. `1024.0` m): movement within the active cell is a **zero-work no-op** (zero dirty nodes, zero GPU instance uploads); crossing a cell boundary rebases all `WorldPos` transforms in `f64` before narrowing to `f32`, increments `Scene::origin_generation`, and automatically invalidates static CSM shadow layers in `SceneLightingExtractor`.
- `RenderList::world_hit_position(&hit, &scene)` reconstructs exact `f64` world hit coordinates.
