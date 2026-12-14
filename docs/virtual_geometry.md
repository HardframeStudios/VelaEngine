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
- `GeometryPool` maintains coalesced range free-lists (`free_vertices`, `free_indices`, `free_clusters`, `free_cluster_verts`, `free_cluster_tris`) so `release_dead()` returns holes that subsequent `ensure()` calls reuse via first-fit before growing or repacking.
- Every storage-bound pool buffer checks `device.limits().max_buffer_size.min(device.limits().max_storage_buffer_binding_size)`.
- Compile-time assertions guarantee `size_of::<Vertex>() == 24 == VERTEX_STRIDE` and `size_of::<Instance>() == 80 == INSTANCE_STRIDE`.
- `InstanceBuffer` uses tuned upload heuristics (`MERGE_GAP = 128`, `MAX_UPLOAD_RUNS = 24`) to avoid hundreds of tiny `queue.write_buffer` calls when spaced-out meshes are edited each frame.

### 2.3 GPU Cluster Metadata Layout (`32 B` per cluster)
Uploaded once per pooled clustered geometry into `GeometryPool`:

```text
GpuClusterMeta (32 bytes, 2 x vec4, 2 clusters per 64 B cache line):
  box_center_radius: [f32; 4]  // xyz = local AABB center, w = tight sphere radius
  half_xy_f16:       u32       // pack2x16float(ceil_f16(half.x), ceil_f16(half.y))
  half_z_tris_cone:  u32       // [0..15] ceil_f16(half.z), [16..23] tri_count (1..=128), [24..31] flags/cone
  vert_offset:       u32       // offset into pool cluster_verts (u32 global pool vertex index)
  tri_offset:        u32       // offset into pool cluster_tris (packed 3 x 9-bit local indices)
```

For any cluster with `<= 128` triangles, the unique local vertex count is at most `128 * 3 = 384 < 512 = 2^9`. Every triangle packs into a single `u32`: `v0 | (v1 << 9) | (v2 << 18)`.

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

## 5. Planned Stages 3 & 4

### 5.1 Stage 3: Watertight Cluster DAG, Per-Mip 4-ary BVH & Quantized Vertices
- **Adjacency-aware meshlets:** Position-welded flat hash + SIMD 3D Morton radix sort + shared-vertex frontier growth (`<= 128` tris, `<= 256` verts) + small-fragment merge.
- **Parallel SIMD `G = 8` alternating-boundary DAG:** Two-pass boundary vertex locking (`lock_group_boundaries`), followed by `std::thread::scope` per-group parallel simplification using **Probabilistic QEM** (Trettner & Kobbelt 2020, 1-RCP NR $3\times 3$ Cramer adjugate solver, zero SVD) + **3-point Hammer-Stroud FEM $L^2$ normal refitting**, propagating strictly monotone `(parent_sphere, parent_error)` bounds for zero-crack cuts.
- **Per-LOD-level 4-ary BVH forest + low-detail 1-cluster root shortcut:** Compact 4-ary BVH nodes with `f16` floor/ceil error bounds (`MinLODError`/`MaxParentLODError`), multi-pass portable GPU traversal, and an $O(1)$ root-cluster bypass for distant small instances.
- **Quantized cluster vertex encoding:** Shared-grid fixed-point positions (1-FMA decode) + branchless `snorm16x2` octahedral normals (`8–12 B/vert`).

### 5.2 Stage 4: Streaming Arena, Residency & Camera-Relative Large Worlds
- **Chunked/paged GPU arena:** Sub-allocated page pool under `max_buffer_size.min(max_storage_buffer_binding_size)` with hole reuse and per-frame upload byte budget.
- **32-bit group residency handle:** `bit 31` resident flag; bits `0..30` hold arena offset when resident or cyclic request frame stamp when non-resident, deduplicating GPU streaming requests with `atomicMax` and guaranteeing crack-free resident parent fallback.
- **Camera-relative large-world rendering:** Subtracting camera origin in double/high-precision before packing `Instance` transforms eliminates `f32` jitter at large world coordinates.
