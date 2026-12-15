---
id: report_18f6cd2fcae9
title: "Vela audit virtual geometry @25465df: 8 findings"
project: velaengine
report_type: audit
status: active
tags: [audit, poc, virtual-geometry, dag, simplifier, gpu-cull, streaming, meshlets]
commit_sha: 25465df
created_at: "2026-12-15T20:45:22.784Z"
updated_at: "2026-12-15T20:45:22.784Z"
content_hash: "sha256:28b2b2dc68883bfcb4ea48c721672a92068c0048e5c230d7b0dbc2401db5f014"
---

# Vela audit — virtual geometry (CPU build + GPU runtime) @25465df: 8 findings

Branch `agent/audit-vgeom` @ `10694f3` (worktree on master `25465df`; audit only, nothing merged).
PoCs: `audit/vgeom/audit_vgeom.rs` (+ `common.rs`, test `audit_vgeom`, CPU build, ported from `agent/audit-vg-build`), `audit/vgeom/gpu_model.rs` (test `audit_vgeom_gpu`, exact `f32` ports of `dag_cull.glsl` + lavapipe pool test), `audit/vgeom/{clod_bench,clod_dump,meshlet_bench}.cpp` (meshoptimizer `67a14bf`, build line in `build_clod.sh`), `run_st_compare.sh`. Raw outputs: `audit/vgeom/results/*.txt`.
Run one PoC: `cargo test --release -j 6 --test audit_vgeom -- --nocapture --test-threads=1 --exact <name>`; GPU model: `cargo test --release -j 6 --test audit_vgeom_gpu -- --nocapture --test-threads=1` (G-10 test with `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json`).
Cut emulation = `dag_cull.glsl` rule (group refines ∧ generating group does not refine), `lod_scale = 935` (1080 px, 60° vfov, 1 px), crack = unmatched directed half-edge (bit-exact decoded positions) off the original open border.
Machine: i9-14900K 32 threads, shared; load average 18–63 during all timings (each timing line in the results files carries `uptime`). Timings are noisy; correctness numbers are deterministic (DAG hash identical across 1–32 CPUs).

| ID | severity | class | where | measured impact |
|---|---|---|---|---|
| VG-N1 | high | non-manifold stall → multi-group `unlock_all` (B-4 now reachable) | `dag_simplify.rs:375`, `dag_hierarchy.rs:328-331`, `dag_group_simplify.rs:850-877` | duplicated reversed faces: 0 reduction for 3–5 levels, then cut area −59 % at 64 R (garden), −26.5 % at 16 R / −84 % at 32 R (terrain 120²), 48 hole half-edges already at 0.5 R; meshoptimizer ×0.47/level on the same meshes |
| VG-N2 | medium | index into a dropped per-level array | `dag.rs:473,575`, `streaming.rs:389`, shader non-quantized branch (`prepass.glsl:95`) | `quantize_vertices: false`: 100 % of LOD≥1 clusters decode outside their own box, max offset 0.78–0.98 × mesh extent |
| VG-N3 | medium | duplicate resident LOD-0 copy | `gpu_pool.rs:543-581` (`write`), `:686-690` (`repack`) | terrain 1500: base pool copy 103.1 MiB next to a 96.3 MiB DAG payload (×2.07 GPU bytes); resident under `Budgeted` regardless of budget |
| VG-N4 | medium | heightfield / open-border simplification quality | `dag_group_simplify.rs` border planes + open→open collapses | Hausdorff at equal triangles vs meshoptimizer: garden ground 1.3× (902 tris) and 3.7× (352 tris), terrain 64² 3.9× (445 tris), worst sample on the open border; sphere 0.85× / 0.41× (better) |
| VG-N5 | medium | LOD-0 meshlet fill and bounds | `dag_meshlets.rs:396` `build_lod0_meshlets` | terrain 1500: 41 686 meshlets vs 35 157 (meshopt, +18.6 %), 107.9 vs 128.0 tris/meshlet, 16.6 % vs 0 % under 64 tris, sphere/disk radius 2.15 vs 1.39 |
| VG-N6 | low | LOD budget overshoot in the fade band | `dag_cull.glsl:187-212` `group_rank`, `view_lod.rs:13` | coarse level drawn up to (1+2w) px: 1.142 px at default w = 0.1, 1.893 px at w = 0.5 (budget 1 px) |
| B-5 (still) | medium | DAG reduction stall | `dag_partition.rs:122-365` | terrain 1500 ×0.464…×0.634 per level from L3, 93 % stuck groups at L8; L8 holds 5.9× the triangles of ×0.38 from L3 (prior 8.6×) |
| B-13 (still) | low | error under-estimate | `dag_simplify.rs:322` | terrain 300 H/claim median 1.18, p90 1.52, max 2.41; flat sphere max 1.79 |

Prior items re-verified below (B-* = `report_39b74118599f` VG-1..15, G-* = `report_132faccc5de5` VG-1..10). F1/G-7 (`card_bde2a3b72437`) and G-8 moved to the shadows agent (coordinator note `m_93fce8f0267d`) — not re-verified here.

---

## 1. Prior findings at 25465df

| prior | verdict | proof at HEAD |
|---|---|---|
| B-1 normal-seam cracks | **fixed** | `b_cut_cracks`: hard-edged box and flat-shaded outcrop 0 crack half-edges in 44/44 cuts; `m_level_uniform_cracks` 0 on every level; Hausdorff/claim box max 0.03 (prior 1340), flat outcrop max 1.11 (prior 117) — coupled seam wedges in `dag_group_simplify.rs` |
| B-2 root border erosion | **fixed** | garden ground L0 145.9950 → L5 146.0128 m² (prior −17.4 %), 0 cracks; terrain 1500 root area −3.56 % with H 40.5 m vs claimed 732 m (prior −10.15 %, 39–51× over claim); open flags kept under `unlock_all` (`dag_group_simplify.rs` "Always preserve open outer-perimeter flags") |
| B-3 parents[4] truncation | **fixed** | `parents: [u32; 16]`; terrain 1500 max distinct parents 6, missing parent links 0 on 10 meshes (`a_dag_invariants`, `j_terrain1500_root`). Truncation at 16 is still silent (`dag_hierarchy.rs:543` `pc < 16`) — latent, no mesh exceeds 6 |
| B-4 `unlock_all` multi-group fallback | **still present, now reachable** → VG-N1 | `r_last_resort_unlock_all`: the shipped last-resort call on real L0 levels gives 115 / 4 433 / 90 crack half-edges and −41 / −46 / −49 % area (garden / terrain 300 / sphere) vs 0 cracks for the locked control; duplicated faces reach it (`s_duplicated_faces`) |
| B-5 reduction stall | **still present, reduced** | terrain 1500 per level ×0.379 ×0.381 ×0.401 ×0.464 ×0.524 ×0.556 ×0.591 ×0.582 ×0.634 ×0.558 ×0.518; stuck groups L4 87/145, L8 14/15; locked vertices 56 % at L6 (terrain 1000, `o_stuck_vs_scale`); meshoptimizer ×0.50 at all 17 levels |
| B-6 component deletion | **changed** | deletion is now an explicit prune priced by feature size `min(0.5·√area, rad)` (`dag_group_simplify.rs:244`); cards 64²: area −62 %/level as before (3317.8 → 1258.0 → 477.1 → 181.0 → 90.7), H(members→outputs)/claim median 10.4, max 18.9. The doc comment (`:90`) and `tests/dag.rs` call it a "conservative Hausdorff upper bound to the nearest surviving component"; the code prices feature size (claim 0.45 m for a 0.9 m card, circumradius 0.636 m = 1.41× the claim). Coverage loss of foliage is not priced |
| B-7 fold-overs | **still present, reduced** | `k_folds_per_level` terrain 1500 inverted tris L1 236 (0.014 %), L3 657 (prior 854), L7 217 (1.04 %), L10 75 (1.75 %, prior 2.0 %), L12 27 (2.6 %, prior 3.5 %); terrain 300: 2–4 duplicate half-edges per uniform level L3–L9, 8/44 cuts; pair = vertical (n = ±z) triangles from groups 31/36 on one locked edge (`i_duplicate_edges`) |
| B-8 per-core throughput | **still present** | `run_st_compare.sh` core 7, two rounds: Vela 0.22–0.47 Mtri/s vs meshoptimizer clusterlod 0.58–0.97 Mtri/s (Vela/meshopt time 1.41–2.60×; load 25–63) |
| B-9 8-thread cap | **fixed** | `workers = cpu_count()` (`dag_hierarchy.rs:248`); L0 simplify 916 ms at 8 workers → 573 ms at 32 (×1.60), per-group outputs identical (`n_perf_phases`) |
| B-10 single-threaded grouping/locking | **still present, larger share** | L0 terrain 1500: `group_level_clusters` median 369 ms (p10 214, p90 554), `lock_group_boundaries` 122 ms, both single-threaded, vs 573 ms for the 32-worker simplify of the same level (41 % of the L0 phases); allocations 6 986 + 2 reallocs (prior 49 514 + 47 249) |
| B-11 static partition | **fixed** | atomic `fetch_add` cursor in `simplify_level_groups` (`dag_hierarchy.rs:136`) and in the pack step |
| B-12 core-count nondeterminism | **fixed** | `h_determinism`: terrain 1500 hash `8693d3f6c1343211`, terrain 512 `1a59da12e1aa3f82`, identical under taskset 1/2/4/16/32 CPUs |
| B-13 error under-estimate | **still present** | `c_error_honesty` terrain 300: H(m→o)/claim median 1.18, p90 1.52; H(o→m) max 2.41, 3 groups > 2×; garden 1.14–1.31 median, sphere max 1.48, flat sphere max 1.79 |
| B-14 absolute epsilons | **fixed** | `d_scale_invariance` s ∈ {1e-4 … 1000}: tris/level within ±2, error/s 4.437e-2 constant, cut tris at 0.5/2/8 R identical |
| B-15 allocation churn | **improved** | 4.5 M tris: 420 076 allocs + 20 035 reallocs (prior 867 213 + 162 539), 2 245 MiB requested = 499 B/tri (prior 627) |
| G-1 cone without +radius | **fixed** | `g1_g2_cone_perspective`: 0 culls with a front-facing triangle in 201 984 (terrain) + 33 408 (sphere) tests per transform; shader now `dot(adj_v, axis) − r·det` (`dag_cull.glsl:260`) |
| G-2 non-uniform scale | **fixed** | test done in instance-local space through the adjugate; 0 wrong for scale (4,1,1), (1,0.1,1) and shear+rotation |
| G-3 stamp wrap | **fixed** | demand is a separate plane, copied and `clear_buffer`ed after every readback (`streaming.rs:327`); request words carry no stamp |
| G-4 scatter padding | **still present** | `GpuScatterItem` 96 B (`gpu_instances.rs:34` compile-time assert); not re-measured |
| G-5 job re-upload | **fixed** | FNV digest + length skip (`gpu_cull_dag.rs:245-255`) |
| G-6 ortho direction | **fixed** | `lighting.rs:370` passes `−parallel()` (into the scene); `g6_cone_ortho` 0 wrong in 4 transforms |
| G-9 span timer | **fixed** | each pass carries its own `compute_writes(SLOT_*)` (`gpu_passes_cull.rs:86,122,140,178,202,216`) |
| G-10 pool overrun | **fixed** | `g10_pool_repack_mixed_flat_and_dag` on lavapipe: after a DAG upload (len 23, cap 256) a 242-cluster flat upload grows the pool to 512, no overrun; `repack` adds the DAG share (`gpu_pool.rs:691-707`) |
| G-7 / F1, G-8 | moved | owned by the shadows agent |

---

## 2. New findings

### VG-N1. Duplicated reversed faces never simplify, then fall into the multi-group `unlock_all` last resort: holes from 0.5 R · high · class: non-manifold stall → constraint dropped in fallback (B-4)
Where: `src/dag_simplify.rs:375` (`if shared_tris >= 2 { return false; }` in `can_collapse_topological_scaled`), `src/dag_hierarchy.rs:328-331` (last resort `simplify_level_groups(&groups_idx, &inp_shifted, true, Some(deep_target))` with several groups), `src/dag_group_simplify.rs:850-877` (`unlock_all` triangle-drop loop).
Mechanism: a sheet stored twice (original + reversed winding) has 4 triangles on every canonical edge; the link-condition counter rejects every collapse. `prune_disconnected_components` sees one locked component. The level does not reduce, the fallback chain (agg target, repartition, deep target) fails, and the last resort drops group locks (cross-group cracks) and deletes the smallest triangles until each group fits `deep_target = 32`.
PoC: `s_duplicated_faces`, `r_last_resort_unlock_all` @ `10694f3`; meshoptimizer comparison `clod_bench` on the dumped meshes (`results/s_duplicated_meshopt.txt`).
Result:
- tris per level, garden ground ×2 (12 544): L0–L2 12 544 each, L3 239. Terrain 120² ×2 (57 600): L0–L4 57 600 each, L5 1 065. Sphere ×2 (5 952): L0–L1 5 952, L2 110. Levels that do not reduce are stored again (garden 2 extra full copies, terrain 4).
- shader cuts (area vs leaf level, hole half-edges): garden 0.5 R–16 R −0.4 %, 48 holes; 32 R −7.4 %, 215; 64 R −59.4 %, 688. Terrain 16 R −26.5 %, 1 166; 32 R −84.1 %, 722. Sphere 64 R −10.8 %, 65; 128 R −71.5 %, 103. At 64 R the object is ~29 px across (1080p, 60°).
- meshoptimizer clusterlod, same files: 12 544 → 5 864 → 2 722 …; 57 600 → 27 510 → 13 172 …; 5 952 → 2 792 → 1 340 … (×0.47/level).
- `r_last_resort_unlock_all` (the exact shipped call on real L0 levels): locked control 0 cracks; `unlock_all` 115 / 4 433 / 90 crack half-edges, area −40.8 / −45.8 / −49.3 %.
Fix sketch: (1) at group setup, pair triangles with the same canonical vertex set and opposite winding; simplify one sheet and emit the mirrored twin (or treat each sheet as a separate wedge layer so the link condition sees 2 faces per edge). (2) Never call `unlock_all` on a multi-group level: when a level cannot reduce, end the hierarchy there (pin its clusters under the root) instead of unlocking.
Siblings: final single-group merge `unlock_all` (`dag_hierarchy.rs:265-289`) — single group, no cross-group cracks, area drop priced as `0.6·diam` → cleared (terrain 1500 root −3.56 %, claim 732 m ≫ H 40.5 m); intermediate halving fallback (single group) → cleared; non-manifold T-junction meshes (3 faces/edge) → same counter, not tested.

### VG-N2. `quantize_vertices: false` decodes every LOD ≥ 1 cluster from the wrong vertex array · medium · class: index into a dropped per-level array
Where: `src/dag.rs:473` (`pack_dag_cluster_from_meshlet`) and `:575` (`pack_dag_cluster_data`): unquantized clusters store `gi`; for LOD ≥ 1 `gi` indexes `level_verts` of `build_cluster_dag`, which is dropped. Consumers: `ClusterDag::decode_cluster_vertices(ci, source_vertices)` (LOD-0 array), GPU `upload_dag_group` writes `dag.vert_words` raw (`src/streaming.rs:389`) and the non-quantized shader branch reads `v_cluster_verts[..] * 6` into the pool vertex buffer (`prepass.glsl:95`; same in `forward_lit.glsl`, `shadow_depth.glsl`, `cluster_compact.glsl`) without `base_vertex` (the flat path adds `bv`, `gpu_pool.rs`).
PoC: `q_unquantized_dag_decode` (same mesh built with and without quantization).
Result: garden ground L1–L4: 23/23, 9/9, 3/4, 1/2 clusters decode outside their own bounding box; max |p_unquantized − p_quantized| = 0.87–0.98 × extent. Terrain 120²: L1–L6 102/102, 39/39, 16/16, 6/6, 2/3, 1/2 outside; 0.78–0.93 × extent. LOD 0: 0 outside, 3e-7 × extent.
Exposure: public `Geometry::virtualized_with`; the default config quantizes.
Fix sketch: reject (or force) `quantize_vertices = false` above LOD 0, or store full vertices for simplified levels; add `base_vertex` to LOD-0 index words on upload.

### VG-N3. Every virtualized mesh also keeps its full LOD-0 vertex + index buffers in the base pool · medium · class: duplicate resident data
Where: `src/gpu_pool.rs:543-581` (`write` uploads `g.vertices()` and `g.indices()` for every geometry, DAG ones included) and `:686-690` (`repack` reserves them). On the GPU-cull path a DAG mesh is drawn from the cluster pool; by code reading, the base copy is read only by the whole-mesh draw paths (`use_clusters = false`, `RenderList::gpu_clusters == false` CPU fallback `view.rs:805`) and by the broken non-quantized branch (VG-N2).
PoC: `t_memory_and_packing_bound`.
Result: terrain 1500: base copy 103.07 MiB (2.25 M × 24 B + 13.5 M × 4 B); DAG payload 96.29 MiB (meta 3.17, vertex words 64.96, triangles 28.16). Total resident ×2.07 of the payload. Under `StreamingPolicy::Budgeted` the 103 MiB stay resident whatever `max_resident_bytes` is. Garden ground 0.15 vs 0.13 MiB.
Fix sketch: skip the base upload for `clusters.dag.is_some()` when GPU culling is available; upload it lazily the first time a fallback path asks for the slot.

### VG-N4. On open-bordered heightfields the DAG levels have 1.3–3.9× the Hausdorff error of meshoptimizer at the same triangle count · medium · class: simplification quality (border)
Where: open-border handling in `src/dag_group_simplify.rs` (border planes `bw = 6·elen² + q²`, open→open collapses) and the group error path.
PoC: `v_quality_vs_meshopt` (+ `clod_dump`), `v2_where_is_the_error`. Two-sided sampled Hausdorff (vertices, centroids, edge midpoints) of each level-uniform set to the original, / bounding radius R.
Result (Vela level → meshopt log-log interpolated between its two neighbouring levels at the same tris):
- garden ground: L2 902 tris 1.29e-3 R vs ~9.7e-4 R (1.3×); L3 352 tris 6.02e-3 R vs ~1.6e-3 R (3.7×).
- terrain 64²: L3 445 tris 1.02e-1 R vs ~2.6e-2 R (3.9×); L5 127 tris 1.02e-1 R vs 7.39e-2 R at 126 (1.4×); area L5 −11.5 % (meshopt −10.6 % at 126).
- outcrop: L2 457 tris 3.17e-2 vs ~2.2e-2 (1.4×); L4 127 tris 4.08e-2 vs ~5.3e-2 (0.77×).
- sphere (closed): L2 426 tris 1.52e-2 vs ~1.8e-2 (0.85×); L4 128 tris 2.30e-2 vs ~5.6e-2 (0.41×) — optimal-position QEM beats vertex-subset collapse on closed surfaces.
- terrain 64² worst samples are on the xz border (L2 26.1 m, L3 116.1 m at 0.0 m from the border); 2 open edges 50 m inside the original border at L3–L4; claimed errors 25.7 / 128.3 m cover them (honest, low quality).
Fix sketch: lock or heavily weight open-border vertices until the interior is exhausted, and price border slides with the border-plane distance in `world_err`.

### VG-N5. LOD-0 meshlets are 16 % under-filled and their spheres 55 % looser than meshoptimizer's · medium · class: meshlet quality
Where: `src/dag_meshlets.rs:396` `build_lod0_meshlets` (Morton-slice frontier growth, ≤ 128 tris / ≤ 256 verts).
PoC: `w_meshlet_quality` vs `meshlet_bench.cpp` (`meshopt_buildMeshlets(…, 256, 128, 0.25)` and `meshopt_buildMeshletsSpatial(…, 256, 32, 128, 0)`), single core.
Result:

| mesh | builder | meshlets | tris/meshlet | verts/tri | < 64 tris | sphere r / disk r | ms |
|---|---|---:|---:|---:|---:|---:|---:|
| terrain 1500 | Vela | 41 686 | 107.9 | 0.687 | 16.6 % | 2.146 | 1 618 |
| terrain 1500 | meshopt buildMeshlets | 35 157 | 128.0 | 0.647 | 0 % | 1.389 | 2 327 |
| terrain 1500 | meshopt Spatial | 50 422 | 89.2 | 0.671 | 5.8 % | 1.469 | 1 970 |
| garden ground | Vela | 62 | 101.2 | 0.669 | 21.0 % | 2.034 | 2.3 |
| garden ground | meshopt buildMeshlets | 49 | 128.0 | 0.651 | 0 % | 1.547 | 3.3 |
| sphere | Vela | 28 | 106.3 | 0.689 | 17.9 % | 1.931 | 1.1 |
| sphere | meshopt buildMeshlets | 24 | 124.0 | 0.697 | 4.2 % | 1.401 | 0.8 |

Impact: +18.6 % clusters at LOD 0 (cull threads, 48 B meta, vis entries); compaction workgroups of 128 lanes run at 84 % lane use; looser spheres reduce frustum/Hi-Z rejection. Vela's builder is 1.44× faster than `buildMeshlets`.
Fix sketch: fill pass that merges small tail meshlets with spatial neighbours (`merge_small_meshlets` already exists for coarse levels), or adopt the meshopt scoring (shared-vertex + sphere-growth weight).

### VG-N6. The LOD crossfade keeps the coarse level visible up to (1 + 2w) px of projected error · low · class: LOD budget overshoot in the fade band
Where: `crates/vela-lighting/src/shaders/dag_cull.glsl:187-212` (`group_rank`: rank 0 until `group_refines(error)`, full only after `group_refines(error / (1 + 2w))`), `src/view_lod.rs:13` (`DEFAULT_FADE = 0.1`).
PoC: `n1_crossfade_rank_monotone` (exact `f32` port of `group_rank`).
Result: rank partition is consistent (0 inversions over 88 400 + 14 800 parent edges × 4 transforms × 2 widths); the coarse output stays on part of the pixels up to 1.142 px at w = 0.1 and 1.893 px at w = 0.5 for a 1 px budget.
Fix sketch: fade on the coarse side (`[error·(1−2w)… error]`) and widen the root-shortcut / tile-prune tests by the same factor, or scale `lod_scale` by `1 + 2w` so the budget holds at the band end.

---

## 3. Improvements towards SOTA (measured bounds)

| # | change | measured / bounded gain | proof |
|---|---|---|---|
| I-1 | Lossless re-pack of cluster payload: per-cluster integer offsets on the same lattice (44.8 bits/vert vs 64), oct 2×12-bit normals (max 0.063°, mean 0.014°), 3 × 8-bit local indices (≤ 256 verts), one lattice header per asset instead of 16 B per cluster | terrain 1500 payload 96.29 → 70.07 MiB (−27.2 %); garden −19.7 %. Crack-freeness kept (same integers) | `t_memory_and_packing_bound` |
| I-2 | Drop the base LOD-0 copy for DAG meshes on the GPU-cull path (VG-N3) | −103.07 MiB on terrain 1500 (−52 % of its resident bytes) | `t_memory_and_packing_bound` |
| I-3 | Software rasterizer for micro-triangles | upper bound on eligible work: 49.8 % (first person) / 68.1 % (aerial) of on-screen triangles < 4 px² (one 2×2 quad), 20.4 / 36.3 % < 1 px², median 4.04 / 1.85 px² | `z_screen_triangle_sizes` (terrain 1500 cuts, 1080p, 1 px) |
| I-4 | meshopt-quality LOD-0 meshlets (VG-N5) | −15.7 % clusters (41 686 → 35 157), lane use 84 → 100 % | `w_meshlet_quality` |
| I-5 | Duplicate-sheet aware simplification (VG-N1) | ×0.47/level reduction (meshopt) instead of ×1.0 for 3–5 levels; removes 2–4 stored full copies | `s_duplicated_faces` |

---

## Checked, no issue
- DAG invariants on 10 meshes (`a_dag_invariants`): parent.error > child.error 0 violations; parent sphere ⊇ child 0; root sphere excess 0; tiles ⊇ groups, tile error ≥ group error; decoded vertices inside cluster sphere / box / group sphere 0 outside; parent links complete.
- Watertight cuts: 0 crack half-edges in 440 cuts (10 meshes × 44) and on every level-uniform set (`b_cut_cracks`, `m_level_uniform_cracks`), except the B-7 duplicate pair on terrain 300.
- Cut upper bound (`upper_bound_cut` / `upper_bound_band`) with the `gpu.rs` min/max error derivation: 0 of 900 views above the bound (hard and crossfade cut); slack bound/actual tris median 1.00–1.52, p90 1.60–2.59 (`x_cut_upper_bound`).
- Crossfade rank monotone generating → storage group in `f32`: 0 inversions (`n1_crossfade_rank_monotone`); `lod_visible` partitions `[low, high)` with one stationary seed per instance (`common.glsl`).
- Cone test in local space with `+ radius·det` and adjugate: exact under affine maps with det > 0; mirrored instances (det ≤ 1e-12) skip culling.
- Packing limits: max 128 tris, max 256 verts, 0 clusters over limits on 12 meshes incl. duplicated faces and cards (`y_cluster_limits`).
- Lattice idempotence 0/200 000 at 4 offsets (`g_lattice_idempotence`); sharded weld / open-border / radix sort = serial (`p_parallel_parity`).
- Streaming: full parent lists → `verify_top_down_invariant` exact; eviction protects the admitted group's parents; admission age fade monotone parent ≥ child (children admitted later).
- Repo tests `cargo test --release --test dag --test clusters`: 6 + 4 pass at HEAD.

## Rejected hypotheses
- The `× 1.02` per-level error inflation (`dag_hierarchy.rs:369`) costs triangles: rebuilding errors with factor 1.0 (still strictly monotone via `err_floor`) changes 14-view cut totals by −0.1 % (terrain 300), −0.3 % (terrain 1500), 0 % (garden); max inflation 1.105× (`u_error_inflation`).
- Unquantized defect reaches the default path: default `DagBuildConfig` quantizes; LOD 0 unquantized decodes within 3e-7 × extent.
- Parent truncation at 16: max distinct parents 6 (terrain 1500).
- Terrain-64 level-3 error is dishonest: worst sample 116 m, claimed 128 m.

## Open (not measured)
- GPU timings of the new crossfade / Hi-Z two-phase on the shared RTX 4060 Ti (not run; GPU shared and the CPU model covers correctness).
- Attributes beyond position + normal (UV, tangent, colour) are not carried by DAG clusters; the lit shaders sample none today, so no visible effect yet.
- Whether any shipped asset uses duplicated reversed faces (garden foliage uses cards; `bedrock.rs` keeps them out of the DAG).
