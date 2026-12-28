# Vela Benchmark Results (2026-12-28 · `ae353fc`)

| Field | Value |
| --- | --- |
| Date | `2026-12-28` |
| Commit | `ae353fc` (`ae353fc79afcd66c8630ff14ff84fb92c1f2a24f5e177070de94bba9b81a99db`) |
| GPU / Backend | AMD Radeon Graphics (RADV RENOIR) (Vulkan) |
| CPU / OS | AMD Ryzen 7 5800U with Radeon Graphics (16 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.504 | 24.530 | 24.963 | -- | -- | -- | -- | -- | -- | 21.50 | -- | 21.65 | 40.2 |
| 1: CSM Uncached | 5.421 | 42.421 | 43.407 | 5.38 | -- | -- | -- | -- | -- | 29.56 | -- | 35.05 | 23.4 |
| 1+2: CSM + Shadow Cache | 2.056 | 36.437 | 36.942 | 0.75 | -- | -- | -- | -- | -- | 31.91 | -- | 32.71 | 27.2 |
| 1-3: + HDR + Prepass Split | 1.672 | 16.561 | 17.272 | 0.75 | 8.51 | -- | -- | -- | -- | 2.56 | 0.50 | 13.40 | 59.3 |
| 1-5: + GTAO/Bent + Contact | 1.728 | 18.993 | 19.561 | 0.74 | 8.59 | -- | 1.27 | 0.49 | -- | 2.72 | 0.50 | 15.45 | 51.6 |
| 1-6: All enabled stages | 1.615 | 18.568 | 18.999 | 0.74 | 8.43 | -- | 1.27 | 0.49 | -- | 2.72 | 0.50 | 15.30 | 52.9 |
| Sunset: + Haze + Shafts | 1.906 | 23.569 | 24.253 | 0.74 | 8.48 | -- | 1.27 | 0.49 | 1.94 | 5.03 | 0.51 | 19.64 | 41.8 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 143792 | 1.796 | 23.847 | 24.277 | 0.74 | 9.78 | -- | 1.94 | 4.99 | 20.37 | 41.3 | -- |
| ab: no retained table | 7792480 | 6.642 | 29.325 | 30.065 | 0.74 | 9.74 | -- | 1.95 | 4.97 | 20.43 | 33.7 | -- |
| ab: 512 mesh edits/frame | 302128 | 2.339 | 24.723 | 25.276 | 0.75 | 9.70 | -- | 1.96 | 4.99 | 20.31 | 39.9 | -- |
| ab: clusters | 143792 | 1.934 | 23.751 | 24.177 | 0.75 | 9.19 | 0.14 | 1.94 | 4.98 | 19.94 | 41.6 | -- |
| ab: clusters + occlusion | 143792 | 1.869 | 23.303 | 24.233 | 0.74 | 8.52 | 0.49 | 1.91 | 4.95 | 19.54 | 42.2 | 4259/15703 |

### Garden CPU & SIMD Micro-benchmarks (97406 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.638 ms | 0.084 ms | 7.56x |
| `simd::cull_boxes_slabs` (4x) | 1.423 ms | 0.170 ms | 8.37x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 2.384 ms | 0.088 ms | -- |
| `pack_uv_phases_unorm16x2` (65,537 pairs) | 0.590 ms | 0.021 ms | 27.47x |
| `InstancedMesh` rebuild (65,537 colored) | -- | 0.451 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.342 ms | 1.349 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 6.87 ns/op | -- |

### Local light extraction

| Fixture | Lights | Visible | CPU p50 (µs) |
| --- | ---: | ---: | ---: |
| Local | 4096 | 2170 | 52.970 |
| Point | 4096 | 2170 | 47.740 |
| Spot | 4096 | 2170 | 73.870 |
| Area | 4096 | 2239 | 212.792 |
| AreaTransformed | 4096 | 2266 | 227.069 |
| Mixed | 4096 | 2189 | 98.537 |
| AllCulled | 4096 | 0 | 32.041 |
| AllVisible | 4096 | 4096 | 59.563 |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 1388.8 | 3.97x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 5518.5 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 5299.7 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 92093.7 | Naga IR + binding/layout check |

| Pipeline (97406 meshes, 12825 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 20215 | 3.725 | 107.358 | 108.246 | 9.17 | 9.3 |
| shader: runtime GLSL #450 | 5518.5 | 16550 | 3.745 | 106.411 | 106.898 | 8.35 | 9.4 |
| shader: runtime TSL NodeMaterial | 1388.8 | 7820 | 3.772 | 107.641 | 108.734 | 9.65 | 9.2 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 42.34 dB**, mean channel diff **0.8546 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **2506 ms** (8118 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.180 | 22.107 | 27.928 | 5.18 | 8.74 | -- | 4.24 | 20.32 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.188 | 22.234 | 27.731 | 5.20 | 8.74 | -- | 4.22 | 20.32 |
| clusters | 4500000 | 0/35157 | 0 | -- | 0.194 | 11.367 | 12.306 | 0.36 | 2.79 | 0.37 | 4.04 | 9.63 |
| clusters + occlusion | 4500000 | 0/35157 | 0 | 477/2154 (e1666 l33) | 0.115 | 10.802 | 12.115 | 0.35 | 2.46 | 0.58 | 4.05 | 9.50 |

### Terrain bounds per 128 triangles (CPU p50)

| EPOS-14 scan (ns) | Bounding sphere (ns) | Normal cone (ns) | Packed cone (ns) |
| ---: | ---: | ---: | ---: |
| 826.9 | 2582.8 | 3566.8 | 1640.3 |

Spatial partition (8192 triangles, 128 per leaf): 194.1 µs CPU p50.

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.045 | 0.024 | 1.87x | 0.026 |
| 62500 | 0.082 | 0.056 | 1.47x | 0.054 |
| 140625 | 0.363 | 0.136 | 2.67x | 0.069 |

## Terrain Clusters (No Shadows / Main View) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **2559 ms** (8118 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.132 | 16.867 | 17.583 | 0.27 | 8.71 | -- | 4.14 | 15.25 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.176 | 16.872 | 17.540 | 0.27 | 8.69 | -- | 4.15 | 15.24 |
| clusters | 4500000 | 0/35157 | 0 | -- | 0.095 | 10.181 | 10.554 | 0.24 | 2.80 | 0.37 | 3.85 | 9.21 |
| clusters + occlusion | 4500000 | 0/35157 | 0 | 477/2154 (e1666 l33) | 0.090 | 10.188 | 10.497 | 0.23 | 2.50 | 0.58 | 3.83 | 9.13 |

### Terrain bounds per 128 triangles (CPU p50)

| EPOS-14 scan (ns) | Bounding sphere (ns) | Normal cone (ns) | Packed cone (ns) |
| ---: | ---: | ---: | ---: |
| 847.1 | 1971.1 | 3478.6 | 1667.2 |

Spatial partition (8192 triangles, 128 per leaf): 307.0 µs CPU p50.

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.046 | 0.028 | 1.65x | 0.030 |
| 62500 | 0.197 | 0.084 | 2.34x | 0.046 |
| 140625 | 0.212 | 0.095 | 2.24x | 0.060 |

## `garden`

| Field | Value |
| --- | ---: |
| `garden.ab_features[0].cluster_ranges` | `0` |
| `garden.ab_features[0].clusters_total` | `0` |
| `garden.ab_features[0].clusters_visible` | `0` |
| `garden.ab_features[0].cpu_ms_p95` | `2.125` |
| `garden.ab_features[0].fading_meshes` | `1908` |
| `garden.ab_features[0].features.camera_move` | `false` |
| `garden.ab_features[0].features.clustered_shadows` | `true` |
| `garden.ab_features[0].features.clusters` | `false` |
| `garden.ab_features[0].features.edge_aa` | `true` |
| `garden.ab_features[0].features.edit_meshes` | `0` |
| `garden.ab_features[0].features.frozen` | `false` |
| `garden.ab_features[0].features.occlusion` | `false` |
| `garden.ab_features[0].features.receiver_culling` | `true` |
| `garden.ab_features[0].features.retained_table` | `true` |
| `garden.ab_features[0].frames` | `32` |
| `garden.ab_features[0].geometry.batch_build_us_p50` | `null` |
| `garden.ab_features[0].geometry.evicted_groups` | `0` |
| `garden.ab_features[0].geometry.gpu_ms_p50` | `9.779` |
| `garden.ab_features[0].geometry.gpu_ms_p95` | `10.066` |
| `garden.ab_features[0].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[0].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[0].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[0].geometry.streamed_bytes` | `0` |
| `garden.ab_features[0].gpu_ms_p50.contact` | `0.489` |
| `garden.ab_features[0].gpu_ms_p50.gtao` | `1.277` |
| `garden.ab_features[0].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[0].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[0].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[0].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[0].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[0].gpu_ms_p50.tonemap` | `0.516` |
| `garden.ab_features[0].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[0].movable_shadow_instances` | `339` |
| `garden.ab_features[0].movable_updates[0]` | `32` |
| `garden.ab_features[0].movable_updates[1]` | `32` |
| `garden.ab_features[0].movable_updates[2]` | `16` |
| `garden.ab_features[0].movable_updates[3]` | `16` |
| `garden.ab_features[0].occlusion_stats.candidates` | `0` |
| `garden.ab_features[0].occlusion_stats.early_drawn` | `0` |
| `garden.ab_features[0].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[0].occlusion_stats.skipped` | `0` |
| `garden.ab_features[0].shadow_ms_mean` | `0.682` |
| `garden.ab_features[0].shadow_ms_p95` | `0.807` |
| `garden.ab_features[0].stages_mask` | `767` |
| `garden.ab_features[0].static_rebuilds[0]` | `0` |
| `garden.ab_features[0].static_rebuilds[1]` | `0` |
| `garden.ab_features[0].static_rebuilds[2]` | `0` |
| `garden.ab_features[0].static_rebuilds[3]` | `0` |
| `garden.ab_features[0].total_meshes` | `97406` |
| `garden.ab_features[0].triangles` | `2381092` |
| `garden.ab_features[0].updated_movable_layers` | `3` |
| `garden.ab_features[0].visible_meshes` | `12825` |
| `garden.ab_features[0].warmup` | `30` |
| `garden.ab_features[1].cluster_ranges` | `0` |
| `garden.ab_features[1].clusters_total` | `0` |
| `garden.ab_features[1].clusters_visible` | `0` |
| `garden.ab_features[1].cpu_ms_p95` | `7.298` |
| `garden.ab_features[1].fading_meshes` | `1908` |
| `garden.ab_features[1].features.camera_move` | `false` |
| `garden.ab_features[1].features.clustered_shadows` | `true` |
| `garden.ab_features[1].features.clusters` | `false` |
| `garden.ab_features[1].features.edge_aa` | `true` |
| `garden.ab_features[1].features.edit_meshes` | `0` |
| `garden.ab_features[1].features.frozen` | `false` |
| `garden.ab_features[1].features.occlusion` | `false` |
| `garden.ab_features[1].features.receiver_culling` | `true` |
| `garden.ab_features[1].features.retained_table` | `false` |
| `garden.ab_features[1].frames` | `32` |
| `garden.ab_features[1].geometry.batch_build_us_p50` | `null` |
| `garden.ab_features[1].geometry.evicted_groups` | `0` |
| `garden.ab_features[1].geometry.gpu_ms_p50` | `9.745` |
| `garden.ab_features[1].geometry.gpu_ms_p95` | `10.245` |
| `garden.ab_features[1].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[1].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[1].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[1].geometry.streamed_bytes` | `0` |
| `garden.ab_features[1].gpu_ms_p50.contact` | `0.486` |
| `garden.ab_features[1].gpu_ms_p50.gtao` | `1.269` |
| `garden.ab_features[1].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[1].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[1].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[1].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[1].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[1].gpu_ms_p50.tonemap` | `0.515` |
| `garden.ab_features[1].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[1].movable_shadow_instances` | `339` |
| `garden.ab_features[1].movable_updates[0]` | `32` |
| `garden.ab_features[1].movable_updates[1]` | `32` |
| `garden.ab_features[1].movable_updates[2]` | `16` |
| `garden.ab_features[1].movable_updates[3]` | `16` |
| `garden.ab_features[1].occlusion_stats.candidates` | `0` |
| `garden.ab_features[1].occlusion_stats.early_drawn` | `0` |
| `garden.ab_features[1].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[1].occlusion_stats.skipped` | `0` |
| `garden.ab_features[1].shadow_ms_mean` | `0.678` |
| `garden.ab_features[1].shadow_ms_p95` | `0.844` |
| `garden.ab_features[1].stages_mask` | `767` |
| `garden.ab_features[1].static_rebuilds[0]` | `0` |
| `garden.ab_features[1].static_rebuilds[1]` | `0` |
| `garden.ab_features[1].static_rebuilds[2]` | `0` |
| `garden.ab_features[1].static_rebuilds[3]` | `0` |
| `garden.ab_features[1].total_meshes` | `97406` |
| `garden.ab_features[1].triangles` | `2381092` |
| `garden.ab_features[1].updated_movable_layers` | `3` |
| `garden.ab_features[1].visible_meshes` | `12825` |
| `garden.ab_features[1].warmup` | `30` |
| `garden.ab_features[2].cluster_ranges` | `0` |
| `garden.ab_features[2].clusters_total` | `0` |
| `garden.ab_features[2].clusters_visible` | `0` |
| `garden.ab_features[2].cpu_ms_p95` | `2.728` |
| `garden.ab_features[2].fading_meshes` | `1908` |
| `garden.ab_features[2].features.camera_move` | `false` |
| `garden.ab_features[2].features.clustered_shadows` | `true` |
| `garden.ab_features[2].features.clusters` | `false` |
| `garden.ab_features[2].features.edge_aa` | `true` |
| `garden.ab_features[2].features.edit_meshes` | `512` |
| `garden.ab_features[2].features.frozen` | `false` |
| `garden.ab_features[2].features.occlusion` | `false` |
| `garden.ab_features[2].features.receiver_culling` | `true` |
| `garden.ab_features[2].features.retained_table` | `true` |
| `garden.ab_features[2].frames` | `32` |
| `garden.ab_features[2].geometry.batch_build_us_p50` | `null` |
| `garden.ab_features[2].geometry.evicted_groups` | `0` |
| `garden.ab_features[2].geometry.gpu_ms_p50` | `9.695` |
| `garden.ab_features[2].geometry.gpu_ms_p95` | `10.12` |
| `garden.ab_features[2].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[2].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[2].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[2].geometry.streamed_bytes` | `0` |
| `garden.ab_features[2].gpu_ms_p50.contact` | `0.49` |
| `garden.ab_features[2].gpu_ms_p50.gtao` | `1.288` |
| `garden.ab_features[2].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[2].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[2].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[2].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[2].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[2].gpu_ms_p50.tonemap` | `0.515` |
| `garden.ab_features[2].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[2].movable_shadow_instances` | `347` |
| `garden.ab_features[2].movable_updates[0]` | `32` |
| `garden.ab_features[2].movable_updates[1]` | `32` |
| `garden.ab_features[2].movable_updates[2]` | `16` |
| `garden.ab_features[2].movable_updates[3]` | `16` |
| `garden.ab_features[2].occlusion_stats.candidates` | `0` |
| `garden.ab_features[2].occlusion_stats.early_drawn` | `0` |
| `garden.ab_features[2].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[2].occlusion_stats.skipped` | `0` |
| `garden.ab_features[2].shadow_ms_mean` | `0.7` |
| `garden.ab_features[2].shadow_ms_p95` | `0.826` |
| `garden.ab_features[2].stages_mask` | `767` |
| `garden.ab_features[2].static_rebuilds[0]` | `0` |
| `garden.ab_features[2].static_rebuilds[1]` | `0` |
| `garden.ab_features[2].static_rebuilds[2]` | `0` |
| `garden.ab_features[2].static_rebuilds[3]` | `0` |
| `garden.ab_features[2].total_meshes` | `97406` |
| `garden.ab_features[2].triangles` | `2381092` |
| `garden.ab_features[2].updated_movable_layers` | `3` |
| `garden.ab_features[2].visible_meshes` | `12825` |
| `garden.ab_features[2].warmup` | `30` |
| `garden.ab_features[3].cluster_ranges` | `0` |
| `garden.ab_features[3].clusters_total` | `4751` |
| `garden.ab_features[3].clusters_visible` | `0` |
| `garden.ab_features[3].cpu_ms_p95` | `2.127` |
| `garden.ab_features[3].fading_meshes` | `1908` |
| `garden.ab_features[3].features.camera_move` | `false` |
| `garden.ab_features[3].features.clustered_shadows` | `true` |
| `garden.ab_features[3].features.clusters` | `true` |
| `garden.ab_features[3].features.edge_aa` | `true` |
| `garden.ab_features[3].features.edit_meshes` | `0` |
| `garden.ab_features[3].features.frozen` | `false` |
| `garden.ab_features[3].features.occlusion` | `false` |
| `garden.ab_features[3].features.receiver_culling` | `true` |
| `garden.ab_features[3].features.retained_table` | `true` |
| `garden.ab_features[3].frames` | `32` |
| `garden.ab_features[3].geometry.batch_build_us_p50` | `null` |
| `garden.ab_features[3].geometry.evicted_groups` | `0` |
| `garden.ab_features[3].geometry.gpu_ms_p50` | `9.331` |
| `garden.ab_features[3].geometry.gpu_ms_p95` | `9.655` |
| `garden.ab_features[3].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[3].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[3].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[3].geometry.streamed_bytes` | `0` |
| `garden.ab_features[3].gpu_ms_p50.contact` | `0.486` |
| `garden.ab_features[3].gpu_ms_p50.gtao` | `1.272` |
| `garden.ab_features[3].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[3].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[3].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[3].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[3].gpu_ms_p50.tonemap` | `0.518` |
| `garden.ab_features[3].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[3].movable_shadow_instances` | `339` |
| `garden.ab_features[3].movable_updates[0]` | `32` |
| `garden.ab_features[3].movable_updates[1]` | `32` |
| `garden.ab_features[3].movable_updates[2]` | `16` |
| `garden.ab_features[3].movable_updates[3]` | `16` |
| `garden.ab_features[3].occlusion_stats.candidates` | `0` |
| `garden.ab_features[3].occlusion_stats.early_drawn` | `0` |
| `garden.ab_features[3].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[3].occlusion_stats.skipped` | `0` |
| `garden.ab_features[3].shadow_ms_mean` | `0.697` |
| `garden.ab_features[3].shadow_ms_p95` | `0.967` |
| `garden.ab_features[3].stages_mask` | `767` |
| `garden.ab_features[3].static_rebuilds[0]` | `0` |
| `garden.ab_features[3].static_rebuilds[1]` | `0` |
| `garden.ab_features[3].static_rebuilds[2]` | `0` |
| `garden.ab_features[3].static_rebuilds[3]` | `0` |
| `garden.ab_features[3].total_meshes` | `97406` |
| `garden.ab_features[3].triangles` | `2381092` |
| `garden.ab_features[3].updated_movable_layers` | `3` |
| `garden.ab_features[3].visible_meshes` | `12825` |
| `garden.ab_features[3].warmup` | `30` |
| `garden.ab_features[4].cluster_ranges` | `0` |
| `garden.ab_features[4].clusters_total` | `4751` |
| `garden.ab_features[4].clusters_visible` | `0` |
| `garden.ab_features[4].cpu_ms_p95` | `2.118` |
| `garden.ab_features[4].fading_meshes` | `1908` |
| `garden.ab_features[4].features.camera_move` | `false` |
| `garden.ab_features[4].features.clustered_shadows` | `true` |
| `garden.ab_features[4].features.clusters` | `true` |
| `garden.ab_features[4].features.edge_aa` | `true` |
| `garden.ab_features[4].features.edit_meshes` | `0` |
| `garden.ab_features[4].features.frozen` | `false` |
| `garden.ab_features[4].features.occlusion` | `true` |
| `garden.ab_features[4].features.receiver_culling` | `true` |
| `garden.ab_features[4].features.retained_table` | `true` |
| `garden.ab_features[4].frames` | `32` |
| `garden.ab_features[4].geometry.batch_build_us_p50` | `4.919` |
| `garden.ab_features[4].geometry.evicted_groups` | `0` |
| `garden.ab_features[4].geometry.gpu_ms_p50` | `9.015` |
| `garden.ab_features[4].geometry.gpu_ms_p95` | `9.589` |
| `garden.ab_features[4].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[4].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[4].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[4].geometry.streamed_bytes` | `0` |
| `garden.ab_features[4].gpu_ms_p50.contact` | `0.487` |
| `garden.ab_features[4].gpu_ms_p50.gtao` | `1.271` |
| `garden.ab_features[4].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[4].gpu_ms_p50.tonemap` | `0.515` |
| `garden.ab_features[4].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[4].movable_shadow_instances` | `339` |
| `garden.ab_features[4].movable_updates[0]` | `32` |
| `garden.ab_features[4].movable_updates[1]` | `32` |
| `garden.ab_features[4].movable_updates[2]` | `16` |
| `garden.ab_features[4].movable_updates[3]` | `16` |
| `garden.ab_features[4].occlusion_stats.early_drawn` | `11444` |
| `garden.ab_features[4].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[4].shadow_ms_mean` | `0.689` |
| `garden.ab_features[4].shadow_ms_p95` | `0.85` |
| `garden.ab_features[4].stages_mask` | `767` |
| `garden.ab_features[4].static_rebuilds[0]` | `0` |
| `garden.ab_features[4].static_rebuilds[1]` | `0` |
| `garden.ab_features[4].static_rebuilds[2]` | `0` |
| `garden.ab_features[4].static_rebuilds[3]` | `0` |
| `garden.ab_features[4].total_meshes` | `97406` |
| `garden.ab_features[4].triangles` | `2381092` |
| `garden.ab_features[4].updated_movable_layers` | `3` |
| `garden.ab_features[4].visible_meshes` | `12825` |
| `garden.ab_features[4].warmup` | `30` |
| `garden.stages[0].cluster_ranges` | `0` |
| `garden.stages[0].clusters_total` | `4751` |
| `garden.stages[0].clusters_visible` | `0` |
| `garden.stages[0].cpu_ms_p95` | `1.668` |
| `garden.stages[0].fading_meshes` | `1908` |
| `garden.stages[0].features.camera_move` | `false` |
| `garden.stages[0].features.clustered_shadows` | `true` |
| `garden.stages[0].features.clusters` | `true` |
| `garden.stages[0].features.edge_aa` | `false` |
| `garden.stages[0].features.edit_meshes` | `0` |
| `garden.stages[0].features.frozen` | `false` |
| `garden.stages[0].features.occlusion` | `true` |
| `garden.stages[0].features.receiver_culling` | `true` |
| `garden.stages[0].features.retained_table` | `true` |
| `garden.stages[0].frames` | `32` |
| `garden.stages[0].geometry.batch_build_us_p50` | `null` |
| `garden.stages[0].geometry.evicted_groups` | `0` |
| `garden.stages[0].geometry.gpu_ms_p50` | `null` |
| `garden.stages[0].geometry.gpu_ms_p95` | `null` |
| `garden.stages[0].geometry.peak_resident_bytes` | `1073360` |
| `garden.stages[0].geometry.stream_budget_kb` | `4096` |
| `garden.stages[0].geometry.stream_cap_mb` | `96` |
| `garden.stages[0].geometry.streamed_bytes` | `0` |
| `garden.stages[0].gpu_ms_p50.occlusion_early` | `0.146` |
| `garden.stages[0].gpu_ms_p50.occlusion_late` | `null` |
| `garden.stages[0].gpu_ms_p50.prepass_late` | `null` |
| `garden.stages[0].gpu_ms_p50.pyramid` | `null` |
| `garden.stages[0].lod_fade` | `0.10000000149011612` |
| `garden.stages[0].movable_shadow_instances` | `0` |
| `garden.stages[0].movable_updates[0]` | `0` |
| `garden.stages[0].movable_updates[1]` | `0` |
| `garden.stages[0].movable_updates[2]` | `0` |
| `garden.stages[0].movable_updates[3]` | `0` |
| `garden.stages[0].occlusion_stats.candidates` | `0` |
| `garden.stages[0].occlusion_stats.early_drawn` | `0` |
| `garden.stages[0].occlusion_stats.late_drawn` | `0` |
| `garden.stages[0].occlusion_stats.skipped` | `0` |
| `garden.stages[0].shadow_ms_mean` | `null` |
| `garden.stages[0].shadow_ms_p95` | `null` |
| `garden.stages[0].stages_mask` | `0` |
| `garden.stages[0].static_rebuilds[0]` | `0` |
| `garden.stages[0].static_rebuilds[1]` | `0` |
| `garden.stages[0].static_rebuilds[2]` | `0` |
| `garden.stages[0].static_rebuilds[3]` | `0` |
| `garden.stages[0].total_meshes` | `97406` |
| `garden.stages[0].triangles` | `2381092` |
| `garden.stages[0].updated_movable_layers` | `0` |
| `garden.stages[0].uploaded_bytes` | `143792` |
| `garden.stages[0].visible_meshes` | `12825` |
| `garden.stages[0].warmup` | `30` |
| `garden.stages[1].cluster_ranges` | `0` |
| `garden.stages[1].clusters_total` | `4751` |
| `garden.stages[1].clusters_visible` | `0` |
| `garden.stages[1].cpu_ms_p95` | `6.488` |
| `garden.stages[1].fading_meshes` | `1908` |
| `garden.stages[1].features.camera_move` | `false` |
| `garden.stages[1].features.clustered_shadows` | `true` |
| `garden.stages[1].features.clusters` | `true` |
| `garden.stages[1].features.edge_aa` | `false` |
| `garden.stages[1].features.edit_meshes` | `0` |
| `garden.stages[1].features.frozen` | `false` |
| `garden.stages[1].features.occlusion` | `true` |
| `garden.stages[1].features.receiver_culling` | `true` |
| `garden.stages[1].features.retained_table` | `true` |
| `garden.stages[1].frames` | `32` |
| `garden.stages[1].geometry.batch_build_us_p50` | `null` |
| `garden.stages[1].geometry.evicted_groups` | `0` |
| `garden.stages[1].geometry.gpu_ms_p50` | `null` |
| `garden.stages[1].geometry.gpu_ms_p95` | `null` |
| `garden.stages[1].geometry.peak_resident_bytes` | `1073360` |
| `garden.stages[1].geometry.stream_budget_kb` | `4096` |
| `garden.stages[1].geometry.stream_cap_mb` | `96` |
| `garden.stages[1].geometry.streamed_bytes` | `0` |
| `garden.stages[1].gpu_ms_p50.occlusion_early` | `0.137` |
| `garden.stages[1].gpu_ms_p50.occlusion_late` | `null` |
| `garden.stages[1].gpu_ms_p50.prepass_late` | `null` |
| `garden.stages[1].gpu_ms_p50.pyramid` | `null` |
| `garden.stages[1].lod_fade` | `0.10000000149011612` |
| `garden.stages[1].movable_shadow_instances` | `26882` |
| `garden.stages[1].movable_updates[0]` | `32` |
| `garden.stages[1].movable_updates[1]` | `32` |
| `garden.stages[1].movable_updates[2]` | `32` |
| `garden.stages[1].movable_updates[3]` | `32` |
| `garden.stages[1].occlusion_stats.candidates` | `0` |
| `garden.stages[1].occlusion_stats.early_drawn` | `0` |
| `garden.stages[1].occlusion_stats.late_drawn` | `0` |
| `garden.stages[1].occlusion_stats.skipped` | `0` |
| `garden.stages[1].shadow_ms_mean` | `5.355` |
| `garden.stages[1].shadow_ms_p95` | `5.634` |
| `garden.stages[1].stages_mask` | `1` |
| `garden.stages[1].static_rebuilds[0]` | `0` |
| `garden.stages[1].static_rebuilds[1]` | `0` |
| `garden.stages[1].static_rebuilds[2]` | `0` |
| `garden.stages[1].static_rebuilds[3]` | `0` |
| `garden.stages[1].total_meshes` | `97406` |
| `garden.stages[1].triangles` | `2381092` |
| `garden.stages[1].updated_movable_layers` | `4` |
| `garden.stages[1].uploaded_bytes` | `143792` |
| `garden.stages[1].visible_meshes` | `12825` |
| `garden.stages[1].warmup` | `30` |
| `garden.stages[2].cluster_ranges` | `0` |
| `garden.stages[2].clusters_total` | `4751` |
| `garden.stages[2].clusters_visible` | `0` |
| `garden.stages[2].cpu_ms_p95` | `2.332` |
| `garden.stages[2].fading_meshes` | `1908` |
| `garden.stages[2].features.camera_move` | `false` |
| `garden.stages[2].features.clustered_shadows` | `true` |
| `garden.stages[2].features.clusters` | `true` |
| `garden.stages[2].features.edge_aa` | `false` |
| `garden.stages[2].features.edit_meshes` | `0` |
| `garden.stages[2].features.frozen` | `false` |
| `garden.stages[2].features.occlusion` | `true` |
| `garden.stages[2].features.receiver_culling` | `true` |
| `garden.stages[2].features.retained_table` | `true` |
| `garden.stages[2].frames` | `32` |
| `garden.stages[2].geometry.batch_build_us_p50` | `null` |
| `garden.stages[2].geometry.evicted_groups` | `0` |
| `garden.stages[2].geometry.gpu_ms_p50` | `null` |
| `garden.stages[2].geometry.gpu_ms_p95` | `null` |
| `garden.stages[2].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[2].geometry.stream_budget_kb` | `4096` |
| `garden.stages[2].geometry.stream_cap_mb` | `96` |
| `garden.stages[2].geometry.streamed_bytes` | `0` |
| `garden.stages[2].gpu_ms_p50.occlusion_early` | `0.142` |
| `garden.stages[2].gpu_ms_p50.occlusion_late` | `null` |
| `garden.stages[2].gpu_ms_p50.prepass_late` | `null` |
| `garden.stages[2].gpu_ms_p50.pyramid` | `null` |
| `garden.stages[2].lod_fade` | `0.10000000149011612` |
| `garden.stages[2].movable_shadow_instances` | `339` |
| `garden.stages[2].movable_updates[0]` | `32` |
| `garden.stages[2].movable_updates[1]` | `32` |
| `garden.stages[2].movable_updates[2]` | `16` |
| `garden.stages[2].movable_updates[3]` | `16` |
| `garden.stages[2].occlusion_stats.candidates` | `0` |
| `garden.stages[2].occlusion_stats.early_drawn` | `0` |
| `garden.stages[2].occlusion_stats.late_drawn` | `0` |
| `garden.stages[2].occlusion_stats.skipped` | `0` |
| `garden.stages[2].shadow_ms_mean` | `0.698` |
| `garden.stages[2].shadow_ms_p95` | `0.866` |
| `garden.stages[2].stages_mask` | `3` |
| `garden.stages[2].static_rebuilds[0]` | `0` |
| `garden.stages[2].static_rebuilds[1]` | `0` |
| `garden.stages[2].static_rebuilds[2]` | `0` |
| `garden.stages[2].static_rebuilds[3]` | `0` |
| `garden.stages[2].total_meshes` | `97406` |
| `garden.stages[2].triangles` | `2381092` |
| `garden.stages[2].updated_movable_layers` | `3` |
| `garden.stages[2].uploaded_bytes` | `143792` |
| `garden.stages[2].visible_meshes` | `12825` |
| `garden.stages[2].warmup` | `30` |
| `garden.stages[3].cluster_ranges` | `0` |
| `garden.stages[3].clusters_total` | `4751` |
| `garden.stages[3].clusters_visible` | `0` |
| `garden.stages[3].cpu_ms_p95` | `1.826` |
| `garden.stages[3].fading_meshes` | `1908` |
| `garden.stages[3].features.camera_move` | `false` |
| `garden.stages[3].features.clustered_shadows` | `true` |
| `garden.stages[3].features.clusters` | `true` |
| `garden.stages[3].features.edge_aa` | `true` |
| `garden.stages[3].features.edit_meshes` | `0` |
| `garden.stages[3].features.frozen` | `false` |
| `garden.stages[3].features.occlusion` | `true` |
| `garden.stages[3].features.receiver_culling` | `true` |
| `garden.stages[3].features.retained_table` | `true` |
| `garden.stages[3].frames` | `32` |
| `garden.stages[3].geometry.batch_build_us_p50` | `5.539` |
| `garden.stages[3].geometry.evicted_groups` | `0` |
| `garden.stages[3].geometry.gpu_ms_p50` | `9.03` |
| `garden.stages[3].geometry.gpu_ms_p95` | `9.278` |
| `garden.stages[3].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[3].geometry.stream_budget_kb` | `4096` |
| `garden.stages[3].geometry.stream_cap_mb` | `96` |
| `garden.stages[3].geometry.streamed_bytes` | `0` |
| `garden.stages[3].gpu_ms_p50.occlusion_early` | `0.215` |
| `garden.stages[3].gpu_ms_p50.occlusion_late` | `0.045` |
| `garden.stages[3].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[3].gpu_ms_p50.pyramid` | `0.222` |
| `garden.stages[3].lod_fade` | `0.10000000149011612` |
| `garden.stages[3].movable_shadow_instances` | `339` |
| `garden.stages[3].movable_updates[0]` | `32` |
| `garden.stages[3].movable_updates[1]` | `32` |
| `garden.stages[3].movable_updates[2]` | `16` |
| `garden.stages[3].movable_updates[3]` | `16` |
| `garden.stages[3].occlusion_stats.candidates` | `15703` |
| `garden.stages[3].occlusion_stats.early_drawn` | `11441` |
| `garden.stages[3].occlusion_stats.late_drawn` | `0` |
| `garden.stages[3].occlusion_stats.skipped` | `4262` |
| `garden.stages[3].shadow_ms_mean` | `0.681` |
| `garden.stages[3].shadow_ms_p95` | `0.84` |
| `garden.stages[3].stages_mask` | `7` |
| `garden.stages[3].static_rebuilds[0]` | `0` |
| `garden.stages[3].static_rebuilds[1]` | `0` |
| `garden.stages[3].static_rebuilds[2]` | `0` |
| `garden.stages[3].static_rebuilds[3]` | `0` |
| `garden.stages[3].total_meshes` | `97406` |
| `garden.stages[3].triangles` | `2381092` |
| `garden.stages[3].updated_movable_layers` | `3` |
| `garden.stages[3].uploaded_bytes` | `143792` |
| `garden.stages[3].visible_meshes` | `12825` |
| `garden.stages[3].warmup` | `30` |
| `garden.stages[4].cluster_ranges` | `0` |
| `garden.stages[4].clusters_total` | `4751` |
| `garden.stages[4].clusters_visible` | `0` |
| `garden.stages[4].cpu_ms_p95` | `2.071` |
| `garden.stages[4].fading_meshes` | `1908` |
| `garden.stages[4].features.camera_move` | `false` |
| `garden.stages[4].features.clustered_shadows` | `true` |
| `garden.stages[4].features.clusters` | `true` |
| `garden.stages[4].features.edge_aa` | `true` |
| `garden.stages[4].features.edit_meshes` | `0` |
| `garden.stages[4].features.frozen` | `false` |
| `garden.stages[4].features.occlusion` | `true` |
| `garden.stages[4].features.receiver_culling` | `true` |
| `garden.stages[4].features.retained_table` | `true` |
| `garden.stages[4].frames` | `32` |
| `garden.stages[4].geometry.batch_build_us_p50` | `4.808` |
| `garden.stages[4].geometry.evicted_groups` | `0` |
| `garden.stages[4].geometry.gpu_ms_p50` | `9.093` |
| `garden.stages[4].geometry.gpu_ms_p95` | `9.292` |
| `garden.stages[4].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[4].geometry.stream_budget_kb` | `4096` |
| `garden.stages[4].geometry.stream_cap_mb` | `96` |
| `garden.stages[4].geometry.streamed_bytes` | `0` |
| `garden.stages[4].gpu_ms_p50.occlusion_early` | `0.215` |
| `garden.stages[4].gpu_ms_p50.occlusion_late` | `0.046` |
| `garden.stages[4].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[4].gpu_ms_p50.pyramid` | `0.226` |
| `garden.stages[4].lod_fade` | `0.10000000149011612` |
| `garden.stages[4].movable_shadow_instances` | `339` |
| `garden.stages[4].movable_updates[0]` | `32` |
| `garden.stages[4].movable_updates[1]` | `32` |
| `garden.stages[4].movable_updates[2]` | `16` |
| `garden.stages[4].movable_updates[3]` | `16` |
| `garden.stages[4].occlusion_stats.candidates` | `15703` |
| `garden.stages[4].occlusion_stats.early_drawn` | `11444` |
| `garden.stages[4].occlusion_stats.late_drawn` | `0` |
| `garden.stages[4].occlusion_stats.skipped` | `4259` |
| `garden.stages[4].shadow_ms_mean` | `0.7` |
| `garden.stages[4].shadow_ms_p95` | `0.882` |
| `garden.stages[4].stages_mask` | `63` |
| `garden.stages[4].static_rebuilds[0]` | `0` |
| `garden.stages[4].static_rebuilds[1]` | `0` |
| `garden.stages[4].static_rebuilds[2]` | `0` |
| `garden.stages[4].static_rebuilds[3]` | `0` |
| `garden.stages[4].total_meshes` | `97406` |
| `garden.stages[4].triangles` | `2381092` |
| `garden.stages[4].updated_movable_layers` | `3` |
| `garden.stages[4].uploaded_bytes` | `143792` |
| `garden.stages[4].visible_meshes` | `12825` |
| `garden.stages[4].warmup` | `30` |
| `garden.stages[5].cluster_ranges` | `0` |
| `garden.stages[5].clusters_total` | `4751` |
| `garden.stages[5].clusters_visible` | `0` |
| `garden.stages[5].cpu_ms_p95` | `1.853` |
| `garden.stages[5].fading_meshes` | `1908` |
| `garden.stages[5].features.camera_move` | `false` |
| `garden.stages[5].features.clustered_shadows` | `true` |
| `garden.stages[5].features.clusters` | `true` |
| `garden.stages[5].features.edge_aa` | `true` |
| `garden.stages[5].features.edit_meshes` | `0` |
| `garden.stages[5].features.frozen` | `false` |
| `garden.stages[5].features.occlusion` | `true` |
| `garden.stages[5].features.receiver_culling` | `true` |
| `garden.stages[5].features.retained_table` | `true` |
| `garden.stages[5].frames` | `32` |
| `garden.stages[5].geometry.batch_build_us_p50` | `5.11` |
| `garden.stages[5].geometry.evicted_groups` | `0` |
| `garden.stages[5].geometry.gpu_ms_p50` | `8.96` |
| `garden.stages[5].geometry.gpu_ms_p95` | `9.395` |
| `garden.stages[5].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[5].geometry.stream_budget_kb` | `4096` |
| `garden.stages[5].geometry.stream_cap_mb` | `96` |
| `garden.stages[5].geometry.streamed_bytes` | `0` |
| `garden.stages[5].gpu_ms_p50.occlusion_early` | `0.215` |
| `garden.stages[5].gpu_ms_p50.occlusion_late` | `0.045` |
| `garden.stages[5].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[5].gpu_ms_p50.pyramid` | `0.226` |
| `garden.stages[5].lod_fade` | `0.10000000149011612` |
| `garden.stages[5].movable_shadow_instances` | `339` |
| `garden.stages[5].movable_updates[0]` | `32` |
| `garden.stages[5].movable_updates[1]` | `32` |
| `garden.stages[5].movable_updates[2]` | `16` |
| `garden.stages[5].movable_updates[3]` | `16` |
| `garden.stages[5].occlusion_stats.candidates` | `15703` |
| `garden.stages[5].occlusion_stats.early_drawn` | `11444` |
| `garden.stages[5].occlusion_stats.late_drawn` | `0` |
| `garden.stages[5].occlusion_stats.skipped` | `4259` |
| `garden.stages[5].shadow_ms_mean` | `0.69` |
| `garden.stages[5].shadow_ms_p95` | `0.87` |
| `garden.stages[5].stages_mask` | `127` |
| `garden.stages[5].static_rebuilds[0]` | `0` |
| `garden.stages[5].static_rebuilds[1]` | `0` |
| `garden.stages[5].static_rebuilds[2]` | `0` |
| `garden.stages[5].static_rebuilds[3]` | `0` |
| `garden.stages[5].total_meshes` | `97406` |
| `garden.stages[5].triangles` | `2381092` |
| `garden.stages[5].updated_movable_layers` | `3` |
| `garden.stages[5].uploaded_bytes` | `143792` |
| `garden.stages[5].visible_meshes` | `12825` |
| `garden.stages[5].warmup` | `30` |
| `garden.stages[6].cluster_ranges` | `0` |
| `garden.stages[6].clusters_total` | `4751` |
| `garden.stages[6].clusters_visible` | `0` |
| `garden.stages[6].cpu_ms_p95` | `2.128` |
| `garden.stages[6].fading_meshes` | `1908` |
| `garden.stages[6].features.camera_move` | `false` |
| `garden.stages[6].features.clustered_shadows` | `true` |
| `garden.stages[6].features.clusters` | `true` |
| `garden.stages[6].features.edge_aa` | `true` |
| `garden.stages[6].features.edit_meshes` | `0` |
| `garden.stages[6].features.frozen` | `false` |
| `garden.stages[6].features.occlusion` | `true` |
| `garden.stages[6].features.receiver_culling` | `true` |
| `garden.stages[6].features.retained_table` | `true` |
| `garden.stages[6].frames` | `32` |
| `garden.stages[6].geometry.batch_build_us_p50` | `4.829` |
| `garden.stages[6].geometry.evicted_groups` | `0` |
| `garden.stages[6].geometry.gpu_ms_p50` | `8.969` |
| `garden.stages[6].geometry.gpu_ms_p95` | `9.365` |
| `garden.stages[6].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[6].geometry.stream_budget_kb` | `4096` |
| `garden.stages[6].geometry.stream_cap_mb` | `96` |
| `garden.stages[6].geometry.streamed_bytes` | `0` |
| `garden.stages[6].gpu_ms_p50.occlusion_early` | `0.216` |
| `garden.stages[6].gpu_ms_p50.occlusion_late` | `0.045` |
| `garden.stages[6].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[6].gpu_ms_p50.pyramid` | `0.226` |
| `garden.stages[6].lod_fade` | `0.10000000149011612` |
| `garden.stages[6].movable_shadow_instances` | `339` |
| `garden.stages[6].movable_updates[0]` | `32` |
| `garden.stages[6].movable_updates[1]` | `32` |
| `garden.stages[6].movable_updates[2]` | `16` |
| `garden.stages[6].movable_updates[3]` | `16` |
| `garden.stages[6].occlusion_stats.candidates` | `15703` |
| `garden.stages[6].occlusion_stats.early_drawn` | `11444` |
| `garden.stages[6].occlusion_stats.late_drawn` | `0` |
| `garden.stages[6].occlusion_stats.skipped` | `4259` |
| `garden.stages[6].shadow_ms_mean` | `0.688` |
| `garden.stages[6].shadow_ms_p95` | `0.865` |
| `garden.stages[6].stages_mask` | `767` |
| `garden.stages[6].static_rebuilds[0]` | `0` |
| `garden.stages[6].static_rebuilds[1]` | `0` |
| `garden.stages[6].static_rebuilds[2]` | `0` |
| `garden.stages[6].static_rebuilds[3]` | `0` |
| `garden.stages[6].total_meshes` | `97406` |
| `garden.stages[6].triangles` | `2381092` |
| `garden.stages[6].updated_movable_layers` | `3` |
| `garden.stages[6].uploaded_bytes` | `143792` |
| `garden.stages[6].visible_meshes` | `12825` |
| `garden.stages[6].warmup` | `30` |

## `metadata`

| Field | Value |
| --- | ---: |
| `metadata.hardware.device_type` | `"IntegratedGpu"` |
| `metadata.hardware.driver` | `"radv (Mesa 26.2.4-1ubuntu1~26.04.1)"` |
| `metadata.hardware.slug` | `"amd-radeon-graphics-radv-renoir-vulkan-x86-64"` |

## `terrain_no_shadows`

| Field | Value |
| --- | ---: |
| `terrain_no_shadows.cluster_micro[0].simd_level` | `"AVX2 x8"` |
| `terrain_no_shadows.cluster_micro[1].simd_level` | `"AVX2 x8"` |
| `terrain_no_shadows.cluster_micro[2].simd_level` | `"AVX2 x8"` |
| `terrain_no_shadows.cluster_triangles` | `128` |
| `terrain_no_shadows.modes[0].cpu_ms_p95` | `0.229` |
| `terrain_no_shadows.modes[0].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[0].features.clusters` | `false` |
| `terrain_no_shadows.modes[0].features.occlusion` | `false` |
| `terrain_no_shadows.modes[0].features.retained_table` | `true` |
| `terrain_no_shadows.modes[0].features.shadows` | `false` |
| `terrain_no_shadows.modes[0].frames` | `48` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.contact` | `0.546` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.gtao` | `1.525` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.prepass_late` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.pyramid` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[0].occlusion_stats.candidates` | `0` |
| `terrain_no_shadows.modes[0].occlusion_stats.early_drawn` | `0` |
| `terrain_no_shadows.modes[0].occlusion_stats.late_drawn` | `0` |
| `terrain_no_shadows.modes[0].occlusion_stats.skipped` | `0` |
| `terrain_no_shadows.modes[0].wall_fps` | `59.5` |
| `terrain_no_shadows.modes[0].warmup` | `30` |
| `terrain_no_shadows.modes[1].cpu_ms_p95` | `0.259` |
| `terrain_no_shadows.modes[1].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[1].features.clusters` | `false` |
| `terrain_no_shadows.modes[1].features.occlusion` | `false` |
| `terrain_no_shadows.modes[1].features.retained_table` | `false` |
| `terrain_no_shadows.modes[1].features.shadows` | `false` |
| `terrain_no_shadows.modes[1].frames` | `48` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.contact` | `0.546` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.gtao` | `1.521` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.prepass_late` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.pyramid` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[1].occlusion_stats.candidates` | `0` |
| `terrain_no_shadows.modes[1].occlusion_stats.early_drawn` | `0` |
| `terrain_no_shadows.modes[1].occlusion_stats.late_drawn` | `0` |
| `terrain_no_shadows.modes[1].occlusion_stats.skipped` | `0` |
| `terrain_no_shadows.modes[1].wall_fps` | `59.3` |
| `terrain_no_shadows.modes[1].warmup` | `30` |
| `terrain_no_shadows.modes[2].cpu_ms_p95` | `0.13` |
| `terrain_no_shadows.modes[2].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[2].features.clusters` | `true` |
| `terrain_no_shadows.modes[2].features.occlusion` | `false` |
| `terrain_no_shadows.modes[2].features.retained_table` | `true` |
| `terrain_no_shadows.modes[2].features.shadows` | `false` |
| `terrain_no_shadows.modes[2].frames` | `48` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.contact` | `0.538` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.gtao` | `1.389` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.prepass_late` | `null` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.pyramid` | `null` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[2].occlusion_stats.candidates` | `0` |
| `terrain_no_shadows.modes[2].occlusion_stats.early_drawn` | `0` |
| `terrain_no_shadows.modes[2].occlusion_stats.late_drawn` | `0` |
| `terrain_no_shadows.modes[2].occlusion_stats.skipped` | `0` |
| `terrain_no_shadows.modes[2].wall_fps` | `97.6` |
| `terrain_no_shadows.modes[2].warmup` | `30` |
| `terrain_no_shadows.modes[3].cpu_ms_p95` | `0.127` |
| `terrain_no_shadows.modes[3].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[3].features.clusters` | `true` |
| `terrain_no_shadows.modes[3].features.occlusion` | `true` |
| `terrain_no_shadows.modes[3].features.retained_table` | `true` |
| `terrain_no_shadows.modes[3].features.shadows` | `false` |
| `terrain_no_shadows.modes[3].frames` | `48` |
| `terrain_no_shadows.modes[3].gpu_ms_p50.contact` | `0.541` |
| `terrain_no_shadows.modes[3].gpu_ms_p50.gtao` | `1.372` |
| `terrain_no_shadows.modes[3].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[3].wall_fps` | `98.0` |
| `terrain_no_shadows.modes[3].warmup` | `30` |
| `terrain_no_shadows.shadows` | `false` |

## `terrain_shadows`

| Field | Value |
| --- | ---: |
| `terrain_shadows.cluster_micro[0].simd_level` | `"AVX2 x8"` |
| `terrain_shadows.cluster_micro[1].simd_level` | `"AVX2 x8"` |
| `terrain_shadows.cluster_micro[2].simd_level` | `"AVX2 x8"` |
| `terrain_shadows.cluster_triangles` | `128` |
| `terrain_shadows.modes[0].cpu_ms_p95` | `0.264` |
| `terrain_shadows.modes[0].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[0].features.clusters` | `false` |
| `terrain_shadows.modes[0].features.occlusion` | `false` |
| `terrain_shadows.modes[0].features.retained_table` | `true` |
| `terrain_shadows.modes[0].features.shadows` | `true` |
| `terrain_shadows.modes[0].frames` | `48` |
| `terrain_shadows.modes[0].gpu_ms_p50.contact` | `0.545` |
| `terrain_shadows.modes[0].gpu_ms_p50.gtao` | `1.527` |
| `terrain_shadows.modes[0].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_shadows.modes[0].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_shadows.modes[0].gpu_ms_p50.prepass_late` | `null` |
| `terrain_shadows.modes[0].gpu_ms_p50.pyramid` | `null` |
| `terrain_shadows.modes[0].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[0].occlusion_stats.candidates` | `0` |
| `terrain_shadows.modes[0].occlusion_stats.early_drawn` | `0` |
| `terrain_shadows.modes[0].occlusion_stats.late_drawn` | `0` |
| `terrain_shadows.modes[0].occlusion_stats.skipped` | `0` |
| `terrain_shadows.modes[0].wall_fps` | `43.5` |
| `terrain_shadows.modes[0].warmup` | `30` |
| `terrain_shadows.modes[1].cpu_ms_p95` | `0.268` |
| `terrain_shadows.modes[1].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[1].features.clusters` | `false` |
| `terrain_shadows.modes[1].features.occlusion` | `false` |
| `terrain_shadows.modes[1].features.retained_table` | `false` |
| `terrain_shadows.modes[1].features.shadows` | `true` |
| `terrain_shadows.modes[1].frames` | `48` |
| `terrain_shadows.modes[1].gpu_ms_p50.contact` | `0.544` |
| `terrain_shadows.modes[1].gpu_ms_p50.gtao` | `1.518` |
| `terrain_shadows.modes[1].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.prepass_late` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.pyramid` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[1].occlusion_stats.candidates` | `0` |
| `terrain_shadows.modes[1].occlusion_stats.early_drawn` | `0` |
| `terrain_shadows.modes[1].occlusion_stats.late_drawn` | `0` |
| `terrain_shadows.modes[1].occlusion_stats.skipped` | `0` |
| `terrain_shadows.modes[1].wall_fps` | `43.3` |
| `terrain_shadows.modes[1].warmup` | `30` |
| `terrain_shadows.modes[2].cpu_ms_p95` | `0.32` |
| `terrain_shadows.modes[2].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[2].features.clusters` | `true` |
| `terrain_shadows.modes[2].features.occlusion` | `false` |
| `terrain_shadows.modes[2].features.retained_table` | `true` |
| `terrain_shadows.modes[2].features.shadows` | `true` |
| `terrain_shadows.modes[2].frames` | `48` |
| `terrain_shadows.modes[2].gpu_ms_p50.contact` | `0.546` |
| `terrain_shadows.modes[2].gpu_ms_p50.gtao` | `1.396` |
| `terrain_shadows.modes[2].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_shadows.modes[2].gpu_ms_p50.prepass_late` | `null` |
| `terrain_shadows.modes[2].gpu_ms_p50.pyramid` | `null` |
| `terrain_shadows.modes[2].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[2].occlusion_stats.candidates` | `0` |
| `terrain_shadows.modes[2].occlusion_stats.early_drawn` | `0` |
| `terrain_shadows.modes[2].occlusion_stats.late_drawn` | `0` |
| `terrain_shadows.modes[2].occlusion_stats.skipped` | `0` |
| `terrain_shadows.modes[2].wall_fps` | `87.9` |
| `terrain_shadows.modes[2].warmup` | `30` |
| `terrain_shadows.modes[3].cpu_ms_p95` | `0.264` |
| `terrain_shadows.modes[3].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[3].features.clusters` | `true` |
| `terrain_shadows.modes[3].features.occlusion` | `true` |
| `terrain_shadows.modes[3].features.retained_table` | `true` |
| `terrain_shadows.modes[3].features.shadows` | `true` |
| `terrain_shadows.modes[3].frames` | `48` |
| `terrain_shadows.modes[3].gpu_ms_p50.contact` | `0.542` |
| `terrain_shadows.modes[3].gpu_ms_p50.gtao` | `1.374` |
| `terrain_shadows.modes[3].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[3].wall_fps` | `90.8` |
| `terrain_shadows.modes[3].warmup` | `30` |
| `terrain_shadows.shadows` | `true` |
