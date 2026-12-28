# Vela Benchmark Results (2026-12-28 · `8d23a27`)

| Field | Value |
| --- | --- |
| Date | `2026-12-28` |
| Commit | `8d23a27` (`8d23a279ab5aa1bf287e591d820117ea178a9c063ebc8b45d2221e527f82b726`) |
| GPU / Backend | AMD Radeon Graphics (RADV RENOIR) (Vulkan) |
| CPU / OS | AMD Ryzen 7 5800U with Radeon Graphics (16 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **2807 ms** (8118 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.188 | 22.033 | 27.428 | 5.30 | 8.79 | -- | 3.85 | 20.09 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.192 | 21.880 | 27.153 | 5.27 | 8.73 | -- | 3.85 | 19.98 |
| clusters | 4500000 | 0/35157 | 0 | -- | 0.113 | 10.637 | 11.416 | 0.34 | 2.78 | 0.37 | 3.94 | 9.41 |
| clusters + occlusion | 4500000 | 0/35157 | 0 | 477/2154 (e1666 l33) | 0.201 | 11.489 | 12.455 | 0.38 | 2.53 | 0.59 | 3.92 | 9.42 |

### Terrain bounds per 128 triangles (CPU p50)

| EPOS-14 scan (ns) | Bounding sphere (ns) | Normal cone (ns) | Packed cone (ns) |
| ---: | ---: | ---: | ---: |
| 1196.5 | 2539.2 | 5942.0 | 4076.0 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.055 | 0.038 | 1.46x | 0.022 |
| 62500 | 0.105 | 0.068 | 1.54x | 0.050 |
| 140625 | 0.422 | 0.177 | 2.38x | 0.083 |

## Terrain Clusters (No Shadows / Main View) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **2766 ms** (8118 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.167 | 16.901 | 17.440 | 0.28 | 8.81 | -- | 3.90 | 15.17 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.090 | 16.271 | 16.955 | 0.26 | 8.69 | -- | 3.89 | 14.91 |
| clusters | 4500000 | 0/35157 | 0 | -- | 0.096 | 10.400 | 10.744 | 0.23 | 2.82 | 0.38 | 3.97 | 9.40 |
| clusters + occlusion | 4500000 | 0/35157 | 0 | 477/2154 (e1666 l33) | 0.197 | 11.406 | 11.966 | 0.26 | 2.57 | 0.60 | 3.88 | 9.33 |

### Terrain bounds per 128 triangles (CPU p50)

| EPOS-14 scan (ns) | Bounding sphere (ns) | Normal cone (ns) | Packed cone (ns) |
| ---: | ---: | ---: | ---: |
| 1182.1 | 2488.9 | 5026.1 | 2020.2 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.060 | 0.034 | 1.75x | 0.043 |
| 62500 | 0.185 | 0.099 | 1.87x | 0.049 |
| 140625 | 0.271 | 0.090 | 3.00x | 0.068 |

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
| `terrain_no_shadows.modes[0].cpu_ms_p95` | `0.223` |
| `terrain_no_shadows.modes[0].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[0].features.clusters` | `false` |
| `terrain_no_shadows.modes[0].features.occlusion` | `false` |
| `terrain_no_shadows.modes[0].features.retained_table` | `true` |
| `terrain_no_shadows.modes[0].features.shadows` | `false` |
| `terrain_no_shadows.modes[0].frames` | `48` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.contact` | `0.543` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.gtao` | `1.511` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.prepass_late` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.pyramid` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[0].occlusion_stats.candidates` | `0` |
| `terrain_no_shadows.modes[0].occlusion_stats.early_drawn` | `0` |
| `terrain_no_shadows.modes[0].occlusion_stats.late_drawn` | `0` |
| `terrain_no_shadows.modes[0].occlusion_stats.skipped` | `0` |
| `terrain_no_shadows.modes[0].wall_fps` | `59.4` |
| `terrain_no_shadows.modes[0].warmup` | `30` |
| `terrain_no_shadows.modes[1].cpu_ms_p95` | `0.223` |
| `terrain_no_shadows.modes[1].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[1].features.clusters` | `false` |
| `terrain_no_shadows.modes[1].features.occlusion` | `false` |
| `terrain_no_shadows.modes[1].features.retained_table` | `false` |
| `terrain_no_shadows.modes[1].features.shadows` | `false` |
| `terrain_no_shadows.modes[1].frames` | `48` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.contact` | `0.544` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.gtao` | `1.5` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.prepass_late` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.pyramid` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[1].occlusion_stats.candidates` | `0` |
| `terrain_no_shadows.modes[1].occlusion_stats.early_drawn` | `0` |
| `terrain_no_shadows.modes[1].occlusion_stats.late_drawn` | `0` |
| `terrain_no_shadows.modes[1].occlusion_stats.skipped` | `0` |
| `terrain_no_shadows.modes[1].wall_fps` | `61.3` |
| `terrain_no_shadows.modes[1].warmup` | `30` |
| `terrain_no_shadows.modes[2].cpu_ms_p95` | `0.139` |
| `terrain_no_shadows.modes[2].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[2].features.clusters` | `true` |
| `terrain_no_shadows.modes[2].features.occlusion` | `false` |
| `terrain_no_shadows.modes[2].features.retained_table` | `true` |
| `terrain_no_shadows.modes[2].features.shadows` | `false` |
| `terrain_no_shadows.modes[2].frames` | `48` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.contact` | `0.542` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.gtao` | `1.377` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.prepass_late` | `null` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.pyramid` | `null` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[2].occlusion_stats.candidates` | `0` |
| `terrain_no_shadows.modes[2].occlusion_stats.early_drawn` | `0` |
| `terrain_no_shadows.modes[2].occlusion_stats.late_drawn` | `0` |
| `terrain_no_shadows.modes[2].occlusion_stats.skipped` | `0` |
| `terrain_no_shadows.modes[2].wall_fps` | `96.0` |
| `terrain_no_shadows.modes[2].warmup` | `30` |
| `terrain_no_shadows.modes[3].cpu_ms_p95` | `0.271` |
| `terrain_no_shadows.modes[3].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[3].features.clusters` | `true` |
| `terrain_no_shadows.modes[3].features.occlusion` | `true` |
| `terrain_no_shadows.modes[3].features.retained_table` | `true` |
| `terrain_no_shadows.modes[3].features.shadows` | `false` |
| `terrain_no_shadows.modes[3].frames` | `48` |
| `terrain_no_shadows.modes[3].gpu_ms_p50.contact` | `0.546` |
| `terrain_no_shadows.modes[3].gpu_ms_p50.gtao` | `1.388` |
| `terrain_no_shadows.modes[3].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[3].wall_fps` | `88.4` |
| `terrain_no_shadows.modes[3].warmup` | `30` |
| `terrain_no_shadows.shadows` | `false` |

## `terrain_shadows`

| Field | Value |
| --- | ---: |
| `terrain_shadows.cluster_micro[0].simd_level` | `"AVX2 x8"` |
| `terrain_shadows.cluster_micro[1].simd_level` | `"AVX2 x8"` |
| `terrain_shadows.cluster_micro[2].simd_level` | `"AVX2 x8"` |
| `terrain_shadows.cluster_triangles` | `128` |
| `terrain_shadows.modes[0].cpu_ms_p95` | `0.285` |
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
| `terrain_shadows.modes[0].wall_fps` | `43.8` |
| `terrain_shadows.modes[0].warmup` | `30` |
| `terrain_shadows.modes[1].cpu_ms_p95` | `0.27` |
| `terrain_shadows.modes[1].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[1].features.clusters` | `false` |
| `terrain_shadows.modes[1].features.occlusion` | `false` |
| `terrain_shadows.modes[1].features.retained_table` | `false` |
| `terrain_shadows.modes[1].features.shadows` | `true` |
| `terrain_shadows.modes[1].frames` | `48` |
| `terrain_shadows.modes[1].gpu_ms_p50.contact` | `0.546` |
| `terrain_shadows.modes[1].gpu_ms_p50.gtao` | `1.517` |
| `terrain_shadows.modes[1].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.prepass_late` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.pyramid` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[1].occlusion_stats.candidates` | `0` |
| `terrain_shadows.modes[1].occlusion_stats.early_drawn` | `0` |
| `terrain_shadows.modes[1].occlusion_stats.late_drawn` | `0` |
| `terrain_shadows.modes[1].occlusion_stats.skipped` | `0` |
| `terrain_shadows.modes[1].wall_fps` | `43.9` |
| `terrain_shadows.modes[1].warmup` | `30` |
| `terrain_shadows.modes[2].cpu_ms_p95` | `0.177` |
| `terrain_shadows.modes[2].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[2].features.clusters` | `true` |
| `terrain_shadows.modes[2].features.occlusion` | `false` |
| `terrain_shadows.modes[2].features.retained_table` | `true` |
| `terrain_shadows.modes[2].features.shadows` | `true` |
| `terrain_shadows.modes[2].frames` | `48` |
| `terrain_shadows.modes[2].gpu_ms_p50.contact` | `0.54` |
| `terrain_shadows.modes[2].gpu_ms_p50.gtao` | `1.393` |
| `terrain_shadows.modes[2].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_shadows.modes[2].gpu_ms_p50.prepass_late` | `null` |
| `terrain_shadows.modes[2].gpu_ms_p50.pyramid` | `null` |
| `terrain_shadows.modes[2].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[2].occlusion_stats.candidates` | `0` |
| `terrain_shadows.modes[2].occlusion_stats.early_drawn` | `0` |
| `terrain_shadows.modes[2].occlusion_stats.late_drawn` | `0` |
| `terrain_shadows.modes[2].occlusion_stats.skipped` | `0` |
| `terrain_shadows.modes[2].wall_fps` | `93.2` |
| `terrain_shadows.modes[2].warmup` | `30` |
| `terrain_shadows.modes[3].cpu_ms_p95` | `0.318` |
| `terrain_shadows.modes[3].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[3].features.clusters` | `true` |
| `terrain_shadows.modes[3].features.occlusion` | `true` |
| `terrain_shadows.modes[3].features.retained_table` | `true` |
| `terrain_shadows.modes[3].features.shadows` | `true` |
| `terrain_shadows.modes[3].frames` | `48` |
| `terrain_shadows.modes[3].gpu_ms_p50.contact` | `0.542` |
| `terrain_shadows.modes[3].gpu_ms_p50.gtao` | `1.39` |
| `terrain_shadows.modes[3].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[3].wall_fps` | `88.3` |
| `terrain_shadows.modes[3].warmup` | `30` |
| `terrain_shadows.shadows` | `true` |
