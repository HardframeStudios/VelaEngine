# Vela Benchmark Results (2026-12-28 · `1d6b1ae`)

| Field | Value |
| --- | --- |
| Date | `2026-12-28` |
| Commit | `1d6b1ae` (`1d6b1ae2046e46cfbdd444eba59638e0455572ce92cba2f0da37d247e4477ae7`) |
| GPU / Backend | AMD Radeon Graphics (RADV RENOIR) (Vulkan) |
| CPU / OS | AMD Ryzen 7 5800U with Radeon Graphics (16 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **2710 ms** (8118 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.193 | 22.204 | 27.850 | 5.27 | 8.75 | -- | 4.17 | 20.26 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.185 | 22.298 | 27.689 | 5.24 | 8.80 | -- | 4.18 | 20.31 |
| clusters | 4500000 | 0/35157 | 0 | -- | 0.136 | 10.992 | 12.081 | 0.36 | 2.81 | 0.37 | 3.84 | 9.39 |
| clusters + occlusion | 4500000 | 0/35157 | 0 | 477/2154 (e1666 l33) | 0.216 | 11.688 | 12.494 | 0.37 | 2.54 | 0.59 | 3.87 | 9.32 |

### Terrain bounds per 128 triangles (CPU p50)

| EPOS-14 scan (ns) | Bounding sphere (ns) | Normal cone (ns) |
| ---: | ---: | ---: |
| 1208.2 | 2486.7 | 9396.3 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.061 | 0.036 | 1.70x | 0.037 |
| 62500 | 0.162 | 0.079 | 2.05x | 0.046 |
| 140625 | 0.170 | 0.093 | 1.82x | 0.082 |

## Terrain Clusters (No Shadows / Main View) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **2732 ms** (8118 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.173 | 17.188 | 17.766 | 0.27 | 8.83 | -- | 4.05 | 15.27 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.182 | 17.250 | 17.758 | 0.27 | 8.84 | -- | 4.04 | 15.32 |
| clusters | 4500000 | 0/35157 | 0 | -- | 0.120 | 10.444 | 11.643 | 0.24 | 2.82 | 0.38 | 3.90 | 9.34 |
| clusters + occlusion | 4500000 | 0/35157 | 0 | 477/2154 (e1666 l33) | 0.103 | 10.487 | 11.415 | 0.25 | 2.49 | 0.59 | 3.84 | 9.15 |

### Terrain bounds per 128 triangles (CPU p50)

| EPOS-14 scan (ns) | Bounding sphere (ns) | Normal cone (ns) |
| ---: | ---: | ---: |
| 1236.7 | 2514.1 | 9536.3 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.067 | 0.042 | 1.59x | 0.031 |
| 62500 | 0.163 | 0.105 | 1.56x | 0.034 |
| 140625 | 0.420 | 0.237 | 1.77x | 0.082 |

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
| `terrain_no_shadows.modes[0].cpu_ms_p95` | `0.224` |
| `terrain_no_shadows.modes[0].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[0].features.clusters` | `false` |
| `terrain_no_shadows.modes[0].features.occlusion` | `false` |
| `terrain_no_shadows.modes[0].features.retained_table` | `true` |
| `terrain_no_shadows.modes[0].features.shadows` | `false` |
| `terrain_no_shadows.modes[0].frames` | `48` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.contact` | `0.546` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.gtao` | `1.523` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.prepass_late` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.pyramid` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[0].occlusion_stats.candidates` | `0` |
| `terrain_no_shadows.modes[0].occlusion_stats.early_drawn` | `0` |
| `terrain_no_shadows.modes[0].occlusion_stats.late_drawn` | `0` |
| `terrain_no_shadows.modes[0].occlusion_stats.skipped` | `0` |
| `terrain_no_shadows.modes[0].wall_fps` | `58.3` |
| `terrain_no_shadows.modes[0].warmup` | `30` |
| `terrain_no_shadows.modes[1].cpu_ms_p95` | `0.268` |
| `terrain_no_shadows.modes[1].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[1].features.clusters` | `false` |
| `terrain_no_shadows.modes[1].features.occlusion` | `false` |
| `terrain_no_shadows.modes[1].features.retained_table` | `false` |
| `terrain_no_shadows.modes[1].features.shadows` | `false` |
| `terrain_no_shadows.modes[1].frames` | `48` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.contact` | `0.549` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.gtao` | `1.522` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.prepass_late` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.pyramid` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[1].occlusion_stats.candidates` | `0` |
| `terrain_no_shadows.modes[1].occlusion_stats.early_drawn` | `0` |
| `terrain_no_shadows.modes[1].occlusion_stats.late_drawn` | `0` |
| `terrain_no_shadows.modes[1].occlusion_stats.skipped` | `0` |
| `terrain_no_shadows.modes[1].wall_fps` | `57.9` |
| `terrain_no_shadows.modes[1].warmup` | `30` |
| `terrain_no_shadows.modes[2].cpu_ms_p95` | `0.25` |
| `terrain_no_shadows.modes[2].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[2].features.clusters` | `true` |
| `terrain_no_shadows.modes[2].features.occlusion` | `false` |
| `terrain_no_shadows.modes[2].features.retained_table` | `true` |
| `terrain_no_shadows.modes[2].features.shadows` | `false` |
| `terrain_no_shadows.modes[2].frames` | `48` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.contact` | `0.542` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.gtao` | `1.392` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.prepass_late` | `null` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.pyramid` | `null` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[2].occlusion_stats.candidates` | `0` |
| `terrain_no_shadows.modes[2].occlusion_stats.early_drawn` | `0` |
| `terrain_no_shadows.modes[2].occlusion_stats.late_drawn` | `0` |
| `terrain_no_shadows.modes[2].occlusion_stats.skipped` | `0` |
| `terrain_no_shadows.modes[2].wall_fps` | `93.7` |
| `terrain_no_shadows.modes[2].warmup` | `30` |
| `terrain_no_shadows.modes[3].cpu_ms_p95` | `0.247` |
| `terrain_no_shadows.modes[3].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[3].features.clusters` | `true` |
| `terrain_no_shadows.modes[3].features.occlusion` | `true` |
| `terrain_no_shadows.modes[3].features.retained_table` | `true` |
| `terrain_no_shadows.modes[3].features.shadows` | `false` |
| `terrain_no_shadows.modes[3].frames` | `48` |
| `terrain_no_shadows.modes[3].gpu_ms_p50.contact` | `0.54` |
| `terrain_no_shadows.modes[3].gpu_ms_p50.gtao` | `1.372` |
| `terrain_no_shadows.modes[3].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[3].wall_fps` | `94.8` |
| `terrain_no_shadows.modes[3].warmup` | `30` |
| `terrain_no_shadows.shadows` | `false` |

## `terrain_shadows`

| Field | Value |
| --- | ---: |
| `terrain_shadows.cluster_micro[0].simd_level` | `"AVX2 x8"` |
| `terrain_shadows.cluster_micro[1].simd_level` | `"AVX2 x8"` |
| `terrain_shadows.cluster_micro[2].simd_level` | `"AVX2 x8"` |
| `terrain_shadows.cluster_triangles` | `128` |
| `terrain_shadows.modes[0].cpu_ms_p95` | `0.289` |
| `terrain_shadows.modes[0].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[0].features.clusters` | `false` |
| `terrain_shadows.modes[0].features.occlusion` | `false` |
| `terrain_shadows.modes[0].features.retained_table` | `true` |
| `terrain_shadows.modes[0].features.shadows` | `true` |
| `terrain_shadows.modes[0].frames` | `48` |
| `terrain_shadows.modes[0].gpu_ms_p50.contact` | `0.547` |
| `terrain_shadows.modes[0].gpu_ms_p50.gtao` | `1.504` |
| `terrain_shadows.modes[0].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_shadows.modes[0].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_shadows.modes[0].gpu_ms_p50.prepass_late` | `null` |
| `terrain_shadows.modes[0].gpu_ms_p50.pyramid` | `null` |
| `terrain_shadows.modes[0].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[0].occlusion_stats.candidates` | `0` |
| `terrain_shadows.modes[0].occlusion_stats.early_drawn` | `0` |
| `terrain_shadows.modes[0].occlusion_stats.late_drawn` | `0` |
| `terrain_shadows.modes[0].occlusion_stats.skipped` | `0` |
| `terrain_shadows.modes[0].wall_fps` | `43.4` |
| `terrain_shadows.modes[0].warmup` | `30` |
| `terrain_shadows.modes[1].cpu_ms_p95` | `0.261` |
| `terrain_shadows.modes[1].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[1].features.clusters` | `false` |
| `terrain_shadows.modes[1].features.occlusion` | `false` |
| `terrain_shadows.modes[1].features.retained_table` | `false` |
| `terrain_shadows.modes[1].features.shadows` | `true` |
| `terrain_shadows.modes[1].frames` | `48` |
| `terrain_shadows.modes[1].gpu_ms_p50.contact` | `0.547` |
| `terrain_shadows.modes[1].gpu_ms_p50.gtao` | `1.513` |
| `terrain_shadows.modes[1].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.prepass_late` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.pyramid` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[1].occlusion_stats.candidates` | `0` |
| `terrain_shadows.modes[1].occlusion_stats.early_drawn` | `0` |
| `terrain_shadows.modes[1].occlusion_stats.late_drawn` | `0` |
| `terrain_shadows.modes[1].occlusion_stats.skipped` | `0` |
| `terrain_shadows.modes[1].wall_fps` | `43.2` |
| `terrain_shadows.modes[1].warmup` | `30` |
| `terrain_shadows.modes[2].cpu_ms_p95` | `0.266` |
| `terrain_shadows.modes[2].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[2].features.clusters` | `true` |
| `terrain_shadows.modes[2].features.occlusion` | `false` |
| `terrain_shadows.modes[2].features.retained_table` | `true` |
| `terrain_shadows.modes[2].features.shadows` | `true` |
| `terrain_shadows.modes[2].frames` | `48` |
| `terrain_shadows.modes[2].gpu_ms_p50.contact` | `0.542` |
| `terrain_shadows.modes[2].gpu_ms_p50.gtao` | `1.394` |
| `terrain_shadows.modes[2].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_shadows.modes[2].gpu_ms_p50.prepass_late` | `null` |
| `terrain_shadows.modes[2].gpu_ms_p50.pyramid` | `null` |
| `terrain_shadows.modes[2].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[2].occlusion_stats.candidates` | `0` |
| `terrain_shadows.modes[2].occlusion_stats.early_drawn` | `0` |
| `terrain_shadows.modes[2].occlusion_stats.late_drawn` | `0` |
| `terrain_shadows.modes[2].occlusion_stats.skipped` | `0` |
| `terrain_shadows.modes[2].wall_fps` | `91.0` |
| `terrain_shadows.modes[2].warmup` | `30` |
| `terrain_shadows.modes[3].cpu_ms_p95` | `0.322` |
| `terrain_shadows.modes[3].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[3].features.clusters` | `true` |
| `terrain_shadows.modes[3].features.occlusion` | `true` |
| `terrain_shadows.modes[3].features.retained_table` | `true` |
| `terrain_shadows.modes[3].features.shadows` | `true` |
| `terrain_shadows.modes[3].frames` | `48` |
| `terrain_shadows.modes[3].gpu_ms_p50.contact` | `0.546` |
| `terrain_shadows.modes[3].gpu_ms_p50.gtao` | `1.381` |
| `terrain_shadows.modes[3].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[3].wall_fps` | `86.1` |
| `terrain_shadows.modes[3].warmup` | `30` |
| `terrain_shadows.shadows` | `true` |
