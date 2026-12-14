# Vela Benchmark Results (2026-12-15 · `1ded37c`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `1ded37c` (`1ded37c01f8eb7b0145f6dae7e75180c08dfdee17cce19b2ecdfd76741cfa2f5`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.503 | 2.704 | 5.475 | -- | -- | -- | -- | -- | 1.70 | -- | 1.70 | 330.2 |
| 1: CSM Uncached (4x2K) | 1.059 | 4.002 | 7.045 | 1.46 | -- | -- | -- | -- | 0.95 | -- | 1.47 | 215.8 |
| 1+2: CSM + Shadow Cache | 0.459 | 2.300 | 5.230 | 0.24 | -- | -- | -- | -- | 0.98 | -- | 0.30 | 353.1 |
| 1-3: + HDR + Prepass Split | 0.465 | 2.801 | 5.548 | 0.37 | 0.68 | -- | -- | -- | 0.98 | 0.49 | 2.51 | 302.9 |
| 1-5: + GTAO/Bent + Contact | 0.504 | 4.264 | 6.999 | 0.82 | 0.68 | -- | 1.41 | 1.01 | 2.22 | 1.18 | 7.28 | 209.4 |
| 1-6: FULL + F+ Lights | 0.523 | 4.126 | 7.327 | 0.23 | 0.69 | 0.56 | 1.24 | 1.05 | 2.14 | 1.29 | 6.01 | 206.9 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 286720 | 0.548 | 4.182 | 6.963 | 0.23 | 0.70 | -- | 2.16 | 6.05 | 204.7 | -- |
| ab: no retained table | 4521440 | 1.238 | 5.089 | 7.397 | 0.86 | 0.70 | -- | 2.12 | 6.60 | 177.8 | -- |
| ab: 512 mesh edits/frame | 4521440 | 1.004 | 4.707 | 7.551 | 0.86 | 0.70 | -- | 2.09 | 6.65 | 186.9 | -- |
| ab: clusters | 286720 | 0.566 | 5.183 | 7.828 | 0.25 | 0.76 | -- | 1.18 | 5.33 | 174.8 | -- |
| ab: clusters + occlusion | 286720 | 0.574 | 4.490 | 7.683 | 0.25 | 0.21 | 0.31 | 0.73 | 4.78 | 187.5 | 17505/20470 |

### Garden CPU & SIMD Micro-benchmarks (56518 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.158 ms | 0.095 ms | 1.66x |
| `simd::cull_boxes_slabs` (4x) | 0.348 ms | 0.134 ms | 2.59x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.163 ms | 0.033 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.308 ms | 0.320 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 5.72 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41578 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.048 | 8.553 | 10.932 | 1.98 | 2.91 | -- | 3.36 | 10.86 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.050 | 8.438 | 10.690 | 1.94 | 2.90 | -- | 3.35 | 10.82 |
| clusters | 0 | 0/41578 | 0 | -- | 0.064 | 2.893 | 3.312 | 0.06 | 0.22 | -- | 0.45 | 2.21 |
| clusters + occlusion | 0 | 0/41578 | 0 | 281/1820 (e1389 l25) | 0.067 | 2.904 | 3.396 | 0.06 | 0.18 | 0.21 | 0.42 | 2.17 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41578 | 0.045 | 0.044 | 1.02x | 0.069 |
| 62500 | 0.064 | 0.063 | 1.02x | 0.103 |
| 140625 | 0.142 | 0.140 | 1.02x | 0.233 |

## Terrain Clusters (No Shadows / Main View) (4500000 tris, 41578 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.044 | 6.446 | 6.855 | -- | 2.96 | -- | 3.45 | 8.43 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.045 | 6.364 | 6.750 | -- | 2.96 | -- | 3.42 | 8.27 |
| clusters | 0 | 0/41578 | 0 | -- | 0.056 | 2.564 | 2.943 | -- | 0.21 | -- | 0.59 | 2.57 |
| clusters + occlusion | 0 | 0/41578 | 0 | 281/1820 (e1389 l25) | 0.054 | 2.574 | 2.761 | -- | 0.17 | 0.38 | 0.81 | 2.59 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41578 | 0.045 | 0.044 | 1.02x | 0.069 |
| 62500 | 0.066 | 0.065 | 1.02x | 0.103 |
| 140625 | 0.146 | 0.143 | 1.02x | 0.233 |
