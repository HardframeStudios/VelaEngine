# Vela Benchmark Results (2026-12-15 · `e3ae5a2`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `e3ae5a2` (`e3ae5a23e04acf875be318e26b51c66c73291b22931749e5b537c56116dcda52`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.368 | 1.866 | 4.580 | -- | -- | -- | -- | -- | 3.10 | -- | 3.10 | 401.0 |
| 1: CSM Uncached (4x2K) | 0.967 | 3.812 | 4.188 | 1.46 | -- | -- | -- | -- | 0.93 | -- | 2.37 | 254.1 |
| 1+2: CSM + Shadow Cache | 0.432 | 2.215 | 2.663 | 0.24 | -- | -- | -- | -- | 0.97 | -- | 0.24 | 428.1 |
| 1-3: + HDR + Prepass Split | 0.436 | 2.140 | 2.530 | 0.28 | 0.56 | -- | -- | -- | 1.01 | -- | 0.84 | 444.4 |
| 1-5: + GTAO/Bent + Contact | 0.447 | 3.591 | 3.989 | 0.30 | 0.56 | -- | 1.23 | 0.72 | 1.92 | -- | 2.80 | 269.4 |
| 1-6: FULL + F+ Lights | 0.460 | 3.800 | 4.253 | 0.23 | 0.58 | 0.53 | 1.24 | 0.75 | 2.32 | -- | 3.36 | 256.2 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 286720 | 0.466 | 3.809 | 4.310 | 0.23 | 0.58 | -- | 2.31 | 3.35 | 252.5 | -- |
| ab: no retained table | 4521440 | 1.045 | 4.443 | 4.892 | 0.76 | 0.61 | -- | -- | 3.92 | 218.9 | -- |
| ab: 512 mesh edits/frame | 334832 | 0.510 | 3.942 | 4.312 | 0.23 | 0.58 | -- | 2.49 | 3.46 | 247.0 | -- |
| ab: clusters | 286720 | 0.489 | 4.441 | 4.852 | 0.67 | 0.62 | 0.63 | 2.44 | 4.85 | 218.7 | -- |
| ab: clusters + occlusion | 286720 | 0.502 | 4.181 | 4.661 | 0.26 | 0.17 | 0.38 | 2.25 | 3.62 | 231.4 | 17009/19849 |

### Garden CPU & SIMD Micro-benchmarks (56518 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.143 ms | 0.085 ms | 1.68x |
| `simd::cull_boxes_slabs` (4x) | 0.336 ms | 0.100 ms | 3.37x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.167 ms | 0.039 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.295 ms | 0.303 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.30 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41578 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.043 | 6.013 | 7.973 | 1.86 | 2.36 | -- | 1.66 | 5.56 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.044 | 6.015 | 7.829 | 1.86 | 2.34 | -- | 0.67 | 5.51 |
| clusters | 0 | 0/41578 | 0 | -- | 0.058 | 2.556 | 3.054 | 0.06 | 0.17 | 0.31 | 1.64 | 1.83 |
| clusters + occlusion | 0 | 0/41578 | 0 | 281/1820 (e1389 l25) | 0.058 | 2.683 | 3.374 | 0.06 | 0.14 | 0.31 | 0.97 | 1.74 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41578 | 0.043 | 0.043 | 1.02x | 0.063 |
| 62500 | 0.067 | 0.065 | 1.03x | 0.095 |
| 140625 | 0.148 | 0.143 | 1.03x | 0.119 |

## Terrain Clusters (No Shadows / Main View) (4500000 tris, 41578 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.039 | 4.125 | 4.818 | -- | 2.33 | -- | 1.86 | 3.50 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.040 | 4.087 | 4.549 | -- | 2.34 | -- | 1.61 | 3.58 |
| clusters | 0 | 0/41578 | 0 | -- | 0.048 | 2.253 | 2.746 | -- | 0.16 | 0.38 | -- | 1.82 |
| clusters + occlusion | 0 | 0/41578 | 0 | 281/1820 (e1389 l25) | 0.050 | 2.504 | 2.935 | -- | 0.14 | 0.49 | 1.29 | 1.66 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41578 | 0.043 | 0.043 | 1.01x | 0.063 |
| 62500 | 0.067 | 0.067 | 0.99x | 0.095 |
| 140625 | 0.147 | 0.143 | 1.03x | 0.121 |
