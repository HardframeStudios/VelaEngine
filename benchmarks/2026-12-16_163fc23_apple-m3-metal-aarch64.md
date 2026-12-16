# Vela Benchmark Results (2026-12-16 · `163fc23`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `163fc23` (`163fc23a312237dfc7bbb5f5cb84009383737ffa171eab744a545d42e0a9377e`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.900 | 23.125 | 24.870 | -- | -- | -- | -- | -- | 18.13 | -- | 18.77 | 43.3 |
| 1: CSM Uncached (4x2K) | 4.573 | 42.382 | 50.115 | 27.88 | -- | -- | -- | -- | 19.76 | -- | 49.37 | 22.7 |
| 1+2: CSM + Shadow Cache | 2.588 | 39.802 | 47.476 | 17.37 | -- | -- | -- | -- | 25.17 | -- | 43.71 | 25.0 |
| 1-3: + HDR + Prepass Split | 2.106 | 18.960 | 19.933 | 16.00 | 6.38 | -- | -- | -- | -- | -- | 24.34 | 52.8 |
| 1-5: + GTAO/Bent + Contact | 2.834 | 25.753 | 32.811 | 18.19 | 8.20 | -- | 1.70 | 0.81 | 3.09 | -- | 32.15 | 37.4 |
| 1-6: FULL + F+ Lights | 2.275 | 21.530 | 23.813 | 16.09 | 6.67 | 1.71 | 1.28 | 0.16 | 2.60 | -- | 28.27 | 45.6 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 1.835 | 22.054 | 24.044 | 15.78 | 11.51 | -- | 3.75 | 31.00 | 45.1 | -- |
| ab: no retained table | 7623280 | 5.124 | 27.311 | 32.174 | 17.10 | 12.08 | -- | 3.71 | 32.80 | 36.0 | -- |
| ab: 512 mesh edits/frame | 758288 | 2.285 | 24.276 | 28.553 | 17.28 | 11.97 | -- | 5.20 | 33.63 | 41.1 | -- |
| ab: clusters | 641776 | 4.090 | 27.340 | 34.147 | 16.70 | 9.94 | 1.77 | -- | 31.06 | 35.3 | -- |
| ab: clusters + occlusion | 641776 | 2.991 | 22.613 | 25.583 | 16.47 | 6.83 | 2.06 | 2.34 | 28.23 | 43.7 | 21860/38592 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.336 ms | 0.180 ms | 1.86x |
| `simd::cull_boxes_slabs` (4x) | 0.696 ms | 0.207 ms | 3.36x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.260 ms | 0.122 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.118 ms | 1.141 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.97 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.042 | 5.974 | 7.527 | 1.90 | 2.41 | -- | -- | 5.69 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.044 | 6.026 | 7.570 | 1.92 | 2.42 | -- | -- | 5.70 |
| clusters | 0 | 0/41686 | 0 | -- | 0.060 | 2.626 | 3.228 | 0.13 | 0.20 | 0.22 | -- | 1.97 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.063 | 2.699 | 3.514 | 0.13 | 0.17 | 0.29 | -- | 1.85 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.044 | 0.042 | 1.03x | 0.063 |
| 62500 | 0.063 | 0.061 | 1.02x | 0.093 |
| 140625 | 0.140 | 0.138 | 1.02x | 0.069 |
