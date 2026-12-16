# Vela Benchmark Results (2026-12-16 · `457c6cb`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `457c6cb` (`457c6cbf694691dd9b252a92bcab32a62c8fa26499b313288dbee0c32852ad43`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.494 | 22.600 | 24.438 | -- | -- | -- | -- | -- | 18.47 | -- | 19.12 | 43.7 |
| 1: CSM Uncached (4x2K) | 4.522 | 44.254 | 48.311 | 28.22 | -- | -- | -- | -- | 20.79 | -- | 50.62 | 22.3 |
| 1+2: CSM + Shadow Cache | 1.862 | 32.427 | 35.122 | 15.49 | -- | -- | -- | -- | 20.83 | -- | 37.54 | 30.6 |
| 1-3: + HDR + Prepass Split | 1.941 | 18.608 | 21.107 | 15.55 | 6.36 | -- | -- | -- | 0.75 | -- | 23.64 | 52.5 |
| 1-5: + GTAO/Bent + Contact | 1.729 | 19.279 | 20.078 | 15.56 | 6.27 | -- | 1.21 | 0.66 | 2.05 | -- | 25.38 | 52.4 |
| 1-6: FULL + F+ Lights | 1.833 | 20.316 | 23.290 | 15.56 | 6.34 | 1.64 | 1.23 | 0.14 | 2.56 | -- | 26.69 | 48.2 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 1.370 | 20.521 | 21.961 | 15.34 | 11.01 | -- | 3.51 | 29.68 | 48.3 | -- |
| ab: no retained table | 7623280 | 2.405 | 21.547 | 22.144 | 15.26 | 10.94 | -- | 3.01 | 29.21 | 46.8 | -- |
| ab: 512 mesh edits/frame | 758288 | 1.483 | 20.516 | 20.668 | 15.34 | 10.90 | -- | -- | 29.23 | 49.9 | -- |
| ab: clusters | 641776 | 1.670 | 21.527 | 21.852 | 15.28 | 8.78 | 1.32 | 5.17 | 27.21 | 47.1 | -- |
| ab: clusters + occlusion | 641776 | 1.725 | 19.571 | 20.102 | 15.90 | 6.39 | 1.64 | -- | 26.54 | 52.0 | 21860/38592 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.268 ms | 0.144 ms | 1.86x |
| `simd::cull_boxes_slabs` (4x) | 0.584 ms | 0.186 ms | 3.14x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.283 ms | 0.087 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.856 ms | 0.919 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.45 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.041 | 5.647 | 6.631 | 1.86 | 2.37 | -- | -- | 5.38 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.043 | 5.656 | 6.148 | 1.86 | 2.37 | -- | -- | 5.39 |
| clusters | 0 | 0/41686 | 0 | -- | 0.070 | 2.641 | 3.231 | 0.32 | 0.19 | 0.21 | -- | 1.98 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.071 | 2.906 | 3.349 | 0.40 | 0.16 | 0.29 | -- | 1.79 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.042 | 0.043 | 0.97x | 0.063 |
| 62500 | 0.064 | 0.063 | 1.02x | 0.093 |
| 140625 | 0.141 | 0.140 | 1.01x | 0.068 |
