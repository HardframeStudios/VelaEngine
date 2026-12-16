# Vela Benchmark Results (2026-12-16 · `68497ba`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `68497ba` (`68497ba39ccf30f70e5b3d9377cc77a9251553a0c1693f7ac909b31c4df0529c`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.416 | 16.651 | 19.240 | -- | -- | -- | -- | -- | 12.06 | -- | 0.58 | 57.8 |
| 1: CSM Uncached (4x2K) | 4.103 | 66.661 | 77.932 | 68.72 | -- | -- | -- | -- | 17.37 | -- | 77.23 | 14.6 |
| 1+2: CSM + Shadow Cache | 2.130 | 44.511 | 52.451 | 37.68 | -- | -- | -- | -- | 18.97 | -- | 56.82 | 22.1 |
| 1-3: + HDR + Prepass Split | 2.242 | 32.258 | 38.128 | 36.05 | 7.92 | -- | -- | -- | 1.01 | -- | 47.83 | 30.3 |
| 1-5: + GTAO/Bent + Contact | 2.341 | 35.098 | 39.664 | 37.15 | 7.57 | -- | 1.76 | 0.83 | 2.96 | -- | 51.80 | 28.4 |
| 1-6: FULL + F+ Lights | 2.335 | 35.095 | 40.437 | 36.83 | 8.06 | 1.36 | 1.70 | 0.75 | 3.24 | -- | 52.47 | 28.1 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 1.684 | 33.785 | 38.176 | 32.98 | 9.98 | -- | 5.57 | 49.05 | 29.3 | -- |
| ab: no retained table | 7623280 | 2.770 | 35.559 | 38.518 | 33.03 | 10.27 | -- | 5.17 | 48.74 | 27.8 | -- |
| ab: 512 mesh edits/frame | 758288 | 1.914 | 35.621 | 41.785 | 35.82 | 10.69 | -- | 5.31 | 52.52 | 27.5 | -- |
| ab: clusters | 641776 | 2.406 | 35.772 | 45.162 | 35.42 | 9.58 | 1.54 | 5.49 | 52.71 | 26.8 | -- |
| ab: clusters + occlusion | 641776 | 2.323 | 33.407 | 35.705 | 34.57 | 7.93 | 3.37 | 2.24 | 49.58 | 29.9 | 20392/33968 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.336 ms | 0.180 ms | 1.86x |
| `simd::cull_boxes_slabs` (4x) | 0.728 ms | 0.214 ms | 3.39x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.303 ms | 0.146 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.063 ms | 1.104 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.21 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.048 | 7.165 | 9.685 | 1.98 | 2.48 | -- | 1.66 | 7.18 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.068 | 7.904 | 11.329 | 2.33 | 2.81 | -- | 1.43 | 8.67 |
| clusters | 0 | 0/41686 | 0 | -- | 0.155 | 6.234 | 11.411 | 0.28 | 0.32 | 0.41 | 3.42 | 4.94 |
| clusters + occlusion | 0 | 0/41686 | 0 | 305/1753 (e1319 l24) | 0.107 | 3.934 | 5.838 | 0.17 | 0.18 | 0.35 | 1.45 | 2.54 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.070 | 0.068 | 1.02x | 0.098 |
| 62500 | 0.087 | 0.083 | 1.04x | 0.162 |
| 140625 | 0.244 | 0.197 | 1.24x | 0.080 |
