# Vela Benchmark Results (2026-12-16 · `745ac24`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `745ac24` (`745ac24e7e1a5480bdaa3a78a97c220b96d686adf717ee9a1b9f0ad5fcb8f2f6`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.764 | 22.137 | 23.594 | -- | -- | -- | -- | -- | 17.72 | -- | 18.44 | 44.6 |
| 1: CSM Uncached (4x2K) | 4.756 | 42.272 | 44.636 | 27.45 | -- | -- | -- | -- | 19.61 | -- | 48.65 | 23.3 |
| 1+2: CSM + Shadow Cache | 2.302 | 40.539 | 66.882 | 18.46 | -- | -- | -- | -- | 26.56 | -- | 46.31 | 21.6 |
| 1-3: + HDR + Prepass Split | 3.327 | 21.627 | 25.120 | 16.48 | 7.14 | -- | -- | -- | 0.73 | -- | 25.42 | 45.0 |
| 1-5: + GTAO/Bent + Contact | 3.850 | 24.994 | 38.629 | 18.00 | 7.50 | -- | 1.50 | 0.82 | 3.37 | -- | 30.14 | 35.9 |
| 1-6: FULL + F+ Lights | 5.514 | 32.982 | 51.741 | 20.65 | 9.74 | 2.17 | 1.77 | 0.23 | 4.29 | -- | 38.10 | 29.4 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 2.464 | 26.522 | 42.687 | 18.54 | 13.43 | -- | 3.92 | 37.35 | 34.7 | -- |
| ab: no retained table | 7623280 | 3.754 | 26.922 | 30.117 | 17.52 | 13.29 | -- | 3.86 | 34.72 | 36.5 | -- |
| ab: 512 mesh edits/frame | 758288 | 4.682 | 26.729 | 38.568 | 16.65 | 12.48 | -- | 4.60 | 32.68 | 33.6 | -- |
| ab: clusters | 641776 | 2.933 | 27.311 | 28.891 | 17.84 | 10.77 | 1.77 | 6.37 | 33.72 | 36.5 | -- |
| ab: clusters + occlusion | 641776 | 2.518 | 21.588 | 25.436 | 16.65 | 6.91 | 1.82 | 2.21 | 28.19 | 45.2 | 21860/38592 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.414 ms | 0.222 ms | 1.86x |
| `simd::cull_boxes_slabs` (4x) | 0.843 ms | 0.260 ms | 3.24x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.254 ms | 0.149 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.299 ms | 1.323 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.49 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.043 | 6.115 | 7.649 | 1.93 | 2.44 | -- | -- | 5.76 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.043 | 6.057 | 7.639 | 1.93 | 2.43 | -- | -- | 5.65 |
| clusters | 0 | 0/41686 | 0 | -- | 0.062 | 2.912 | 3.767 | 0.14 | 0.22 | 0.25 | -- | 2.27 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.070 | 3.600 | 4.811 | 0.19 | 0.22 | 0.39 | -- | 2.59 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.049 | 0.049 | 1.00x | 0.072 |
| 62500 | 0.065 | 0.064 | 1.01x | 0.102 |
| 140625 | 0.159 | 0.159 | 1.00x | 0.070 |
