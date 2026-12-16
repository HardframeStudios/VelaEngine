# Vela Benchmark Results (2026-12-16 · `bd4e7cb`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `bd4e7cb` (`bd4e7cb18d22951f5f2dc023e0adc100d0b69d01eec109db2087bc5289a0f5fa`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.972 | 20.461 | 20.799 | -- | -- | -- | -- | -- | 17.55 | -- | 18.09 | 48.4 |
| 1: CSM Uncached (4x2K) | 4.010 | 40.881 | 42.089 | 26.99 | -- | -- | -- | -- | 19.50 | -- | 47.84 | 24.2 |
| 1+2: CSM + Shadow Cache | 1.753 | 34.797 | 37.682 | 15.29 | -- | -- | -- | -- | 23.06 | -- | 39.49 | 28.2 |
| 1-3: + HDR + Prepass Split | 1.615 | 19.573 | 21.106 | 15.38 | 7.20 | -- | -- | -- | 0.80 | -- | 24.61 | 50.9 |
| 1-5: + GTAO/Bent + Contact | 1.650 | 20.910 | 22.080 | 15.57 | 7.51 | -- | 1.25 | 0.65 | 1.96 | -- | 26.38 | 47.7 |
| 1-6: FULL + F+ Lights | 1.676 | 21.255 | 23.235 | 15.86 | 7.34 | 1.64 | 1.23 | 0.16 | 2.34 | -- | 28.20 | 46.7 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 1.649 | 23.548 | 27.784 | 18.04 | 12.18 | -- | 4.85 | 35.53 | 41.0 | -- |
| ab: no retained table | 7623280 | 2.461 | 23.609 | 25.317 | 17.14 | 12.05 | -- | 4.36 | 33.16 | 42.1 | -- |
| ab: 512 mesh edits/frame | 758288 | 2.575 | 24.309 | 26.695 | 18.07 | 12.72 | -- | 3.97 | 35.10 | 40.3 | -- |
| ab: clusters | 641776 | 1.623 | 23.375 | 25.606 | 15.04 | 9.28 | 1.04 | 5.97 | 29.72 | 43.4 | -- |
| ab: clusters + occlusion | 641776 | 1.480 | 18.924 | 19.240 | 15.57 | 6.42 | 1.29 | 1.97 | 25.95 | 53.9 | 21860/38592 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.265 ms | 0.157 ms | 1.69x |
| `simd::cull_boxes_slabs` (4x) | 0.602 ms | 0.190 ms | 3.16x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.241 ms | 0.100 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.924 ms | 0.932 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.77 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.067 | 6.223 | 8.490 | 1.92 | 2.46 | -- | 1.75 | 5.61 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.049 | 5.785 | 7.538 | 1.87 | 2.43 | -- | 1.61 | 5.49 |
| clusters | 0 | 0/41686 | 0 | -- | 0.091 | 2.873 | 4.129 | 0.41 | 0.20 | 0.19 | 1.50 | 2.07 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.073 | 2.990 | 3.660 | 0.38 | 0.17 | 0.27 | 0.98 | 1.80 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.047 | 0.044 | 1.07x | 0.066 |
| 62500 | 0.071 | 0.068 | 1.04x | 0.097 |
| 140625 | 0.149 | 0.145 | 1.03x | 0.069 |
