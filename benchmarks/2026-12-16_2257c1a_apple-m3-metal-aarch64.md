# Vela Benchmark Results (2026-12-16 · `2257c1a`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `2257c1a` (`2257c1a3abc06958e550aceab5f1dbca08090de0621c7c9eb8c81d9b522078ea`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.414 | 30.350 | 34.999 | -- | -- | -- | -- | -- | 21.18 | -- | 23.32 | 32.7 |
| 1: CSM Uncached (4x2K) | 4.600 | 53.599 | 57.702 | 40.42 | -- | -- | -- | -- | 24.50 | -- | 67.95 | 18.5 |
| 1+2: CSM + Shadow Cache | 1.671 | 39.276 | 42.817 | 22.92 | -- | -- | -- | -- | 23.05 | -- | 49.96 | 25.5 |
| 1-3: + HDR + Prepass Split | 1.790 | 25.644 | 28.852 | 25.52 | 7.87 | -- | -- | -- | 0.83 | -- | 38.75 | 38.9 |
| 1-5: + GTAO/Bent + Contact | 1.511 | 23.236 | 24.737 | 24.26 | 6.81 | -- | 1.21 | 0.66 | 4.28 | -- | 37.87 | 43.9 |
| 1-6: FULL + F+ Lights | 1.541 | 23.475 | 25.827 | 24.07 | 6.89 | 1.64 | 1.23 | 0.14 | 4.18 | -- | 39.06 | 42.8 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 1.338 | 20.423 | 22.687 | 15.37 | 10.94 | -- | 3.75 | 29.44 | 48.5 | -- |
| ab: no retained table | 7623280 | 2.280 | 21.577 | 22.875 | 15.43 | 10.94 | -- | 3.49 | 29.75 | 45.8 | -- |
| ab: 512 mesh edits/frame | 758288 | 1.489 | 20.586 | 21.944 | 15.37 | 10.93 | -- | 3.73 | 29.42 | 48.2 | -- |
| ab: clusters | 641776 | 1.548 | 25.092 | 27.058 | 23.10 | 9.16 | 4.07 | 5.89 | 41.41 | 39.9 | -- |
| ab: clusters + occlusion | 641776 | 1.606 | 24.128 | 26.810 | 24.87 | 7.17 | 3.75 | 2.22 | 40.64 | 41.8 | 26031/53523 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.265 ms | 0.143 ms | 1.86x |
| `simd::cull_boxes_slabs` (4x) | 0.593 ms | 0.186 ms | 3.19x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.277 ms | 0.100 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.898 ms | 0.904 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.83 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.060 | 5.896 | 7.573 | 1.98 | 2.48 | -- | 1.63 | 5.61 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.046 | 5.708 | 7.097 | 1.87 | 2.41 | -- | 1.81 | 5.43 |
| clusters | 0 | 0/41686 | 0 | -- | 0.081 | 2.782 | 4.428 | 0.38 | 0.20 | 0.19 | 1.41 | 2.01 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.075 | 3.047 | 3.808 | 0.38 | 0.17 | 0.27 | 1.15 | 1.81 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.043 | 0.042 | 1.02x | 0.063 |
| 62500 | 0.063 | 0.062 | 1.02x | 0.093 |
| 140625 | 0.141 | 0.138 | 1.02x | 0.069 |
