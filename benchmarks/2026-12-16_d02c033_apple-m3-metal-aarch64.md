# Vela Benchmark Results (2026-12-16 · `d02c033`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `d02c033` (`d02c033503357952827979457a4acf2581a65bc9b08d825c05ae6ebe2c202e65`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 2.075 | 17.113 | 18.758 | -- | -- | -- | -- | -- | 12.64 | -- | 0.57 | 56.8 |
| 1: CSM Uncached (4x2K) | 4.448 | 57.184 | 61.792 | 57.14 | -- | -- | -- | -- | 14.60 | -- | 59.35 | 17.3 |
| 1+2: CSM + Shadow Cache | 2.282 | 34.466 | 42.269 | 29.87 | -- | -- | -- | -- | 15.30 | -- | 30.98 | 28.2 |
| 1-3: + HDR + Prepass Split | 2.298 | 26.942 | 28.664 | 29.02 | 6.33 | -- | -- | -- | 1.19 | -- | 38.90 | 37.1 |
| 1-5: + GTAO/Bent + Contact | 2.193 | 27.967 | 29.291 | 28.83 | 6.31 | -- | 1.26 | 0.69 | -- | -- | 40.58 | 35.9 |
| 1-6: FULL + F+ Lights | 2.211 | 28.665 | 29.824 | 28.92 | 6.48 | 1.64 | 1.28 | 0.66 | 2.76 | -- | 41.76 | 35.5 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 1006672 | 1.762 | 28.507 | 29.811 | 26.61 | 8.63 | -- | -- | 37.40 | 35.1 | -- |
| ab: no retained table | 7623280 | 2.764 | 29.749 | 31.235 | 26.48 | 8.63 | -- | 4.67 | 37.45 | 33.5 | -- |
| ab: 512 mesh edits/frame | 7605520 | 3.057 | 36.686 | 44.511 | 32.32 | 9.87 | -- | 5.79 | 47.90 | 27.5 | -- |
| ab: clusters | 1006672 | 4.490 | 40.110 | 46.323 | 37.25 | 10.12 | 2.99 | 5.70 | 54.21 | 24.4 | -- |
| ab: clusters + occlusion | 1006672 | 2.982 | 34.779 | 49.255 | 35.21 | 8.14 | 1.31 | 3.15 | 49.25 | 27.2 | 20392/33968 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.414 ms | 0.222 ms | 1.86x |
| `simd::cull_boxes_slabs` (4x) | 0.884 ms | 0.262 ms | 3.37x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.318 ms | 0.200 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.583 ms | 1.602 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.90 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.047 | 7.156 | 9.578 | 1.97 | 2.46 | -- | 1.45 | 6.96 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.049 | 8.533 | 11.697 | 2.55 | 3.03 | -- | 2.16 | 8.94 |
| clusters | 0 | 0/41686 | 0 | -- | 0.069 | 4.866 | 7.699 | 0.23 | 0.30 | 0.43 | 2.54 | 5.06 |
| clusters + occlusion | 0 | 0/41686 | 0 | 305/1753 (e1319 l24) | 0.084 | 4.249 | 6.569 | 0.21 | 0.20 | 0.40 | 1.95 | 3.28 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.058 | 0.060 | 0.96x | 0.085 |
| 62500 | 0.079 | 0.079 | 1.00x | 0.135 |
| 140625 | 0.207 | 0.210 | 0.98x | 0.075 |
