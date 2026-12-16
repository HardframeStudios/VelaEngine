# Vela Benchmark Results (2026-12-16 · `303fbe3`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `303fbe3` (`303fbe3115986d102dd8dc1a6c98a63bd191480012bffab6ffc92e2f2425fdb1`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.696 | 22.095 | 23.010 | -- | -- | -- | -- | -- | 18.30 | -- | 18.93 | 44.9 |
| 1: CSM Uncached (4x2K) | 5.032 | 44.113 | 46.009 | 27.55 | -- | -- | -- | -- | 20.69 | -- | 49.82 | 22.4 |
| 1+2: CSM + Shadow Cache | 2.337 | 33.940 | 36.442 | 15.50 | -- | -- | -- | -- | 22.03 | -- | 38.65 | 29.3 |
| 1-3: + HDR + Prepass Split | 2.460 | 18.790 | 19.878 | 15.49 | 6.34 | -- | -- | -- | 0.69 | -- | 23.43 | 53.0 |
| 1-5: + GTAO/Bent + Contact | 2.366 | 19.857 | 21.688 | 15.54 | 6.31 | -- | 1.20 | 0.66 | -- | -- | 24.83 | 49.5 |
| 1-6: FULL + F+ Lights | 2.373 | 20.297 | 22.698 | 15.59 | 6.32 | 1.64 | 1.23 | 0.14 | 2.74 | -- | 26.56 | 48.4 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 1.870 | 20.782 | 21.989 | 14.79 | 10.98 | -- | 2.92 | 29.33 | 48.1 | -- |
| ab: no retained table | 7623280 | 3.226 | 22.719 | 24.783 | 15.05 | 11.12 | -- | 2.95 | 29.72 | 43.5 | -- |
| ab: 512 mesh edits/frame | 758288 | 2.061 | 21.113 | 22.163 | 15.22 | 10.93 | -- | 2.78 | 29.28 | 47.7 | -- |
| ab: clusters | 641776 | 2.499 | 22.422 | 24.286 | 15.32 | 8.97 | 1.32 | -- | 27.90 | 43.8 | -- |
| ab: clusters + occlusion | 641776 | 2.282 | 20.136 | 23.559 | 15.91 | 6.47 | 1.50 | 2.34 | 26.65 | 48.6 | 21860/38592 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.276 ms | 0.150 ms | 1.84x |
| `simd::cull_boxes_slabs` (4x) | 0.590 ms | 0.180 ms | 3.28x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.277 ms | 0.100 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.925 ms | 0.949 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.81 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.045 | 5.690 | 6.954 | 1.87 | 2.39 | -- | 2.05 | 5.22 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.042 | 5.682 | 6.337 | 1.85 | 2.37 | -- | 1.76 | 5.19 |
| clusters | 0 | 0/41686 | 0 | -- | 0.070 | 2.660 | 3.465 | 0.42 | 0.19 | 0.22 | 1.51 | 2.04 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.079 | 2.986 | 3.742 | 0.41 | 0.17 | 0.29 | 1.11 | 1.80 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.044 | 0.042 | 1.03x | 0.064 |
| 62500 | 0.065 | 0.064 | 1.01x | 0.095 |
| 140625 | 0.147 | 0.145 | 1.01x | 0.082 |
