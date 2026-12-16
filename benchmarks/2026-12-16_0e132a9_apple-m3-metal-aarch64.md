# Vela Benchmark Results (2026-12-16 · `0e132a9`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `0e132a9` (`0e132a94bb97dc68031abc86d25b29dd2646869dbaa18c4334252f3bf22540e1`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.259 | 20.816 | 21.465 | -- | -- | -- | -- | -- | 17.56 | -- | 18.09 | 47.3 |
| 1: CSM Uncached (4x2K) | 4.335 | 41.718 | 43.944 | 27.31 | -- | -- | -- | -- | 19.68 | -- | 48.19 | 23.7 |
| 1+2: CSM + Shadow Cache | 1.821 | 32.110 | 33.741 | 15.08 | -- | -- | -- | -- | 20.85 | -- | 36.74 | 31.1 |
| 1-3: + HDR + Prepass Split | 1.844 | 17.923 | 19.100 | 15.15 | 6.34 | -- | -- | -- | 0.78 | -- | 22.73 | 55.2 |
| 1-5: + GTAO/Bent + Contact | 1.741 | 18.993 | 19.690 | 15.18 | 6.29 | -- | 1.20 | 0.66 | 2.02 | -- | 24.24 | 53.2 |
| 1-6: FULL + F+ Lights | 1.747 | 19.518 | 20.610 | 15.22 | 6.30 | 1.64 | 1.23 | 0.14 | 2.74 | -- | 25.89 | 51.2 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 1.343 | 20.345 | 20.545 | 15.35 | 10.94 | -- | -- | 29.30 | 50.2 | -- |
| ab: no retained table | 7623280 | 2.393 | 21.499 | 22.189 | 14.64 | 10.91 | -- | 3.05 | 29.38 | 46.7 | -- |
| ab: 512 mesh edits/frame | 758288 | 1.487 | 20.494 | 20.699 | 15.30 | 10.92 | -- | -- | 29.23 | 49.8 | -- |
| ab: clusters | 641776 | 1.705 | 21.473 | 22.488 | 14.96 | 8.84 | 1.04 | 5.68 | 27.16 | 46.9 | -- |
| ab: clusters + occlusion | 641776 | 1.743 | 19.353 | 20.090 | 15.64 | 6.38 | 1.22 | 2.00 | 25.41 | 51.8 | 21860/38592 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.269 ms | 0.157 ms | 1.71x |
| `simd::cull_boxes_slabs` (4x) | 0.599 ms | 0.189 ms | 3.17x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.260 ms | 0.100 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.926 ms | 0.956 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.99 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.083 | 5.888 | 7.220 | 1.96 | 2.45 | -- | 1.87 | 5.53 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.056 | 5.725 | 6.599 | 1.88 | 2.41 | -- | -- | 5.30 |
| clusters | 0 | 0/41686 | 0 | -- | 0.096 | 2.781 | 3.782 | 0.41 | 0.20 | 0.19 | 1.47 | 2.02 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.072 | 2.965 | 3.466 | 0.38 | 0.17 | 0.26 | 1.71 | 1.78 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.043 | 0.043 | 1.00x | 0.063 |
| 62500 | 0.064 | 0.063 | 1.02x | 0.093 |
| 140625 | 0.141 | 0.140 | 1.01x | 0.069 |
