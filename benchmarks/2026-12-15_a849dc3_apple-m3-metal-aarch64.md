# Vela Benchmark Results (2026-12-15 · `a849dc3`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `a849dc3` (`a849dc34b3e77a0b9965811d7af523515c5182dc76e35b41cba12269113629d6`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.366 | 1.785 | 2.984 | -- | -- | -- | -- | -- | 1.69 | -- | 1.69 | 455.2 |
| 1: CSM Uncached (4x2K) | 0.949 | 3.786 | 4.060 | 1.46 | -- | -- | -- | -- | 0.93 | -- | 2.38 | 257.4 |
| 1+2: CSM + Shadow Cache | 0.429 | 2.201 | 2.384 | 0.23 | -- | -- | -- | -- | 0.95 | -- | 1.19 | 433.6 |
| 1-3: + HDR + Prepass Split | 0.437 | 2.135 | 2.481 | 0.28 | 0.55 | -- | -- | -- | 0.64 | -- | 0.83 | 445.6 |
| 1-5: + GTAO/Bent + Contact | 0.439 | 3.497 | 4.011 | 0.28 | 0.55 | -- | 1.23 | 0.29 | 2.31 | -- | 2.40 | 273.9 |
| 1-6: FULL + F+ Lights | 0.458 | 3.808 | 4.252 | 0.23 | 0.58 | 0.53 | 1.24 | 0.75 | 2.01 | -- | 3.35 | 255.1 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 286720 | 0.463 | 3.815 | 4.273 | 0.23 | 0.58 | -- | 2.04 | 3.36 | 253.6 | -- |
| ab: no retained table | 4521440 | 1.035 | 4.430 | 4.974 | 0.77 | 0.60 | -- | 1.93 | 3.93 | 217.0 | -- |
| ab: 512 mesh edits/frame | 334832 | 0.511 | 3.953 | 4.347 | 0.23 | 0.58 | -- | 2.05 | 3.49 | 245.4 | -- |
| ab: clusters | 286720 | 0.491 | 4.462 | 4.910 | 0.67 | 0.63 | 0.64 | 2.11 | 4.88 | 218.1 | -- |
| ab: clusters + occlusion | 286720 | 0.504 | 4.187 | 4.568 | 0.26 | 0.17 | 0.37 | 2.05 | 3.62 | 232.1 | 17009/19849 |

### Garden CPU & SIMD Micro-benchmarks (56518 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.158 ms | 0.088 ms | 1.80x |
| `simd::cull_boxes_slabs` (4x) | 0.333 ms | 0.100 ms | 3.35x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.168 ms | 0.038 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.297 ms | 0.302 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.53 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41578 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.041 | 5.991 | 7.900 | 1.86 | 2.33 | -- | 0.72 | 5.47 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.043 | 6.046 | 7.678 | 1.86 | 2.35 | -- | 0.72 | 5.61 |
| clusters | 0 | 0/41578 | 0 | -- | 0.056 | 2.525 | 3.112 | 0.06 | 0.17 | 0.30 | 1.58 | 1.82 |
| clusters + occlusion | 0 | 0/41578 | 0 | 281/1820 (e1389 l25) | 0.058 | 2.659 | 3.239 | 0.06 | 0.15 | 0.31 | 1.02 | 1.75 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41578 | 0.042 | 0.043 | 0.97x | 0.066 |
| 62500 | 0.064 | 0.063 | 1.02x | 0.098 |
| 140625 | 0.142 | 0.139 | 1.02x | 0.219 |

## Terrain Clusters (No Shadows / Main View) (4500000 tris, 41578 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.039 | 4.102 | 4.600 | -- | 2.32 | -- | 1.35 | 3.60 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.040 | 4.097 | 4.543 | -- | 2.34 | -- | -- | 3.62 |
| clusters | 0 | 0/41578 | 0 | -- | 0.048 | 2.243 | 2.759 | -- | 0.16 | 0.38 | 1.56 | 1.80 |
| clusters + occlusion | 0 | 0/41578 | 0 | 281/1820 (e1389 l25) | 0.048 | 2.470 | 2.911 | -- | 0.14 | 0.48 | 1.28 | 1.64 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41578 | 0.041 | 0.043 | 0.96x | 0.066 |
| 62500 | 0.065 | 0.063 | 1.03x | 0.098 |
| 140625 | 0.144 | 0.138 | 1.04x | 0.218 |
