# Vela Benchmark Results (2026-12-15 · `2158edc`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `2158edc` (`2158edced0008d07bd35e770263f4279c7fa4a78c9e6cad84bbb5a4854608093`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.373 | 1.746 | 1.966 | -- | -- | -- | -- | -- | 1.21 | -- | 1.21 | 537.5 |
| 1: CSM Uncached (4x2K) | 0.990 | 3.865 | 4.323 | 1.46 | -- | -- | -- | -- | 0.95 | -- | 1.46 | 249.5 |
| 1+2: CSM + Shadow Cache | 0.445 | 2.259 | 2.570 | 0.24 | -- | -- | -- | -- | 0.98 | -- | 0.29 | 423.1 |
| 1-3: + HDR + Prepass Split | 0.447 | 2.162 | 2.409 | 0.28 | 0.56 | -- | -- | -- | 1.00 | -- | 0.85 | 439.8 |
| 1-5: + GTAO/Bent + Contact | 0.456 | 3.578 | 4.081 | 0.30 | 0.56 | -- | 1.23 | 0.72 | 2.24 | -- | 2.80 | 269.8 |
| 1-6: FULL + F+ Lights | 0.467 | 3.844 | 4.301 | 0.23 | 0.59 | 0.53 | 1.24 | 0.75 | 2.30 | -- | 3.38 | 251.9 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 286720 | 0.474 | 3.851 | 4.287 | 0.23 | 0.60 | -- | 2.01 | 3.38 | 252.2 | -- |
| ab: no retained table | 4521440 | 1.059 | 4.484 | 4.919 | 0.78 | 0.62 | -- | 1.95 | 3.97 | 216.1 | -- |
| ab: 512 mesh edits/frame | 4521440 | 0.897 | 4.273 | 4.737 | 0.78 | 0.62 | -- | -- | 3.96 | 227.3 | -- |
| ab: clusters | 286720 | 0.511 | 4.584 | 5.011 | 0.75 | 0.64 | 0.72 | 2.35 | 5.10 | 211.7 | -- |
| ab: clusters + occlusion | 286720 | 0.545 | 4.239 | 4.678 | 0.26 | 0.18 | 0.39 | 2.10 | 3.65 | 227.5 | 17505/20470 |

### Garden CPU & SIMD Micro-benchmarks (56518 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.158 ms | 0.094 ms | 1.68x |
| `simd::cull_boxes_slabs` (4x) | 0.345 ms | 0.134 ms | 2.57x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.166 ms | 0.033 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.302 ms | 0.310 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 5.33 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41578 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.042 | 6.016 | 7.888 | 1.86 | 2.34 | -- | 1.60 | 5.61 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.043 | 6.005 | 7.676 | 1.86 | 2.34 | -- | 0.67 | 5.55 |
| clusters | 0 | 0/41578 | 0 | -- | 0.057 | 2.551 | 3.219 | 0.06 | 0.17 | 0.30 | 1.46 | 1.84 |
| clusters + occlusion | 0 | 0/41578 | 0 | 281/1820 (e1389 l25) | 0.058 | 2.690 | 3.271 | 0.06 | 0.14 | 0.32 | 1.63 | 1.75 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41578 | 0.044 | 0.044 | 0.99x | 0.071 |
| 62500 | 0.065 | 0.063 | 1.04x | 0.103 |
| 140625 | 0.142 | 0.139 | 1.02x | 0.231 |

## Terrain Clusters (No Shadows / Main View) (4500000 tris, 41578 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.039 | 4.064 | 4.376 | -- | 2.31 | -- | -- | 3.58 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.041 | 4.020 | 4.421 | -- | 2.32 | -- | -- | 3.58 |
| clusters | 0 | 0/41578 | 0 | -- | 0.048 | 2.230 | 2.619 | -- | 0.16 | 0.38 | -- | 1.79 |
| clusters + occlusion | 0 | 0/41578 | 0 | 281/1820 (e1389 l25) | 0.048 | 2.463 | 2.646 | -- | 0.14 | 0.48 | 1.28 | 1.62 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41578 | 0.041 | 0.044 | 0.94x | 0.069 |
| 62500 | 0.064 | 0.062 | 1.03x | 0.103 |
| 140625 | 0.142 | 0.139 | 1.02x | 0.231 |
