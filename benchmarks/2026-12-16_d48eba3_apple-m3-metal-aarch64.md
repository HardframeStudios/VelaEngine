# Vela Benchmark Results (2026-12-16 · `d48eba3`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `d48eba3` (`d48eba3373562448a2af5955af1dea532a72c3877ee8036ca7917d3c99c01374`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.632 | 21.280 | 21.407 | -- | -- | -- | -- | -- | 17.54 | -- | 18.19 | 46.6 |
| 1: CSM Uncached (4x2K) | 5.739 | 66.036 | 66.353 | 63.49 | -- | -- | -- | -- | 19.54 | -- | 85.70 | 15.1 |
| 1+2: CSM + Shadow Cache | 2.668 | 45.732 | 48.340 | 37.53 | -- | -- | -- | -- | 22.98 | -- | 62.06 | 21.9 |
| 1-3: + HDR + Prepass Split | 2.496 | 34.069 | 37.530 | 37.39 | 9.15 | -- | -- | -- | 1.33 | -- | 50.47 | 30.0 |
| 1-5: + GTAO/Bent + Contact | 2.520 | 36.273 | 38.597 | 38.80 | 9.66 | -- | 1.27 | 0.70 | 3.00 | -- | 54.96 | 28.1 |
| 1-6: FULL + F+ Lights | 2.562 | 36.912 | 39.110 | 39.51 | 9.54 | 0.70 | 1.28 | 0.70 | 5.98 | -- | 56.70 | 27.6 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 2.116 | 35.777 | 38.960 | 34.14 | 10.92 | -- | 6.82 | 48.37 | 28.1 | -- |
| ab: no retained table | 7623280 | 3.257 | 37.486 | 40.224 | 34.41 | 11.01 | -- | 6.60 | 48.68 | 26.9 | -- |
| ab: 512 mesh edits/frame | 758288 | 2.261 | 36.012 | 38.965 | 34.95 | 11.07 | -- | 6.85 | 48.75 | 27.8 | -- |
| ab: clusters | 641776 | 2.572 | 38.965 | 42.692 | 41.54 | 11.68 | 1.21 | 7.57 | 59.82 | 25.6 | -- |
| ab: clusters + occlusion | 641776 | 2.559 | 37.258 | 41.319 | 41.27 | 10.54 | 3.47 | 3.03 | 58.34 | 26.9 | 21860/38592 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.305 ms | 0.164 ms | 1.87x |
| `simd::cull_boxes_slabs` (4x) | 0.646 ms | 0.184 ms | 3.50x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.285 ms | 0.099 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.020 ms | 1.050 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.76 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.044 | 7.086 | 9.447 | 1.94 | 2.48 | -- | 1.84 | 6.39 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.054 | 7.094 | 9.504 | 1.97 | 2.52 | -- | 0.67 | 6.36 |
| clusters | 0 | 0/41686 | 0 | -- | 0.062 | 3.000 | 5.976 | 0.13 | 0.21 | 0.22 | 1.39 | 2.10 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.060 | 3.014 | 5.286 | 0.14 | 0.18 | 0.31 | 1.41 | 2.09 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.043 | 0.042 | 1.02x | 0.063 |
| 62500 | 0.063 | 0.062 | 1.01x | 0.095 |
| 140625 | 0.142 | 0.140 | 1.01x | 0.068 |
