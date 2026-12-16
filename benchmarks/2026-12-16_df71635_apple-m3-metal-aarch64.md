# Vela Benchmark Results (2026-12-16 · `df71635`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `df71635` (`df716359d955f19d6f1b7a6ef5fffee2c22033168d4522347a7dd143f05c3d04`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.918 | 22.049 | 24.886 | -- | -- | -- | -- | -- | 18.08 | -- | 18.73 | 44.0 |
| 1: CSM Uncached (4x2K) | 4.892 | 42.561 | 43.848 | 27.63 | -- | -- | -- | -- | 19.69 | -- | 48.94 | 23.2 |
| 1+2: CSM + Shadow Cache | 2.465 | 33.608 | 37.684 | 15.53 | -- | -- | -- | -- | 21.23 | -- | 37.69 | 29.3 |
| 1-3: + HDR + Prepass Split | 2.133 | 18.449 | 18.790 | 15.51 | 6.26 | -- | -- | -- | -- | -- | 23.46 | 55.2 |
| 1-5: + GTAO/Bent + Contact | 2.163 | 19.754 | 19.952 | 15.54 | 6.26 | -- | 1.21 | 0.65 | -- | -- | 24.81 | 51.8 |
| 1-6: FULL + F+ Lights | 2.173 | 20.157 | 20.354 | 15.56 | 6.25 | 1.64 | 1.23 | 0.14 | -- | -- | 26.49 | 50.6 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 1.863 | 20.811 | 21.332 | 15.33 | 10.94 | -- | -- | 29.30 | 48.7 | -- |
| ab: no retained table | 7623280 | 3.056 | 22.140 | 22.914 | 15.29 | 10.93 | -- | -- | 29.29 | 45.3 | -- |
| ab: 512 mesh edits/frame | 758288 | 2.029 | 20.998 | 21.336 | 15.28 | 10.93 | -- | -- | 29.26 | 48.3 | -- |
| ab: clusters | 641776 | 2.176 | 22.139 | 23.077 | 15.20 | 8.83 | 1.32 | 5.33 | 27.92 | 45.1 | -- |
| ab: clusters + occlusion | 641776 | 2.225 | 20.087 | 20.703 | 15.92 | 6.43 | 1.50 | 1.98 | 26.23 | 50.4 | 21860/38592 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.265 ms | 0.143 ms | 1.86x |
| `simd::cull_boxes_slabs` (4x) | 0.603 ms | 0.190 ms | 3.18x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.364 ms | 0.090 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.951 ms | 0.999 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.57 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.043 | 5.890 | 7.364 | 1.86 | 2.39 | -- | -- | 5.56 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.044 | 5.850 | 7.374 | 1.85 | 2.40 | -- | -- | 5.58 |
| clusters | 0 | 0/41686 | 0 | -- | 0.061 | 2.549 | 3.221 | 0.12 | 0.20 | 0.21 | -- | 1.89 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.062 | 2.678 | 3.428 | 0.12 | 0.16 | 0.28 | -- | 1.81 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.043 | 0.042 | 1.02x | 0.063 |
| 62500 | 0.063 | 0.062 | 1.02x | 0.093 |
| 140625 | 0.141 | 0.138 | 1.02x | 0.069 |
