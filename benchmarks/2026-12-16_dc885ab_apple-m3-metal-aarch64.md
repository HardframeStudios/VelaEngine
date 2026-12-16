# Vela Benchmark Results (2026-12-16 · `dc885ab`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `dc885ab` (`dc885abf8ab65a54979d306e854b135e359ce0e9273c149fc1b91ad22cc871d0`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 2.327 | 25.622 | 28.773 | -- | -- | -- | -- | -- | 19.07 | -- | 19.93 | 38.7 |
| 1: CSM Uncached (4x2K) | 5.185 | 78.995 | 92.499 | 68.77 | -- | -- | -- | -- | 26.92 | -- | 97.23 | 12.4 |
| 1+2: CSM + Shadow Cache | 4.695 | 52.764 | 77.850 | 34.85 | -- | -- | -- | -- | 26.43 | -- | 63.34 | 17.7 |
| 1-3: + HDR + Prepass Split | 2.579 | 35.014 | 39.071 | 37.18 | 9.73 | -- | -- | -- | 1.20 | -- | 50.54 | 28.6 |
| 1-5: + GTAO/Bent + Contact | 2.990 | 37.670 | 43.747 | 37.23 | 9.95 | -- | 1.85 | 0.85 | 3.11 | -- | 54.87 | 26.1 |
| 1-6: FULL + F+ Lights | 2.958 | 38.115 | 45.823 | 37.48 | 9.43 | 1.35 | 1.80 | 0.75 | 3.33 | -- | 55.66 | 25.8 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 2.268 | 36.666 | 39.506 | 34.03 | 13.94 | -- | 5.47 | 53.78 | 27.2 | -- |
| ab: no retained table | 7623280 | 3.330 | 37.816 | 40.669 | 34.48 | 14.04 | -- | 6.49 | 53.40 | 26.3 | -- |
| ab: 512 mesh edits/frame | 758288 | 2.541 | 37.509 | 43.907 | 35.09 | 14.01 | -- | 5.44 | 55.01 | 26.2 | -- |
| ab: clusters | 641776 | 2.948 | 39.491 | 47.293 | 34.91 | 12.50 | 1.21 | 6.95 | 54.59 | 24.6 | -- |
| ab: clusters + occlusion | 641776 | 2.501 | 32.145 | 36.125 | 31.48 | 8.22 | 3.45 | 2.46 | 46.88 | 30.8 | 21860/38592 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.335 ms | 0.164 ms | 2.05x |
| `simd::cull_boxes_slabs` (4x) | 0.665 ms | 0.195 ms | 3.41x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.261 ms | 0.115 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.050 ms | 1.080 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.19 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.043 | 6.450 | 7.998 | 1.94 | 2.50 | -- | 2.01 | 6.24 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.056 | 7.529 | 10.513 | 2.12 | 2.72 | -- | 1.72 | 7.72 |
| clusters | 0 | 0/41686 | 0 | -- | 0.071 | 3.355 | 5.060 | 0.15 | 0.24 | 0.27 | 1.45 | 2.71 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.089 | 4.007 | 6.096 | 0.18 | 0.22 | 0.39 | 1.53 | 2.92 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.053 | 0.054 | 0.99x | 0.084 |
| 62500 | 0.085 | 0.084 | 1.02x | 0.125 |
| 140625 | 0.178 | 0.214 | 0.83x | 0.085 |
