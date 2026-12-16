# Vela Benchmark Results (2026-12-16 · `1cc68b0`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `1cc68b0` (`1cc68b05e4a5bbf9b8575a8208a518a22201ba819c3c57253ccb299aba98ed68`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 2.082 | 32.533 | 34.488 | -- | -- | -- | -- | -- | 18.54 | -- | 18.54 | 30.2 |
| 1: CSM Uncached (4x2K) | 4.927 | 157.729 | 166.971 | 122.78 | -- | -- | -- | -- | 26.67 | -- | 150.38 | 6.3 |
| 1+2: CSM + Shadow Cache | 0.829 | 113.698 | 123.004 | 85.35 | -- | -- | -- | -- | 27.18 | -- | 111.19 | 8.8 |
| 1-3: + HDR + Prepass Split | 0.817 | 93.287 | 112.980 | 89.64 | 22.55 | -- | -- | -- | 4.13 | -- | 112.09 | 10.4 |
| 1-5: + GTAO/Bent + Contact | 3.398 | 115.613 | 118.546 | 108.64 | 30.94 | -- | 2.25 | 1.23 | 3.56 | -- | 149.42 | 8.7 |
| 1-6: FULL + F+ Lights | 3.437 | 115.629 | 118.743 | 108.47 | 29.91 | 0.48 | 1.66 | 0.92 | 3.65 | -- | 146.16 | 8.6 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 508048 | 3.561 | 115.557 | 119.136 | 108.24 | 29.10 | -- | 3.58 | 143.57 | 8.6 | -- |
| ab: no retained table | 3750480 | 4.040 | 115.675 | 118.858 | 108.16 | 29.09 | -- | 3.60 | 143.37 | 8.6 | -- |
| ab: 512 mesh edits/frame | 661552 | 0.989 | 112.199 | 115.476 | 109.08 | 28.80 | -- | 3.77 | 146.35 | 9.0 | -- |
| ab: clusters | 508048 | 4.300 | 157.424 | 162.517 | 149.46 | 25.41 | 37.86 | 5.26 | 259.44 | 6.3 | -- |
| ab: clusters + occlusion | 508048 | 0.929 | 116.631 | 118.260 | 112.41 | 9.72 | 10.26 | 5.51 | 142.51 | 8.6 | 330874/448126 |

### Garden CPU & SIMD Micro-benchmarks (46881 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.131 ms | 0.074 ms | 1.78x |
| `simd::cull_boxes_slabs` (4x) | 0.281 ms | 0.085 ms | 3.31x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.150 ms | 0.074 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.236 ms | 0.234 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.29 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41578 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.052 | 6.546 | 8.180 | 1.87 | 2.43 | -- | 1.44 | 6.50 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.054 | 6.611 | 8.495 | 1.87 | 2.41 | -- | 1.51 | 6.40 |
| clusters | 0 | 0/41578 | 0 | -- | 0.068 | 2.695 | 3.562 | 0.06 | 0.17 | 0.30 | 1.17 | 1.90 |
| clusters + occlusion | 0 | 0/41578 | 0 | 281/1820 (e1389 l25) | 0.068 | 2.867 | 3.929 | 0.07 | 0.15 | 0.32 | 1.09 | 1.75 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41578 | 0.043 | 0.042 | 1.02x | 0.065 |
| 62500 | 0.065 | 0.063 | 1.04x | 0.097 |
| 140625 | 0.144 | 0.144 | 1.00x | 0.121 |
