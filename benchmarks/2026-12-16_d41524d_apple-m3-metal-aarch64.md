# Vela Benchmark Results (2026-12-16 · `d41524d`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `d41524d` (`d41524de567a015b05d9e351cf4ce2abe5f29a0e4e9edfcbbbcc4f313c162da1`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.926 | 20.485 | 21.356 | -- | -- | -- | -- | -- | 17.58 | -- | 18.11 | 48.1 |
| 1: CSM Uncached (4x2K) | 3.865 | 40.655 | 41.675 | 27.06 | -- | -- | -- | -- | 19.49 | -- | 47.81 | 24.4 |
| 1+2: CSM + Shadow Cache | 1.410 | 31.548 | 32.081 | 15.26 | -- | -- | -- | -- | 20.71 | -- | 36.87 | 31.9 |
| 1-3: + HDR + Prepass Split | 1.439 | 17.549 | 18.060 | 15.22 | 6.27 | -- | -- | -- | -- | -- | 22.95 | 57.8 |
| 1-5: + GTAO/Bent + Contact | 1.429 | 18.582 | 18.794 | 15.25 | 6.27 | -- | 1.21 | 0.66 | -- | -- | 24.76 | 54.9 |
| 1-6: FULL + F+ Lights | 1.481 | 19.108 | 20.243 | 15.23 | 6.29 | 1.64 | 1.23 | 0.14 | 2.67 | -- | 25.90 | 52.6 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 1.476 | 21.561 | 25.778 | 16.34 | 11.11 | -- | 4.14 | 31.82 | 45.0 | -- |
| ab: no retained table | 7623280 | 2.816 | 25.371 | 27.723 | 18.91 | 12.15 | -- | 5.10 | 37.25 | 38.7 | -- |
| ab: 512 mesh edits/frame | 758288 | 1.786 | 24.080 | 27.373 | 19.14 | 12.60 | -- | 4.90 | 38.12 | 40.5 | -- |
| ab: clusters | 641776 | 1.751 | 24.800 | 26.242 | 15.18 | 10.81 | 1.04 | 7.99 | 31.66 | 40.0 | -- |
| ab: clusters + occlusion | 641776 | 1.702 | 21.496 | 23.580 | 16.23 | 7.37 | 1.28 | 2.33 | 28.45 | 46.1 | 21860/38592 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.265 ms | 0.142 ms | 1.87x |
| `simd::cull_boxes_slabs` (4x) | 0.573 ms | 0.170 ms | 3.38x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.310 ms | 0.102 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.884 ms | 0.891 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.73 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.047 | 5.854 | 8.711 | 1.87 | 2.47 | -- | 1.77 | 5.60 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.046 | 5.845 | 7.855 | 1.87 | 2.44 | -- | 1.81 | 5.54 |
| clusters | 0 | 0/41686 | 0 | -- | 0.083 | 2.855 | 4.491 | 0.42 | 0.20 | 0.19 | 1.50 | 2.09 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.084 | 3.131 | 4.721 | 0.39 | 0.17 | 0.26 | 1.10 | 1.91 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.044 | 0.043 | 1.02x | 0.063 |
| 62500 | 0.066 | 0.065 | 1.01x | 0.094 |
| 140625 | 0.141 | 0.144 | 0.98x | 0.068 |
