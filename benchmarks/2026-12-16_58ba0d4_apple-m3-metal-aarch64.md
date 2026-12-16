# Vela Benchmark Results (2026-12-16 · `58ba0d4`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `58ba0d4` (`58ba0d44cf98d49523d64da892e72fa247e89e25f8472798ad16541852d0e7f1`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 3.394 | 81.172 | 139.503 | -- | -- | -- | -- | -- | 66.62 | -- | 68.50 | 10.8 |
| 1: CSM Uncached (4x2K) | 6.446 | 163.500 | 214.858 | 111.92 | -- | -- | -- | -- | 45.66 | -- | 159.97 | 5.8 |
| 1+2: CSM + Shadow Cache | 1.143 | 133.005 | 137.760 | 90.46 | -- | -- | -- | -- | 40.19 | -- | 133.31 | 7.5 |
| 1-3: + HDR + Prepass Split | 1.164 | 109.726 | 113.884 | 89.43 | 17.43 | -- | -- | -- | 0.68 | -- | 110.03 | 9.1 |
| 1-5: + GTAO/Bent + Contact | 1.159 | 109.925 | 113.777 | 88.50 | 17.03 | -- | 1.35 | 0.69 | 2.08 | -- | 111.71 | 9.0 |
| 1-6: FULL + F+ Lights | 1.195 | 110.263 | 113.418 | 88.49 | 17.11 | 1.04 | 1.40 | 0.68 | 2.65 | -- | 113.11 | 9.0 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 733456 | 4.375 | 122.328 | 127.918 | 114.17 | 31.41 | -- | 4.10 | 151.33 | 8.1 | -- |
| ab: no retained table | 4236400 | 5.342 | 124.185 | 129.623 | 114.55 | 30.14 | -- | 4.04 | 149.40 | 8.0 | -- |
| ab: 512 mesh edits/frame | 880976 | 4.926 | 137.508 | 175.931 | 129.66 | 37.16 | -- | 5.08 | 178.04 | 6.9 | -- |
| ab: clusters | 733456 | 0.905 | 107.696 | 108.419 | 81.90 | 22.84 | 2.58 | -- | 110.06 | 9.3 | -- |
| ab: clusters + occlusion | 733456 | 0.932 | 100.571 | 101.438 | 81.53 | 15.64 | 2.66 | 2.30 | 102.16 | 9.9 | 9382/20042 |

### Garden CPU & SIMD Micro-benchmarks (52955 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.147 ms | 0.082 ms | 1.81x |
| `simd::cull_boxes_slabs` (4x) | 0.312 ms | 0.093 ms | 3.35x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.163 ms | 0.087 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.273 ms | 0.277 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.31 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41578 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.055 | 6.538 | 8.737 | 1.89 | 2.41 | -- | 1.64 | 6.19 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.049 | 5.990 | 7.829 | 1.87 | 2.37 | -- | -- | 5.70 |
| clusters | 0 | 0/41578 | 0 | -- | 0.064 | 2.553 | 2.938 | 0.06 | 0.17 | 0.31 | 1.15 | 1.83 |
| clusters + occlusion | 0 | 0/41578 | 0 | 281/1820 (e1389 l25) | 0.072 | 2.827 | 3.525 | 0.07 | 0.14 | 0.33 | 1.03 | 1.80 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41578 | 0.043 | 0.044 | 0.98x | 0.065 |
| 62500 | 0.065 | 0.064 | 1.01x | 0.097 |
| 140625 | 0.145 | 0.144 | 1.01x | 0.120 |
