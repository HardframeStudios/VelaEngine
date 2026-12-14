# Vela Benchmark Results (2026-12-14 · `fe17300`)

| Field | Value |
| --- | --- |
| Date | `2026-12-14` |
| Commit | `fe17300` (`fe173009ecba8396572fea411acd1907a121531e17a3466c1f9a39f91d813362`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.377 | 1.773 | 3.429 | -- | -- | -- | -- | -- | 1.21 | -- | 1.21 | 450.2 |
| 1: CSM Uncached (4x2K) | 0.939 | 3.813 | 5.918 | 1.46 | -- | -- | -- | -- | 0.95 | -- | 2.41 | 239.0 |
| 1+2: CSM + Shadow Cache | 0.451 | 2.289 | 4.444 | 0.23 | -- | -- | -- | -- | 0.98 | -- | 0.24 | 368.9 |
| 1-3: + HDR + Prepass Split | 0.442 | 2.645 | 3.996 | 0.28 | 0.67 | -- | -- | -- | 0.98 | 0.49 | 2.42 | 347.1 |
| 1-5: + GTAO/Bent + Contact | 0.446 | 3.942 | 5.512 | 0.81 | 0.67 | -- | 1.28 | 0.89 | 2.09 | 1.39 | 6.55 | 234.8 |
| 1-6: FULL + F+ Lights | 0.459 | 4.028 | 5.262 | 0.23 | 0.70 | 0.58 | 1.25 | 1.02 | 2.16 | 1.55 | 6.29 | 233.6 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 286720 | 0.462 | 4.016 | 5.688 | 0.23 | 0.70 | -- | 2.15 | 6.38 | 229.1 | -- |
| ab: no retained table | 4521440 | 1.034 | 4.642 | 5.442 | 0.85 | 0.69 | -- | 2.08 | 6.55 | 204.9 | -- |
| ab: 512 mesh edits/frame | 327120 | 2.688 | 8.189 | 10.641 | 1.69 | 0.68 | -- | 2.19 | 7.41 | 115.7 | -- |
| ab: clusters | 286720 | 0.547 | 4.769 | 8.027 | 0.23 | 0.65 | -- | 1.11 | 5.09 | 181.0 | -- |
| ab: clusters + occlusion | 286720 | 0.585 | 5.143 | 11.462 | 0.23 | 0.63 | 0.10 | 1.14 | 5.35 | 159.0 | 69/106 |

### Garden CPU & SIMD Micro-benchmarks (56518 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.158 ms | 0.095 ms | 1.68x |
| `simd::cull_boxes_slabs` (4x) | 0.349 ms | 0.134 ms | 2.61x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.186 ms | 0.032 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.313 ms | 0.326 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 5.27 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.037 | 8.584 | 10.965 | 1.80 | 3.01 | -- | 3.69 | 10.96 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.039 | 8.515 | 10.796 | 1.81 | 3.01 | -- | 3.64 | 10.92 |
| clusters | 1730432 | 13519/35157 | 134 | -- | 0.151 | 6.928 | 8.504 | 2.12 | 1.47 | -- | 1.60 | 7.50 |
| clusters + occlusion | 1730432 | 13519/35157 | 972 | 144/724 (e513 l14) | 0.188 | 6.779 | 9.126 | 2.12 | 1.15 | 0.09 | 1.41 | 6.77 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.036 | 0.037 | 0.97x | 0.097 |
| 62500 | 0.060 | 0.059 | 1.02x | 0.164 |
| 140625 | 0.142 | 0.139 | 1.02x | 0.381 |

## Terrain Clusters (No Shadows / Main View) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.035 | 6.748 | 6.966 | -- | 3.05 | -- | 3.73 | 8.91 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.037 | 6.641 | 7.438 | -- | 3.05 | -- | 3.67 | 8.96 |
| clusters | 1730432 | 13519/35157 | 134 | -- | 0.152 | 4.790 | 5.507 | -- | 1.38 | -- | 1.59 | 4.62 |
| clusters + occlusion | 1730432 | 13519/35157 | 972 | 144/724 (e513 l14) | 0.192 | 4.616 | 5.108 | -- | 1.15 | 0.09 | 1.40 | 4.18 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.037 | 0.036 | 1.02x | 0.096 |
| 62500 | 0.060 | 0.059 | 1.03x | 0.165 |
| 140625 | 0.142 | 0.139 | 1.02x | 0.383 |
