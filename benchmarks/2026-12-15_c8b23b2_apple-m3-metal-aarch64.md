# Vela Benchmark Results (2026-12-15 · `c8b23b2`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `c8b23b2` (`c8b23b282113b98a539feff501f955914c658b43972f023b200f132eb3692e9a`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.371 | 1.753 | 3.419 | -- | -- | -- | -- | -- | 3.14 | -- | 3.14 | 457.0 |
| 1: CSM Uncached (4x2K) | 0.988 | 3.847 | 4.408 | 1.45 | -- | -- | -- | -- | 0.95 | -- | 2.39 | 251.0 |
| 1+2: CSM + Shadow Cache | 0.435 | 2.264 | 2.653 | 0.24 | -- | -- | -- | -- | 0.98 | -- | 1.22 | 421.2 |
| 1-3: + HDR + Prepass Split | 0.440 | 2.663 | 2.905 | 0.30 | 0.67 | -- | -- | -- | 0.98 | 0.49 | 2.46 | 360.7 |
| 1-5: + GTAO/Bent + Contact | 0.444 | 3.936 | 4.332 | 0.81 | 0.67 | -- | 1.27 | 0.88 | 2.10 | 1.31 | 6.25 | 248.1 |
| 1-6: FULL + F+ Lights | 0.460 | 4.072 | 4.524 | 0.23 | 0.70 | 0.58 | 1.38 | 0.98 | 2.30 | 1.32 | 6.22 | 238.0 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 286720 | 0.465 | 4.084 | 4.566 | 0.23 | 0.70 | -- | 2.16 | 6.12 | 231.9 | -- |
| ab: no retained table | 4521440 | 1.034 | 4.665 | 5.114 | 0.86 | 0.71 | -- | 2.07 | 6.56 | 207.0 | -- |
| ab: 512 mesh edits/frame | 4521440 | 0.850 | 4.433 | 4.877 | 0.86 | 0.70 | -- | 2.07 | 6.54 | 218.3 | -- |
| ab: clusters | 286720 | 0.488 | 4.845 | 5.297 | 0.25 | 0.72 | -- | 1.16 | 4.72 | 200.2 | -- |
| ab: clusters + occlusion | 286720 | 0.530 | 4.320 | 4.743 | 0.24 | 0.21 | 0.30 | 0.73 | 4.75 | 224.9 | 17505/20470 |

### Garden CPU & SIMD Micro-benchmarks (56518 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.158 ms | 0.094 ms | 1.69x |
| `simd::cull_boxes_slabs` (4x) | 0.346 ms | 0.134 ms | 2.58x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.162 ms | 0.032 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.300 ms | 0.312 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 5.88 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.038 | 8.800 | 11.310 | 2.10 | 3.18 | -- | 3.53 | 11.29 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.040 | 8.671 | 11.166 | 2.10 | 3.19 | -- | 3.48 | 11.32 |
| clusters | 0 | 0/35157 | 0 | -- | 0.053 | 5.248 | 6.306 | 0.06 | 1.33 | -- | 1.64 | 4.91 |
| clusters + occlusion | 0 | 0/35157 | 0 | 5204/9971 (e3751 l175) | 0.055 | 3.689 | 4.466 | 0.06 | 0.60 | 0.34 | 0.96 | 3.56 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.037 | 0.037 | 1.00x | 0.061 |
| 62500 | 0.065 | 0.063 | 1.02x | 0.104 |
| 140625 | 0.143 | 0.140 | 1.03x | 0.231 |

## Terrain Clusters (No Shadows / Main View) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.039 | 6.800 | 7.508 | -- | 3.24 | -- | 3.60 | 9.05 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.040 | 6.817 | 7.597 | -- | 3.24 | -- | 3.56 | 9.02 |
| clusters | 0 | 0/35157 | 0 | -- | 0.046 | 5.140 | 6.020 | -- | 1.35 | -- | 1.68 | 4.84 |
| clusters + occlusion | 0 | 0/35157 | 0 | 5204/9971 (e3751 l175) | 0.044 | 3.475 | 3.989 | -- | 0.59 | 0.48 | 1.08 | 3.44 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.037 | 0.036 | 1.02x | 0.061 |
| 62500 | 0.066 | 0.064 | 1.03x | 0.104 |
| 140625 | 0.142 | 0.143 | 1.00x | 0.232 |
