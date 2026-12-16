# Vela Benchmark Results (2026-12-16 · `a58f251`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `a58f251` (`a58f251795a19e9ca60806560beb374e9724929ed93efe4793e5a16fd099201c`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.406 | 26.057 | 26.183 | -- | -- | -- | -- | -- | 16.45 | -- | 16.45 | 38.2 |
| 1: CSM Uncached (4x2K) | 0.894 | 130.246 | 130.517 | 106.42 | -- | -- | -- | -- | 21.84 | -- | 128.26 | 7.7 |
| 1+2: CSM + Shadow Cache | 0.536 | 96.715 | 96.996 | 73.51 | -- | -- | -- | -- | 16.90 | -- | 90.41 | 10.3 |
| 1-3: + HDR + Prepass Split | 0.543 | 91.300 | 91.640 | 89.09 | 22.49 | -- | -- | -- | 3.48 | -- | 111.62 | 10.9 |
| 1-5: + GTAO/Bent + Contact | 0.590 | 93.832 | 99.949 | 91.31 | 22.58 | -- | 1.20 | 0.65 | 3.77 | -- | 116.37 | 10.6 |
| 1-6: FULL + F+ Lights | 0.801 | 95.023 | 116.405 | 91.81 | 23.35 | 0.48 | 1.22 | 0.66 | 4.12 | -- | 118.69 | 10.1 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 508048 | 0.628 | 92.794 | 95.141 | 90.31 | 22.52 | -- | 3.53 | 115.19 | 10.7 | -- |
| ab: no retained table | 3750480 | 1.123 | 93.895 | 102.256 | 90.40 | 22.61 | -- | 3.77 | 115.48 | 10.5 | -- |
| ab: 512 mesh edits/frame | 661552 | 0.894 | 96.735 | 107.266 | 93.48 | 23.45 | -- | 3.91 | 122.12 | 10.2 | -- |
| ab: clusters | 508048 | 0.779 | 133.770 | 138.557 | 130.79 | 17.82 | 35.57 | 5.50 | 226.33 | 7.4 | -- |
| ab: clusters + occlusion | 508048 | 0.843 | 103.181 | 113.708 | 99.69 | 6.36 | 10.21 | 5.54 | 122.06 | 9.5 | 330874/448126 |

### Garden CPU & SIMD Micro-benchmarks (46881 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.131 ms | 0.073 ms | 1.80x |
| `simd::cull_boxes_slabs` (4x) | 0.279 ms | 0.084 ms | 3.33x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.152 ms | 0.059 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.241 ms | 0.250 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.42 ns/op | -- |

## Terrain Clusters (With Shadows) (4500000 tris, 41578 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.046 | 6.021 | 7.691 | 1.86 | 2.35 | -- | 1.36 | 5.67 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.048 | 6.016 | 7.647 | 1.87 | 2.38 | -- | -- | 5.71 |
| clusters | 0 | 0/41578 | 0 | -- | 0.063 | 2.572 | 2.945 | 0.06 | 0.17 | 0.30 | 1.14 | 1.89 |
| clusters + occlusion | 0 | 0/41578 | 0 | 281/1820 (e1389 l25) | 0.063 | 2.638 | 3.157 | 0.06 | 0.14 | 0.31 | 1.05 | 1.72 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41578 | 0.043 | 0.042 | 1.02x | 0.065 |
| 62500 | 0.063 | 0.062 | 1.02x | 0.097 |
| 140625 | 0.141 | 0.139 | 1.02x | 0.116 |
