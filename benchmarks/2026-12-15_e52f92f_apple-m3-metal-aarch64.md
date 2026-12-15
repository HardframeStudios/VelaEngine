# Vela Benchmark Results (2026-12-15 · `e52f92f`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `e52f92f` (`e52f92fa0d674468ecb30f1a69413d58c4c605e0b63e55ca2e2a673db04b2759`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.634 | 39.125 | 40.202 | -- | -- | -- | -- | -- | 16.09 | -- | 26.66 | 25.6 |
| 1: CSM Uncached (4x2K) | 1.561 | 134.715 | 137.507 | 111.83 | -- | -- | -- | -- | 22.75 | -- | 144.86 | 7.4 |
| 1+2: CSM + Shadow Cache | 1.018 | 87.265 | 94.564 | 62.67 | -- | -- | -- | -- | 26.91 | -- | 98.71 | 12.3 |
| 1-3: + HDR + Prepass Split | 1.205 | 62.370 | 66.286 | 60.09 | 13.66 | -- | -- | -- | 0.73 | -- | 79.03 | 17.6 |
| 1-5: + GTAO/Bent + Contact | 1.192 | 63.113 | 65.448 | 59.54 | 12.12 | -- | 1.20 | 0.65 | 2.26 | -- | 79.99 | 17.7 |
| 1-6: FULL + F+ Lights | 1.192 | 63.850 | 66.973 | 59.83 | 13.70 | 1.63 | 1.24 | 0.14 | 2.74 | -- | 81.47 | 17.2 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 0.801 | 79.707 | 85.170 | 61.52 | 26.40 | -- | 3.74 | 90.52 | 13.6 | -- |
| ab: no retained table | 4236400 | 1.130 | 78.496 | 84.540 | 60.18 | 25.60 | -- | 4.13 | 88.44 | 13.9 | -- |
| ab: 512 mesh edits/frame | 795840 | 0.777 | 78.161 | 78.688 | 58.52 | 25.47 | -- | -- | 88.27 | 14.4 | -- |
| ab: clusters | 641776 | 1.094 | 70.057 | 77.792 | 58.91 | 16.94 | 10.39 | 7.52 | 100.17 | 14.9 | -- |
| ab: clusters + occlusion | 641776 | 1.345 | 63.079 | 82.194 | 58.96 | 14.12 | 5.29 | 2.42 | 80.87 | 16.1 | 66190/130169 |

### Garden CPU & SIMD Micro-benchmarks (52955 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.151 ms | 0.082 ms | 1.84x |
| `simd::cull_boxes_slabs` (4x) | 0.323 ms | 0.094 ms | 3.43x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.141 ms | 0.102 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.282 ms | 0.289 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.58 ns/op | -- |
