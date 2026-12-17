# Vela Benchmark Results (2026-12-18 · `ff314e4`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `ff314e4` (`ff314e4655a43700151528b45299e9806690be496417a036842854ea3860f2f3`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | Per workload (headless offscreen) |

## Animation + lit TAA (12 joints, 4753 vertices, 960x540)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 326.52 |
| Quarter rate + palette | 91.65 |
| Culled clock | 7.00 |

GPU skinning + render (wall, 120 frames): 0.662 ms/frame

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 2.541 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 3.02 |
| SIMD box packet | 2.10 |
| Linear overlap | 5678.34 |
| BVH overlap | 97.00 |
| Nearest ray | 187.21 |
| Capsule sweep | 125.77 |
## Optics — spectral orrery

149 lenses, 32283 photons. Mean frame time (ms): 1.121 without optics, 2.077 with optics. Photon generation (µs): 1296.76 scalar, 927.34 SIMD.

