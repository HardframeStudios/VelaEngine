# Vela Benchmark Results (2026-12-18 · `df947a6`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `df947a6` (`df947a65cee4fbbe31d1a4387a6f31b1cd8c5687fe7f355890765d710d36bb30`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | Per workload (headless offscreen) |

## Animation + lit TAA (12 joints, 4753 vertices, 960x540)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 651.20 |
| Quarter rate + palette | 190.28 |
| Culled clock | 8.93 |

GPU skinning + render (wall, 120 frames): 1.527 ms/frame

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 3.556 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 9.09 |
| SIMD box packet | 2.72 |
| Linear overlap | 9200.85 |
| BVH overlap | 150.58 |
| Nearest ray | 327.71 |
| Capsule sweep | 203.87 |
## Optics — spectral orrery

149 lenses, 32283 photons. Mean frame time (ms): 1.481 without optics, 2.615 with optics. Photon generation (µs): 1631.52 scalar, 1062.29 SIMD.

