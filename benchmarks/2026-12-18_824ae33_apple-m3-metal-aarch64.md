# Vela Benchmark Results (2026-12-18 · `824ae33`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `824ae33` (`824ae33874046bae511dda048ea36558f91f12f6e62a490e2b97781a1a51430a`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | Per workload (headless offscreen) |

## Animation + lit TAA (12 joints, 4753 vertices, 960x540)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 335.83 |
| Quarter rate + palette | 94.52 |
| Culled clock | 7.27 |

GPU skinning + render (wall, 120 frames): 0.602 ms/frame

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 2.786 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 4.49 |
| SIMD box packet | 3.16 |
| Linear overlap | 6921.39 |
| BVH overlap | 115.50 |
| Nearest ray | 226.24 |
| Capsule sweep | 148.00 |

## Optics — spectral orrery

149 lenses, 32283 photons. Mean frame time (ms): 1.314 without optics, 2.337 with optics. Photon generation (µs): 1389.12 scalar, 1021.95 SIMD.
