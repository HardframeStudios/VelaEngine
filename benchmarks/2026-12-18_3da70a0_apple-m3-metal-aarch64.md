# Vela Benchmark Results (2026-12-18 · `3da70a0`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `3da70a0` (`3da70a0b88faed320fc40fe452349a65719ff813420ffee2c1fe1da60d363dd1`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | Per workload (headless offscreen) |

## Animation + lit TAA (12 joints, 4753 vertices, 960x540)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 301.43 |
| Quarter rate + palette | 85.63 |
| Culled clock | 7.00 |

GPU skinning + render (wall, 120 frames): 0.662 ms/frame

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 2.475 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 3.03 |
| SIMD box packet | 2.02 |
| Linear overlap | 4427.86 |
| BVH overlap | 101.97 |
| Nearest ray | 172.16 |
| Capsule sweep | 129.46 |
