# Vela Benchmark Results (2026-12-18 · `b4d0048`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `b4d0048` (`b4d0048209195d3162c8ba75fb71bfc2348521eab33f3de972f13197ebc751fe`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | Per workload (headless offscreen) |

## Animation + lit TAA (12 joints, 4753 vertices, 960x540)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 305.90 |
| Quarter rate + palette | 86.25 |
| Culled clock | 7.12 |

GPU skinning + render (wall, 120 frames): 0.738 ms/frame

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 3.017 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 2.87 |
| SIMD box packet | 2.15 |
| Linear overlap | 4442.95 |
| BVH overlap | 93.74 |
| Nearest ray | 172.62 |
| Capsule sweep | 133.56 |
