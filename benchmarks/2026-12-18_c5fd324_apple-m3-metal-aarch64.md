# Vela Benchmark Results (2026-12-18 · `c5fd324`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `c5fd324` (`c5fd3243b2a499b0a820c093b7cc97d4478841267fe793c657ca70efc1f67876`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1440x810` headless offscreen |

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 2.694 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 8.50 |
| SIMD box packet | 2.33 |
| Linear overlap | 8329.87 |
| BVH overlap | 115.26 |
| Nearest ray | 235.23 |
| Capsule sweep | 176.27 |
