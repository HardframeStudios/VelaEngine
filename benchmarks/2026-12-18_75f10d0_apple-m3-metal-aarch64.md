# Vela Benchmark Results (2026-12-18 · `75f10d0`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `75f10d0` (`75f10d0014d9c7abd109b0300b0f96cefb22045ae28a74677e1f69f1157f3707`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1440x810` headless offscreen |

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 2.390 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 3.47 |
| SIMD box packet | 2.08 |
| Linear overlap | 6799.07 |
| BVH overlap | 118.81 |
| Nearest ray | 217.61 |
| Capsule sweep | 153.50 |
| Grounded character tick | 189.69 |
