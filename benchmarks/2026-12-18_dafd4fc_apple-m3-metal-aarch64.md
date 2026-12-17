# Vela Benchmark Results (2026-12-18 · `dafd4fc`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `dafd4fc` (`dafd4fc07e6d1676e03d9aa4c641d561fe545f8da6ce94aa876e1971bf1206fb`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1440x810` headless offscreen |

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 2.465 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 2.87 |
| SIMD box packet | 2.02 |
| Linear overlap | 4761.07 |
| BVH overlap | 100.33 |
| Nearest ray | 182.65 |
| Capsule sweep | 124.85 |
