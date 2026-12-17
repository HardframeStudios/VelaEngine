# Vela Benchmark Results (2026-12-18 · `e89632f`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `e89632f` (`e89632f19264d44120f18e7ba98727622fc1497695a64a0823faccff51779dca`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1440x810` headless offscreen |

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 2.492 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 3.02 |
| SIMD box packet | 2.11 |
| Linear overlap | 4558.19 |
| BVH overlap | 97.16 |
| Nearest ray | 182.15 |
| Capsule sweep | 144.06 |
