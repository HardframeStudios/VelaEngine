# Vela Benchmark Results (2026-12-18 · `90b7afc`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `90b7afc` (`90b7afc35e37ae57be18e67218d047e946ee7c75adb74051e54d30edf9b263d4`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | Per workload (headless offscreen) |

## Gameplay

A* route (78 expanded): 2249.59 ns. Nearest of 4099 targets: 671.94 ns SIMD, 4421.09 ns scalar.

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 2.561 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 3.07 |
| SIMD box packet | 1.81 |
| Linear overlap | 6065.10 |
| BVH overlap | 95.79 |
| Nearest ray | 190.37 |
| Capsule sweep | 128.37 |
| Grounded character tick | 163.11 |
