# Vela Benchmark Results (2026-12-23 · `78fbc74`)

| Field | Value |
| --- | --- |
| Date | `2026-12-23` |
| Commit | `78fbc74` (`78fbc746d5d66005085954e1ab78600ff359f9408b1eeadd01652a7158e87142`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1440x810` headless offscreen |

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 1.039 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 7.86 |
| SIMD box packet | 2.30 |
| Linear overlap | 29903.97 |
| BVH overlap | 104.10 |
| Nearest ray | 148.43 |
| Capsule sweep | 142.38 |
| Grounded character tick | 221.22 |
| Box slide, linear | 8242.55 |
