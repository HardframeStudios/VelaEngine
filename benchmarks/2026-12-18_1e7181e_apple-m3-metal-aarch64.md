# Vela Benchmark Results (2026-12-18 · `1e7181e`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `1e7181e` (`1e7181e0f6ca381dd8390ba5978e39449edfcf0caa9f6dae22a8cd452d564ffa`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | Per workload (headless offscreen) |

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 2.843 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 2.91 |
| SIMD box packet | 2.03 |
| Linear overlap | 4407.51 |
| BVH overlap | 90.30 |
| Nearest ray | 172.91 |
| Capsule sweep | 128.60 |
## Optics — spectral orrery

149 lenses, 32283 photons. Mean frame time (ms): 1.183 without optics, 2.167 with optics. Photon generation (µs): 1382.75 scalar, 930.28 SIMD.
