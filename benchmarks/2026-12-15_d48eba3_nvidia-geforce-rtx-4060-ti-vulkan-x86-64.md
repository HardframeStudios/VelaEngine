# Vela Benchmark Results (2026-12-15 · `d48eba3`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `d48eba3` (`d48eba3373562448a2af5955af1dea532a72c3877ee8036ca7917d3c99c01374`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641776 | 2.560 | 27.409 | 32.151 | 15.41 | 3.51 | 0.16 | 0.19 | 21.56 | 36.6 | 21830/38591 |
