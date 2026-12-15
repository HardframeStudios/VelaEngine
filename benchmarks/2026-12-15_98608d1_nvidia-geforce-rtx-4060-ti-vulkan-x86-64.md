# Vela Benchmark Results (2026-12-15 · `98608d1`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `98608d1` (`98608d115e9c6fc6a40dfd0116fd01a65d2a18471128ceeffc77b6ac55136097`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641776 | 3.356 | 22.533 | 26.851 | 5.98 | 3.60 | 0.16 | 0.20 | 12.08 | 44.6 | 21830/38591 |
