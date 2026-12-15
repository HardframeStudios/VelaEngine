# Vela Benchmark Results (2026-12-15 · `745ac24`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `745ac24` (`745ac24e7e1a5480bdaa3a78a97c220b96d686adf717ee9a1b9f0ad5fcb8f2f6`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641872 | 6.823 | 26.565 | 56.416 | 8.53 | 3.69 | 0.16 | 0.23 | 15.50 | 28.8 | 15350/37291 |
