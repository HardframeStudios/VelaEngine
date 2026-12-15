# Vela Benchmark Results (2026-12-15 · `dc885ab`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `dc885ab` (`dc885abf8ab65a54979d306e854b135e359ce0e9273c149fc1b91ad22cc871d0`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641776 | 4.114 | 15.214 | 16.708 | 8.50 | 1.27 | 0.15 | 0.18 | 10.49 | 63.7 | 21830/38591 |
