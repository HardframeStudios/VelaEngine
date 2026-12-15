# Vela Benchmark Results (2026-12-15 · `457c6cb`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `457c6cb` (`457c6cbf694691dd9b252a92bcab32a62c8fa26499b313288dbee0c32852ad43`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641872 | 5.008 | 12.947 | 19.667 | -- | 3.69 | 0.16 | 0.10 | 4.40 | 71.7 | 15350/37291 |
