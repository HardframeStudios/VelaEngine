# Vela Benchmark Results (2026-12-15 · `607b2e3`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `607b2e3` (`607b2e3b642169980e6316b587277aabc569eec45813655ae9ac6743fe7776e5`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 99808 | 1.462 | 5.773 | 9.647 | 0.92 | 1.16 | 0.14 | 0.13 | 0.19 | 3.09 | 156.6 | 15118/34069 |
