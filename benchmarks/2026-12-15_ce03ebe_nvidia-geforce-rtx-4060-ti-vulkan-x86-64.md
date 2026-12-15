# Vela Benchmark Results (2026-12-15 · `ce03ebe`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `ce03ebe` (`ce03ebeaa08b420fe3937f9f0bcf751d50072058a74d9639471e049c4ad91893`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 99808 | 1.497 | 5.336 | 9.743 | 0.88 | 1.12 | 0.13 | 0.13 | 0.19 | 2.89 | 163.4 | 15164/34069 |
