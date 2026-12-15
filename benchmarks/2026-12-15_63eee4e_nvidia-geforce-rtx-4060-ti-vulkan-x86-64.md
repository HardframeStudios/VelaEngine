# Vela Benchmark Results (2026-12-15 · `63eee4e`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `63eee4e` (`63eee4e86aa17cfa9ccfddc1f3de1056c069486a76209b2aba6cfe7b02fd546b`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 102832 | 3.784 | 8.662 | 9.806 | 0.72 | 0.92 | 0.13 | 0.14 | 0.19 | 2.64 | 113.4 | 18427/33914 |
