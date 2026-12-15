# Vela Benchmark Results (2026-12-15 · `8d14c86`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `8d14c86` (`8d14c86a24d707eea41f1f1f293805ced176585b528b9ae3a91973e6cf368e91`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 102832 | 1.469 | 4.939 | 5.934 | 0.71 | 0.90 | 0.13 | 0.13 | 0.18 | 2.55 | 196.1 | 18427/33914 |
