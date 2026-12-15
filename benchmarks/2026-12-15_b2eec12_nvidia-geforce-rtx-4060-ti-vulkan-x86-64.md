# Vela Benchmark Results (2026-12-15 · `b2eec12`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `b2eec12` (`b2eec121d49df401884d9e5312244fa99729de648dd06227813ff715405ae7a1`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 99808 | 3.701 | 8.765 | 13.962 | 0.88 | 1.09 | 0.14 | 0.13 | 0.19 | 2.92 | 100.8 | 15164/34069 |
