# Vela Benchmark Results (2026-12-15 · `3eb6b52`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `3eb6b52` (`3eb6b52c7544f82bc3ae666d18549cfc30bc215c8c2c5c2f49d81f39f88b968a`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641776 | 2.731 | 9.886 | 11.458 | 3.57 | 1.32 | 0.14 | 0.20 | 5.58 | 96.5 | 21815/38592 |
