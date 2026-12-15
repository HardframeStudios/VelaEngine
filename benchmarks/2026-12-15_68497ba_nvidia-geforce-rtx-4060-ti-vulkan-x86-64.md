# Vela Benchmark Results (2026-12-15 · `68497ba`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `68497ba` (`68497ba39ccf30f70e5b3d9377cc77a9251553a0c1693f7ac909b31c4df0529c`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641776 | 2.263 | 15.419 | 18.795 | 9.07 | 1.30 | 0.15 | 0.18 | 11.20 | 63.2 | 20279/33968 |
