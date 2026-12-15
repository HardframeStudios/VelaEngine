# Vela Benchmark Results (2026-12-15 · `d02c033`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `d02c033` (`d02c033503357952827979457a4acf2581a65bc9b08d825c05ae6ebe2c202e65`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 1006672 | 2.942 | 15.224 | 16.070 | 8.51 | 1.05 | 0.15 | 0.18 | 10.45 | 64.5 | 20279/33968 |
