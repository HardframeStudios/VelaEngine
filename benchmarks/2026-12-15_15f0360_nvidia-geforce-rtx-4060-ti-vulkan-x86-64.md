# Vela Benchmark Results (2026-12-15 · `15f0360`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `15f0360` (`15f03609b30d911b87f57d1d05e37763cd149f7b857849423ccb2af97b0cfcd5`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641776 | 4.762 | 20.031 | 25.108 | 11.32 | 1.78 | 0.54 | 0.17 | 14.25 | 47.1 | 66037/130164 |
