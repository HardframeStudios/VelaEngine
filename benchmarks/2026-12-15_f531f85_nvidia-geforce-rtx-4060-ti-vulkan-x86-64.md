# Vela Benchmark Results (2026-12-15 · `f531f85`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `f531f85` (`f531f85d4f3ef1c0f8c916cdb5fe0a47f72a9766710dd7d137f051228ba53764`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 102832 | 1.235 | 4.645 | 6.159 | 0.80 | 0.92 | 0.13 | 0.13 | 0.18 | 2.55 | 200.4 | 18392/33914 |
