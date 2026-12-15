# Vela Benchmark Results (2026-12-15 · `e9b23f2`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `e9b23f2` (`e9b23f29e4bbe5278b74c2fb6c71b40860783ea3840417d34843f240b1482555`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641872 | 5.741 | 13.547 | 19.019 | -- | 3.48 | 0.16 | 0.10 | 4.25 | 67.9 | 15350/37291 |
