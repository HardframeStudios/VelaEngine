# Vela Benchmark Results (2026-12-15 · `0e132a9`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `0e132a9` (`0e132a94bb97dc68031abc86d25b29dd2646869dbaa18c4334252f3bf22540e1`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641872 | 4.292 | 11.858 | 18.790 | -- | 3.53 | 0.15 | 0.10 | 4.25 | 77.3 | 15350/37291 |
