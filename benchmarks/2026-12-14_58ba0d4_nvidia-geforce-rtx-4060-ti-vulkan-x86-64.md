# Vela Benchmark Results (2026-12-14 · `58ba0d4`)

| Field | Value |
| --- | --- |
| Date | `2026-12-14` |
| Commit | `58ba0d4` (`58ba0d44cf98d49523d64da892e72fa247e89e25f8472798ad16541852d0e7f1`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 733456 | 2.202 | 35.026 | 37.930 | 25.60 | 4.43 | 0.15 | 0.17 | 30.83 | 27.6 | 9240/20045 |
