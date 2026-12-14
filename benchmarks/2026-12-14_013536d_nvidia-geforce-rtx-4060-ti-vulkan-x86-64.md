# Vela Benchmark Results (2026-12-14 · `013536d`)

| Field | Value |
| --- | --- |
| Date | `2026-12-14` |
| Commit | `013536d` (`013536df09379aa99c13c1f163b57982a3052fbbbe9203ef78ce6c698f5fc28c`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 564112 | 2.507 | 34.156 | 37.765 | 23.18 | 5.64 | -- | 0.17 | 29.58 | 28.6 | -- |
