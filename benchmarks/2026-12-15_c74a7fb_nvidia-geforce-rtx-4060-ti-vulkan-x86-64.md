# Vela Benchmark Results (2026-12-15 · `c74a7fb`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `c74a7fb` (`c74a7fb71a85fe584eabad9d44c5d5b5a8cba04e79c014a6284918e1ef7f8e25`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 222624 | 1.871 | 6.599 | 7.096 | 1.62 | 1.17 | 0.13 | 0.12 | 0.18 | 3.62 | 148.7 | 9904/33951 |
