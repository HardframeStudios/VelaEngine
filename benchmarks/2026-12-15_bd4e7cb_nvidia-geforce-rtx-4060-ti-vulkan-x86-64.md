# Vela Benchmark Results (2026-12-15 · `bd4e7cb`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `bd4e7cb` (`bd4e7cb18d22951f5f2dc023e0adc100d0b69d01eec109db2087bc5289a0f5fa`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 641872 | 3.734 | 9.247 | 13.815 | -- | 3.52 | 0.14 | 0.10 | 4.20 | 95.7 | 15900/35254 |
