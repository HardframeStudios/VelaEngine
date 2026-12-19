# Vela Benchmark Results (2026-12-20 · `195e1ca`)

| Field | Value |
| --- | --- |
| Date | `2026-12-20` |
| Commit | `195e1ca` (`195e1ca5bad3adaf552ab933d769c1ad5863071b50ba2c506f0b52c2317e7839`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 102832 | 0.891 | 15.974 | 31.731 | 7.47 | 7.29 | 0.48 | 2.10 | 5.00 | 13.38 | 46.6 | 15187/32141 |
