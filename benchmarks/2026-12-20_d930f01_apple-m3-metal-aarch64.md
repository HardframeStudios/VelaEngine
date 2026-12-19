# Vela Benchmark Results (2026-12-20 · `d930f01`)

| Field | Value |
| --- | --- |
| Date | `2026-12-20` |
| Commit | `d930f01` (`d930f01184154e4bca691eab683a25292653653c2498017002394420c0c4a051`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 102832 | 0.978 | 10.525 | 33.557 | 0.29 | 3.88 | 0.25 | 1.44 | 3.46 | 7.87 | 59.9 | 4257/15700 |
