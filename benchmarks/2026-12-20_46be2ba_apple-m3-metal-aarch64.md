# Vela Benchmark Results (2026-12-20 · `46be2ba`)

| Field | Value |
| --- | --- |
| Date | `2026-12-20` |
| Commit | `46be2ba` (`46be2ba15c3c6b12eb17a35ff8c943d8e775cbadab02f9582922868532ddae7c`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 102832 | 0.814 | 14.136 | 15.341 | 6.91 | 6.54 | 0.42 | 1.81 | 4.38 | 11.88 | 69.6 | 13961/29836 |
