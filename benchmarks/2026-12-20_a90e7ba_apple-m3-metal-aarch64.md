# Vela Benchmark Results (2026-12-20 · `a90e7ba`)

| Field | Value |
| --- | --- |
| Date | `2026-12-20` |
| Commit | `a90e7ba` (`a90e7ba68d1d0271910044441d5e3001e6f89b8d239859133e58b19cef850a92`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 102832 | 2.744 | 20.673 | 31.728 | 3.72 | 7.55 | 0.54 | 1.89 | 5.81 | 14.58 | 44.9 | 8932/25547 |
