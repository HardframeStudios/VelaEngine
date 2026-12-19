# Vela Benchmark Results (2026-12-20 · `88d43b8`)

| Field | Value |
| --- | --- |
| Date | `2026-12-20` |
| Commit | `88d43b8` (`88d43b899fe710aab0336e210485ac48e47fafb4ff5bfbba354b43e0687e6b35`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1600x900` headless offscreen |

## Pelagia — OCEAN (1600x900)

180 frames, 18010 live particles at end. One fixed tick per frame, including GPU completion for full frames.

| Workload | Mean (ms) | p95 (ms) |
| --- | ---: | ---: |
| Wave stencil | 0.0514 | 0.0621 |
| Coupled simulation | 3.8933 | 4.1112 |
| Full frame | 6.2363 | 7.9110 |
