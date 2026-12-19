# Vela Benchmark Results (2026-12-20 · `3a512ff`)

| Field | Value |
| --- | --- |
| Date | `2026-12-20` |
| Commit | `3a512ff` (`3a512ff795ac74eadf50c45a2d0b337ad51252b62f84d94678e4edbaf44ca6f3`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1600x900` headless offscreen |

## Pelagia — DRIFT (1600x900)

180 frames, 13721 live particles at end. One fixed tick per frame, including GPU completion for full frames.

| Workload | Mean (ms) | p95 (ms) |
| --- | ---: | ---: |
| Radial free surface | 0.4415 | 0.7910 |
| Coupled simulation | 0.6644 | 1.5722 |
| Full frame | 3.6913 | 7.6363 |

24578 surface nodes, 1 hits, 1 misses, 79 liquid parcels merged. Full frame includes surface reconstruction.
