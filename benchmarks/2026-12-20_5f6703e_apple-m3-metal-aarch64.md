# Vela Benchmark Results (2026-12-20 · `5f6703e`)

| Field | Value |
| --- | --- |
| Date | `2026-12-20` |
| Commit | `5f6703e` (`5f6703e8eb6dea987798379133250366d401af312417f7e632cdd826a9a97cf6`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1600x900` headless offscreen |

## Pelagia — DRIFT (1600x900)

180 frames, 13000 live particles at end. One fixed tick per frame, including GPU completion for full frames.

| Workload | Mean (ms) | p95 (ms) |
| --- | ---: | ---: |
| Radial free surface | 0.4454 | 0.6417 |
| Coupled simulation | 0.5512 | 0.7887 |
| Full frame | 3.4313 | 4.6445 |

0 detonations, 0 missile misses, 0 ejected parcels, 0 peak liquid parcels.

0 core hits, 0 bulk water parcels, 0.000 J/kg primary expansion.

24578 surface nodes, 0 hits, 0 misses, 0 liquid parcels merged. Full frame includes surface reconstruction.
