# Vela Benchmark Results (2026-12-20 · `76a308b`)

| Field | Value |
| --- | --- |
| Date | `2026-12-20` |
| Commit | `76a308b` (`76a308b3bbd36e1d1acfe16cf75ecd478b63b0d1760a8a3769c723ac1cb45a6a`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1600x900` headless offscreen |

## Pelagia — DRIFT (1600x900)

180 frames, 13000 live particles at end. One fixed tick per frame, including GPU completion for full frames.

| Workload | Mean (ms) | p95 (ms) |
| --- | ---: | ---: |
| Radial free surface | 0.3847 | 0.5643 |
| Coupled simulation | 0.4806 | 0.6977 |
| Full frame | 2.9531 | 4.3014 |

0 detonations, 0 missile misses, 0 ejected parcels, 0 peak liquid parcels.

0 core hits, 0 bulk water parcels, 0.000 J/kg primary expansion.

24578 surface nodes, 0 hits, 0 misses, 0 liquid parcels merged. Full frame includes surface reconstruction.
