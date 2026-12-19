# Vela Benchmark Results (2026-12-20 · `a17e6c7`)

| Field | Value |
| --- | --- |
| Date | `2026-12-20` |
| Commit | `a17e6c7` (`a17e6c735b11f887a289a1548fe1082a1e852003b698d7b21f6270d9285d19f0`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1600x900` headless offscreen |

## Pelagia — DRIFT (1600x900)

180 frames, 13000 live particles at end. One fixed tick per frame, including GPU completion for full frames.

| Workload | Mean (ms) | p95 (ms) |
| --- | ---: | ---: |
| Radial free surface | 0.3648 | 0.5572 |
| Coupled simulation | 0.4565 | 0.6838 |
| Full frame | 2.7479 | 3.8364 |

0 detonations, 0 missile misses, 0 ejected parcels, 0 peak liquid parcels.

0 core hits, 0 bulk water parcels, 0.000 J/kg primary expansion.

24578 surface nodes, 0 hits, 0 misses, 0 liquid parcels merged. Full frame includes surface reconstruction.
