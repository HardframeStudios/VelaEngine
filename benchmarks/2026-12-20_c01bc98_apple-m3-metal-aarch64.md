# Vela Benchmark Results (2026-12-20 · `c01bc98`)

| Field | Value |
| --- | --- |
| Date | `2026-12-20` |
| Commit | `c01bc98` (`c01bc98683ab4e41f3c076538d355ccac61b64c2f4b94db679562406fd854d0f`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1600x900` headless offscreen |

## Pelagia — DRIFT (1600x900)

180 frames, 18020 live particles at end. One fixed tick per frame, including GPU completion for full frames.

| Workload | Mean (ms) | p95 (ms) |
| --- | ---: | ---: |
| Radial free surface | 0.0828 | 0.5047 |
| Coupled simulation | 2.9599 | 4.8377 |
| Full frame | 7.0203 | 12.6724 |

7 detonations, 0 missile misses, 436 ejected parcels, 436 peak liquid parcels.

2 core hits, 4877 bulk water parcels, 7.332 J/kg primary expansion.

24578 surface nodes, 0 hits, 0 misses, 0 liquid parcels merged. Full frame includes surface reconstruction.
