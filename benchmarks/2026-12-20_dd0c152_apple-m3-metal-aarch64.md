# Vela Benchmark Results (2026-12-20 · `dd0c152`)

| Field | Value |
| --- | --- |
| Date | `2026-12-20` |
| Commit | `dd0c152` (`dd0c152c6247c733a3f0b029a8765bc398280c265307f7ad7b2a1f039153c9ab`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1600x900` headless offscreen |

## Pelagia — DRIFT (1600x900)

180 frames, 14486 live particles at end. One fixed tick per frame, including GPU completion for full frames.

| Workload | Mean (ms) | p95 (ms) |
| --- | ---: | ---: |
| Radial free surface | 0.0910 | 0.6377 |
| Coupled simulation | 0.3785 | 0.8830 |
| Full frame | 2.9176 | 5.9940 |

7 detonations, 0 missile misses, 687 ejected parcels, 584 peak liquid parcels.

2 core hits, 37 pieces, 4.264 J/kg coupled energy.

24578 surface nodes, 0 hits, 0 misses, 0 liquid parcels merged. Full frame includes surface reconstruction.
