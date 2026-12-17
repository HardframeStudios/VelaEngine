# Vela Benchmark Results (2026-12-18 · `65b8f51`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `65b8f51` (`65b8f516d5a660f3a5d999e2b9807ebaecaa141fb83ffd042709b89602896a55`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1600x900` headless offscreen |

## Elytra — planetary swarm (1600x900)

131072 beetles, 4098 navigation cells, 180 frames, up to 8 CPU workers. One fixed tick per frame. Wall samples include GPU completion.

| Workload | Mean | p95 |
| --- | ---: | ---: |
| Simulation | 2.205 ms | 2.888 ms |
| Full frame | 7.263 ms | 12.137 ms |

59.44 million agent updates/s (simulation only). 28418 pickups, 27606 deliveries, 4085331 pursuit decisions and 15 route-field rebuilds.
