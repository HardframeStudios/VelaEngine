# Vela Benchmark Results (2026-12-18 · `7c804a4`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `7c804a4` (`7c804a4b59c8a91b49cc4ab36a0d4c9c5e70f16ff0272697cfaf8c53ca5b72a7`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1600x900` headless offscreen |

## Elytra — planetary swarm (1600x900)

131072 beetles, 4098 navigation cells, 180 frames, up to 8 CPU workers. One fixed tick per frame. Wall samples include GPU completion.

| Workload | Mean | p95 |
| --- | ---: | ---: |
| Simulation | 2.535 ms | 2.777 ms |
| Full frame | 6.233 ms | 6.528 ms |

51.71 million agent updates/s (simulation only). 9880 pickups, 8159 deliveries, 2842882 pursuit decisions and 15 route-field rebuilds.
