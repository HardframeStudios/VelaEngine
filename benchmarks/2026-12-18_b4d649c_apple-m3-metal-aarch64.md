# Vela Benchmark Results (2026-12-18 · `b4d649c`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `b4d649c` (`b4d649c8b04b9627b0086cfa6aa2dc882fe01a0e30f6d3b3bd84f4a000dab176`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1100x640` headless offscreen |

## Gameplay

A* route (78 expanded): 2373.46 ns. Nearest of 4099 targets: 670.01 ns SIMD, 5069.93 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 4.96 from rest, 11.31 moving. UI tap including input and layout: 23.05 for 2 buttons / 1 action, 109.95 for 16 buttons / 16 actions.
