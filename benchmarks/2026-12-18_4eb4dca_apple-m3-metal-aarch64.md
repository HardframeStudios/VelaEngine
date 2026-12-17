# Vela Benchmark Results (2026-12-18 · `4eb4dca`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `4eb4dca` (`4eb4dcaedf219e9f213393904c4686f808a072f5b490d273ae70971ad7edb039`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1100x640` headless offscreen |

## Gameplay

A* route (78 expanded): 2203.55 ns. Nearest of 4099 targets: 660.68 ns SIMD, 5147.47 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 3.93 from rest, 9.07 moving. UI tap including input and layout: 22.56 for 2 buttons / 1 action, 111.32 for 16 buttons / 16 actions.
