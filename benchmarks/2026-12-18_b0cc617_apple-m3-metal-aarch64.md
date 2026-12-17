# Vela Benchmark Results (2026-12-18 · `b0cc617`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `b0cc617` (`b0cc617cfc0c865a9f10c4d5518bb0ba3a88e3a46f664fba621c314f294db567`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1100x640` headless offscreen |

## Gameplay

A* route (78 expanded): 2224.58 ns. Nearest of 4099 targets: 672.48 ns SIMD, 5105.36 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 5.05 from rest, 12.59 moving. UI tap including input and layout: 37.31 for 2 buttons / 1 action, 156.02 for 16 buttons / 16 actions.
