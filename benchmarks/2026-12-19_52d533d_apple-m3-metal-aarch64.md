# Vela Benchmark Results (2026-12-19 · `52d533d`)

| Field | Value |
| --- | --- |
| Date | `2026-12-19` |
| Commit | `52d533d` (`52d533d30c6bb3357dd69755c079bb2944adc059ffee98246b003f21d589fa68`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1100x640` headless offscreen |

## Gameplay

A* route (78 expanded): 4941.69 ns. Nearest of 4099 targets: 1564.19 ns SIMD, 8141.79 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 11.28 from rest, 19.12 moving. UI tap including input and layout: 57.20 for 2 buttons / 1 action, 235.25 for 16 buttons / 16 actions.

UI label measurement (median ns): 20.10 short, 385.74 256-byte, 208.39 multiline.
