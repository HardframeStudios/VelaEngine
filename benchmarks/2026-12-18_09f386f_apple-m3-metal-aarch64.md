# Vela Benchmark Results (2026-12-18 · `09f386f`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `09f386f` (`09f386ffc28a5663a0aaf2399a84107ba613fa1a386d3c0a3441b598ef9b4c06`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1100x640` headless offscreen |

## Gameplay

A* route (78 expanded): 2429.90 ns. Nearest of 4099 targets: 673.99 ns SIMD, 4446.91 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 5.42 from rest, 9.27 moving. UI tap including input and layout: 27.20 for 2 buttons / 1 action, 127.33 for 16 buttons / 16 actions.
