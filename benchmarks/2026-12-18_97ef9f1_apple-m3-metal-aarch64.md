# Vela Benchmark Results (2026-12-18 · `97ef9f1`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `97ef9f1` (`97ef9f1a57d703bfa8b4ae071baba84f93355bd5864a89d0b338667e019439fc`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1100x640` headless offscreen |

## Gameplay

A* route (78 expanded): 2485.18 ns. Nearest of 4099 targets: 796.06 ns SIMD, 4732.71 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 4.01 from rest, 10.14 moving. UI tap including input and layout: 24.40 for 2 buttons / 1 action, 111.99 for 16 buttons / 16 actions.
