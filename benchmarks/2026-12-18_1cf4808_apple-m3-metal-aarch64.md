# Vela Benchmark Results (2026-12-18 · `1cf4808`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `1cf4808` (`1cf4808b4f4f209e47432db50a1510cd3c66f2691ec932c21951dbb5ad3e238c`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1100x640` headless offscreen |

## Gameplay

A* route (78 expanded): 2188.95 ns. Nearest of 4099 targets: 670.76 ns SIMD, 4926.68 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 4.74 from rest, 8.60 moving. UI tap including input and layout: 24.27 for 2 buttons / 1 action, 110.98 for 16 buttons / 16 actions.
