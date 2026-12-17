# Vela Benchmark Results (2026-12-18 · `bde81c9`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `bde81c9` (`bde81c97aeecdd971cbb52bd379bc54384286ba866985a529864893bb5cb7861`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1100x640` headless offscreen |

## Gameplay

A* route (78 expanded): 2188.79 ns. Nearest of 4099 targets: 663.68 ns SIMD, 5168.52 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 3.95 from rest, 8.98 moving. UI tap including input and layout: 22.74 for 2 buttons / 1 action, 109.33 for 16 buttons / 16 actions.
