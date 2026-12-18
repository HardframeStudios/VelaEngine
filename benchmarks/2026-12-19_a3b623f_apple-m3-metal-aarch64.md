# Vela Benchmark Results (2026-12-19 · `a3b623f`)

| Field | Value |
| --- | --- |
| Date | `2026-12-19` |
| Commit | `a3b623f` (`a3b623f70774939304b8699935685c5389fdb7d293f259caefd9e4a494f5648b`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | Per workload (headless offscreen) |

## UI studio (1200x760)

70 nodes, 20 controls, 1216 quads in the final draw. Build, input and HUD encoding including landscape (last 120 frames): 19.91 us mean, 22.33 us p95. End to end: 0.412 ms/frame over 180 frames.

## Gameplay (1100x640)

A* route (78 expanded): 5480.55 ns. Nearest of 4099 targets: 2128.11 ns SIMD, 9602.50 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 15.62 from rest, 24.21 moving. UI tap including input and layout: 57.12 for 2 buttons / 1 action, 261.28 for 16 buttons / 16 actions.

UI label measurement (median ns): 19.39 short, 28.91 256-byte, 44.68 multiline.
