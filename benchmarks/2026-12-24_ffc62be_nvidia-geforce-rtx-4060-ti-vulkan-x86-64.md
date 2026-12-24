# Vela Benchmark Results (2026-12-24 · `ffc62be`)

| Field | Value |
| --- | --- |
| Date | `2026-12-24` |
| Commit | `ffc62be` (`ffc62beb9628052c9a410a4ec3aad00b68a290715ed13330cc400ed476f73873`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1100x640` headless offscreen |

## Gameplay (1100x640)

A* route (78 expanded): 2468.64 ns. Nearest of 4099 targets: 411.31 ns SIMD, 3747.08 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 6.62 from rest, 12.29 moving. UI tap including input and layout: 22.15 for 2 buttons / 1 action, 85.22 for 16 buttons / 16 actions.

Extraction of 100000 objects (median): 150.6 us turning the camera, 150.6 us when one also dies and one is born.

UI label measurement (median ns): 5.44 short, 9.12 256-byte, 14.18 multiline.
