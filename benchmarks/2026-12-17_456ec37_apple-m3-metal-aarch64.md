# Vela Benchmark Results (2026-12-17 · `456ec37`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `456ec37` (`456ec37bccc25663b5067e35af0cb54f8b8a38646cd36719b564423c108eca1c`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 60

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.27 | 2.96 | 0.00 | 0.00 |
| Clean | 0.43 | 3.52 | 0.16 | 0.56 |
| Bodycam | 0.43 | 3.62 | 0.16 | 0.67 |
| Rain | 0.43 | 3.78 | 0.16 | 0.83 |
| Underwater | 0.44 | 3.71 | 0.17 | 0.75 |
