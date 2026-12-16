# Vela Benchmark Results (2026-12-17 · `3ba7138`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `3ba7138` (`3ba7138adf3a474e8367ee13e0a423f3e169306bf9e58dd3c91c50d9ebae6808`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 96

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 1.90 | 10.24 | 0.00 | 0.00 |
| Clean | 2.66 | 14.05 | 0.76 | 3.81 |
| Bodycam | 2.74 | 15.79 | 0.84 | 5.55 |
| Rain | 2.76 | 16.40 | 0.86 | 6.16 |
| Underwater | 2.77 | 14.45 | 0.87 | 4.21 |
