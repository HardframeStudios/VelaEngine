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

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 32

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.36 | 4.52 | 0.00 | 0.00 |
| Clean | 0.51 | 5.12 | 0.15 | 0.60 |
| Bodycam | 0.52 | 5.21 | 0.16 | 0.69 |
| Rain | 0.55 | 5.37 | 0.19 | 0.85 |
| Underwater | 0.52 | 5.08 | 0.16 | 0.56 |
