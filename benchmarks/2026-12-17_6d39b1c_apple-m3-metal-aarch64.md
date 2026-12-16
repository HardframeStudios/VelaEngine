# Vela Benchmark Results (2026-12-17 · `6d39b1c`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `6d39b1c` (`6d39b1ca223cf1c4d282037ce93e9ffe28f45934b70e7f3c9bbfe72a690b54d1`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 96

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.39 | 4.44 | 0.00 | 0.00 |
| Clean | 0.51 | 4.80 | 0.12 | 0.36 |
| Bodycam | 0.53 | 4.96 | 0.13 | 0.52 |
| Rain | 0.52 | 5.15 | 0.13 | 0.71 |
| Underwater | 0.52 | 5.04 | 0.12 | 0.59 |
| Spatial | 0.35 | 4.14 | -0.04 | -0.30 |
| TAA | 0.37 | 4.37 | -0.03 | -0.07 |
| TAA + vectors | 0.37 | 4.42 | -0.02 | -0.02 |
