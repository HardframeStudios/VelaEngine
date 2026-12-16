# Vela Benchmark Results (2026-12-17 · `50277eb`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `50277eb` (`50277eb47e0e6628896acb5f72dfd635d89d26b74a16bd8fcaa2f323f0ebc1da`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 96

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.36 | 4.30 | 0.00 | 0.00 |
| Clean | 0.50 | 4.85 | 0.14 | 0.55 |
| Bodycam | 0.51 | 4.94 | 0.15 | 0.64 |
| Rain | 0.52 | 5.18 | 0.16 | 0.88 |
| Underwater | 0.51 | 5.03 | 0.15 | 0.72 |
| Spatial | 0.34 | 4.15 | -0.02 | -0.15 |
| TAA | 0.36 | 4.37 | -0.00 | 0.07 |
| TAA + vectors | 0.36 | 4.39 | -0.00 | 0.09 |
