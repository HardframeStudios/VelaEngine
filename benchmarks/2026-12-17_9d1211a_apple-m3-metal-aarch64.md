# Vela Benchmark Results (2026-12-17 · `9d1211a`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `9d1211a` (`9d1211a8f0a2d0347cb4bb107556962919c4e060b75bc5971099ffae704110dc`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 96

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.30 | 3.52 | 0.00 | 0.00 |
| Clean | 0.47 | 4.17 | 0.17 | 0.64 |
| Bodycam | 0.49 | 4.32 | 0.19 | 0.80 |
| Rain | 0.48 | 4.52 | 0.18 | 1.00 |
| Underwater | 0.49 | 4.38 | 0.19 | 0.86 |
| Spatial | 0.32 | 3.53 | 0.02 | 0.01 |
| TAA | 0.33 | 3.74 | 0.03 | 0.22 |
| TAA + vectors | 0.33 | 3.75 | 0.03 | 0.23 |
| TAAU 67% | 0.33 | 2.66 | 0.02 | -0.86 |
| Dynamic 3ms | 0.34 | 3.81 | 0.04 | 0.29 |
