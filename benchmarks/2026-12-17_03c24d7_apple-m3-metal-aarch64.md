# Vela Benchmark Results (2026-12-17 · `03c24d7`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `03c24d7` (`03c24d75f781c080557df72cd03a6b72d6be97d1fdca35d8aabe5e2fe238707c`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 96

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.30 | 3.66 | 0.00 | 0.00 |
| Clean | 0.46 | 4.32 | 0.17 | 0.66 |
| Bodycam | 0.48 | 4.47 | 0.18 | 0.81 |
| Rain | 0.49 | 4.68 | 0.19 | 1.02 |
| Underwater | 0.48 | 4.55 | 0.19 | 0.89 |
| Spatial | 0.32 | 3.70 | 0.02 | 0.04 |
| TAA | 0.34 | 3.92 | 0.04 | 0.26 |
| TAA + vectors | 0.34 | 3.98 | 0.04 | 0.32 |
| TAAU 67% | 0.33 | 2.76 | 0.03 | -0.90 |
| Dynamic 2.5ms | 0.34 | 3.49 | 0.05 | -0.17 |
| TAA + SSR | 0.34 | 4.29 | 0.04 | 0.63 |
