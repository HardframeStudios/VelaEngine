# Vela Benchmark Results (2026-12-17 · `f4ae574`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `f4ae574` (`f4ae574e1e54ade89c24f20c4e859b96571151a558860e846da7f3e023eb779a`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 96

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.29 | 3.63 | 0.00 | 0.00 |
| Clean | 0.49 | 4.35 | 0.20 | 0.71 |
| Bodycam | 0.49 | 4.44 | 0.21 | 0.81 |
| Rain | 0.50 | 4.72 | 0.21 | 1.09 |
| Underwater | 0.49 | 4.52 | 0.21 | 0.89 |
| Spatial | 0.33 | 3.70 | 0.04 | 0.07 |
| TAA | 0.35 | 3.89 | 0.06 | 0.26 |
| TAA + vectors | 0.35 | 3.94 | 0.07 | 0.30 |
| TAAU 67% | 0.34 | 2.76 | 0.05 | -0.87 |
| Dynamic 3ms | 0.35 | 3.92 | 0.07 | 0.28 |
| TAA + SSR | 0.35 | 4.30 | 0.06 | 0.67 |
