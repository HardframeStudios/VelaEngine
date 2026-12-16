# Vela Benchmark Results (2026-12-17 · `cd3ede3`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `cd3ede3` (`cd3ede31aa425714d2a18a7168cdcfdb2205957aac5e23f67dbadef9e036a109`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Shader gallery (90 frames, sync wall-clock)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 0.6751 | 1.6743 |
| Base map array | 0.6608 | 0.7659 |
| Runtime GLSL #version 450 | 0.6730 | 0.7558 |
| Runtime TSL NodeMaterial | 0.6709 | 0.8777 |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 30

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.32 | 3.91 | 0.00 | 0.00 |
| Clean | 0.47 | 3.69 | 0.15 | -0.22 |
| Bodycam | 0.48 | 3.73 | 0.16 | -0.19 |
| Rain | 0.49 | 3.98 | 0.17 | 0.07 |
| Underwater | 0.48 | 3.91 | 0.16 | -0.00 |
