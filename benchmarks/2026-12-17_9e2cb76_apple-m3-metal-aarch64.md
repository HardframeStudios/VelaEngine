# Vela Benchmark Results (2026-12-17 · `9e2cb76`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `9e2cb76` (`9e2cb767597bd4f16a739baebbab83b3ce59053c40660d9b2525f0f863bd4a63`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 60

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.35 | 3.06 | 0.00 | 0.00 |
| Clean | 0.53 | 3.92 | 0.17 | 0.85 |
| Bodycam | 0.44 | 3.74 | 0.08 | 0.67 |
| Rain | 0.47 | 3.91 | 0.11 | 0.84 |
| Underwater | 0.47 | 3.81 | 0.11 | 0.74 |
