# Vela Benchmark Results (2026-12-17 · `dd15916`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `dd15916` (`dd15916f74b6e8c4cfdd4bb5213b8d6a5d7afa92639317d511d67055a3f70efd`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 60

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.29 | 3.33 | 0.00 | 0.00 |
| Clean | 0.43 | 3.55 | 0.15 | 0.22 |
| Bodycam | 0.45 | 3.64 | 0.16 | 0.31 |
| Rain | 0.43 | 3.79 | 0.14 | 0.46 |
| Underwater | 0.44 | 3.74 | 0.15 | 0.41 |
