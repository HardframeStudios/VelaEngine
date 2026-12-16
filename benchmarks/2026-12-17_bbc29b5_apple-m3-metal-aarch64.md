# Vela Benchmark Results (2026-12-17 · `bbc29b5`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `bbc29b5` (`bbc29b5ae8529dca483cb0a4c32c72b5d520d61e42566c2a60acf4bacf9fc800`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.23 | 3.90 | 221.3 | -- | -- | 4.52 | 3.28 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.26 | 3.38 | 298.3 | -- | -- | 1.59 | 1.88 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.17 | 2.53 | 376.3 | -- | -- | -- | 1.17 | 0 | 0 |
| 3: Analytic Local Fog | 0.18 | 2.63 | 363.4 | -- | -- | 1.70 | 1.17 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.18 | 4.15 | 240.3 | 2.18 | -- | -- | 4.81 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.19 | 2.68 | 374.4 | -- | 0.72 | -- | 2.18 | 6 | 230400 |
| 6: All 5 Combined | 0.20 | 2.77 | 361.0 | 0.06 | 0.77 | -- | 2.24 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.828 | 1.091 | 2.59x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.626 | 26.851 | 1.59x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.084 | 0.045 | 1.86x |
| Froxel `phi1(-u)` Integration (80x45x64) | 2.004 | 1.569 | 1.28x |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 60

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.33 | 3.02 | 0.00 | 0.00 |
| Clean | 0.49 | 3.77 | 0.16 | 0.74 |
| Bodycam | 0.43 | 3.76 | 0.10 | 0.74 |
| Rain | 0.44 | 3.87 | 0.12 | 0.84 |
| Underwater | 0.45 | 3.83 | 0.13 | 0.81 |
