# Vela Benchmark Results (2026-12-21 · `5a10c49`)

| Field | Value |
| --- | --- |
| Date | `2026-12-21` |
| Commit | `5a10c49` (`5a10c49ccbe3fe545fd2f1b8cb898dcd2ebb33305574252a7bf51a026943f30a`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.20 | 3.13 | 290.8 | -- | -- | 2.06 | 1.47 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 3.34 | 292.3 | -- | -- | 2.12 | 1.44 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 3.41 | 285.4 | -- | -- | 2.24 | 1.44 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 3.55 | 273.2 | -- | -- | 2.36 | 1.45 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.22 | 5.29 | 184.5 | 2.73 | -- | 4.08 | 3.28 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.22 | 3.52 | 277.6 | -- | 1.16 | 2.65 | 1.71 | 6 | 230400 |
| 6: All 5 Combined | 0.23 | 3.60 | 272.6 | 0.07 | 0.87 | 2.75 | 1.75 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.846 | 1.091 | 2.61x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 41.552 | 26.931 | 1.54x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.083 | 0.046 | 1.80x |
| Froxel `phi1(-u)` Integration (80x45x64) | 2.043 | 0.454 | 4.50x |
