# Vela Benchmark Results (2026-12-17 · `ab2f50f`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `ab2f50f` (`ab2f50f1175e6c8576e10abdeb4b38302cbe82b401bc779fc6fdab0ac941b1da`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.22 | 3.03 | 315.5 | -- | -- | -- | 2.50 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.22 | 3.05 | 337.6 | -- | -- | -- | 1.81 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.16 | 2.51 | 384.2 | -- | -- | 1.93 | 1.17 | 0 | 0 |
| 3: Analytic Local Fog | 0.17 | 2.62 | 373.9 | -- | -- | -- | 1.17 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.18 | 4.16 | 237.3 | 2.00 | -- | 3.14 | 4.79 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.19 | 2.69 | 366.5 | -- | 0.95 | 1.89 | 2.21 | 6 | 230400 |
| 6: All 5 Combined | 0.20 | 2.74 | 362.5 | 0.06 | 0.75 | -- | 2.22 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.892 | 1.091 | 2.65x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 41.014 | 26.338 | 1.56x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.079 | 0.043 | 1.84x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.336 | 1.516 | 0.88x |
