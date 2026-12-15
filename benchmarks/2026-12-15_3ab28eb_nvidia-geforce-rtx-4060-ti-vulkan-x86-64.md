# Vela Benchmark Results (2026-12-15 · `3ab28eb`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `3ab28eb` (`3ab28eb8cc6d329260979390884c89df84cc7d712df220b4a18b6b52b0633bd9`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.24 | 0.81 | 1169.7 | -- | -- | 0.10 | 0.43 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.23 | 0.80 | 1192.6 | -- | -- | 0.11 | 0.44 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.23 | 0.81 | 1195.8 | -- | -- | 0.12 | 0.45 | 0 | 0 |
| 3: Analytic Local Fog | 0.25 | 0.84 | 1164.7 | -- | -- | 0.13 | 0.46 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.28 | 0.99 | 966.9 | 0.10 | -- | 0.13 | 0.55 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.30 | 0.94 | 1020.1 | -- | 0.04 | 0.12 | 0.47 | 6 | 230400 |
| 6: All 5 Combined | 0.35 | 1.12 | 834.6 | 0.09 | 0.04 | 0.13 | 0.58 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 13.406 | 7.212 | 1.86x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 55.693 | 27.283 | 2.04x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.163 | 0.106 | 1.54x |
| Froxel `phi1(-u)` Integration (80x45x64) | 4.573 | 2.628 | 1.74x |
