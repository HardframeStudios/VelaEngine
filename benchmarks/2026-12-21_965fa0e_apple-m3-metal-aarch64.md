# Vela Benchmark Results (2026-12-21 · `965fa0e`)

| Field | Value |
| --- | --- |
| Date | `2026-12-21` |
| Commit | `965fa0e` (`965fa0e3b66710f16fb54d90d53ae9669ebea556d63b83f83fae5e8cd2da71f2`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.21 | 3.06 | 297.1 | -- | -- | 2.30 | 1.46 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 3.30 | 293.9 | -- | -- | 2.13 | 1.44 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 3.40 | 288.2 | -- | -- | 2.53 | 1.44 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 3.54 | 277.3 | -- | -- | 2.35 | 1.44 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.21 | 5.27 | 185.3 | 2.73 | -- | 4.41 | 3.28 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.22 | 3.52 | 275.9 | -- | 1.15 | 2.67 | 1.71 | 6 | 230400 |
| 6: All 5 Combined | 0.23 | 3.59 | 272.2 | 0.06 | 1.15 | 2.86 | 1.77 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.880 | 1.091 | 2.64x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 41.087 | 26.791 | 1.53x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.084 | 0.044 | 1.91x |
| Froxel `phi1(-u)` Integration (80x45x64) | 2.029 | 0.476 | 4.27x |
