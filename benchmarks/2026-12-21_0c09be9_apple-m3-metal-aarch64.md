# Vela Benchmark Results (2026-12-21 · `0c09be9`)

| Field | Value |
| --- | --- |
| Date | `2026-12-21` |
| Commit | `0c09be9` (`0c09be920cb51a8dd295122e642651b433d69d57174d0107a36d6f7fa4f17885`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.21 | 2.97 | 325.9 | -- | -- | -- | 1.45 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 3.30 | 292.3 | -- | -- | 2.14 | 1.44 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.21 | 3.44 | 280.2 | -- | -- | 2.24 | 1.44 | 0 | 0 |
| 3: Analytic Local Fog | 0.21 | 3.55 | 271.5 | -- | -- | 2.35 | 1.45 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.22 | 5.27 | 185.6 | 2.72 | -- | 4.06 | 3.27 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.23 | 3.52 | 277.5 | -- | 1.15 | 2.34 | 1.71 | 6 | 230400 |
| 6: All 5 Combined | 0.24 | 3.60 | 271.9 | 0.06 | 0.80 | 2.44 | 1.76 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.881 | 1.097 | 2.63x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 40.940 | 26.760 | 1.53x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.083 | 0.044 | 1.89x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.307 | 0.457 | 2.86x |
