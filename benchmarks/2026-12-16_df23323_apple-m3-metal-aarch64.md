# Vela Benchmark Results (2026-12-16 · `df23323`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `df23323` (`df2332316262b7e2f9e51291a08cf21c3b910f1a4cb7706fd918997e3dc8b5a8`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.584 | 19.315 | 20.755 | -- | -- | -- | -- | -- | -- | 16.27 | -- | 16.24 | 51.5 |
| 1: CSM Uncached | 3.168 | 33.183 | 35.286 | 11.03 | -- | -- | -- | -- | -- | 20.99 | -- | 32.77 | 30.0 |
| 1+2: CSM + Shadow Cache | 0.763 | 29.183 | 31.542 | 3.06 | -- | -- | -- | -- | -- | 23.94 | -- | 27.36 | 34.1 |
| 1-3: + HDR + Prepass Split | 0.705 | 10.300 | 11.019 | 6.29 | 4.66 | -- | -- | -- | -- | 1.36 | 1.47 | 13.57 | 98.6 |
| 1-5: + GTAO/Bent + Contact | 0.662 | 11.673 | 12.747 | 6.58 | 4.97 | -- | 1.24 | 0.72 | -- | 5.29 | 5.44 | 23.53 | 85.7 |
| 1-6: + F+ Lights | 0.669 | 11.746 | 12.713 | 6.65 | 5.02 | -- | 1.18 | 0.74 | -- | 5.27 | 6.07 | 22.99 | 85.8 |
| Sunset: + Haze + Shafts | 0.680 | 13.244 | 14.566 | 6.67 | 4.83 | -- | 2.52 | 0.84 | 1.37 | 6.71 | 7.34 | 26.88 | 75.0 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.620 | 14.974 | 16.336 | 8.11 | 7.23 | -- | 1.77 | 7.20 | 28.35 | 66.6 | -- |
| ab: no retained table | 7629840 | 1.914 | 14.233 | 15.495 | -- | 6.84 | -- | 1.38 | 6.62 | 18.99 | 68.9 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.810 | 15.198 | 16.419 | 8.15 | 7.18 | -- | 1.70 | 7.24 | 30.28 | 65.9 | -- |
| ab: clusters | 102832 | 0.663 | 15.011 | 15.935 | 8.36 | 6.80 | 0.23 | 1.74 | 7.37 | 28.55 | 66.9 | -- |
| ab: clusters + occlusion | 102832 | 0.674 | 13.305 | 14.070 | 6.59 | 4.87 | 0.43 | 1.50 | 4.45 | 22.38 | 75.2 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.178 ms | 0.082 ms | 2.18x |
| `simd::cull_boxes_slabs` (4x) | 0.568 ms | 0.167 ms | 3.40x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.513 ms | 0.019 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.382 ms | 0.435 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.68 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 438.7 | 3.29x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1444.5 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1357.6 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 27172.0 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.467 | 106.356 | 109.536 | 21.77 | 9.4 |
| shader: runtime GLSL #450 | 1444.5 | 16550 | 1.428 | 105.527 | 107.376 | 20.79 | 9.5 |
| shader: runtime TSL NodeMaterial | 438.7 | 6387 | 1.450 | 106.223 | 109.000 | 21.05 | 9.4 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1514 ms** (7914 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.050 | 7.784 | 9.740 | 2.14 | 2.68 | -- | 1.96 | 7.79 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.051 | 7.737 | 9.912 | 2.12 | 2.66 | -- | 1.75 | 7.86 |
| clusters | 0 | 0/35157 | 0 | -- | 0.062 | 2.499 | 4.108 | 0.11 | 0.23 | 0.09 | 2.03 | 2.03 |
| clusters + occlusion | 0 | 0/35157 | 0 | 358/1942 (e1408 l28) | 0.062 | 2.469 | 3.899 | 0.11 | 0.17 | 0.16 | 1.44 | 1.79 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.035 | 0.035 | 1.01x | 0.033 |
| 62500 | 0.065 | 0.064 | 1.02x | 0.061 |
| 140625 | 0.147 | 0.144 | 1.02x | 0.052 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.22 | 2.36 | 366.6 | -- | -- | 1.65 | 1.60 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 2.56 | 356.4 | -- | -- | 1.51 | 1.59 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.20 | 2.72 | 336.5 | -- | -- | 1.59 | 1.60 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 2.74 | 321.7 | -- | -- | 2.11 | 1.59 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.21 | 4.71 | 200.8 | 2.10 | -- | 3.55 | 5.36 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.22 | 2.77 | 302.8 | -- | 0.74 | 2.36 | 2.21 | 6 | 230400 |
| 6: All 5 Combined | 0.22 | 2.88 | 302.6 | 0.07 | 0.76 | 1.83 | 2.36 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.864 | 1.092 | 2.62x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.173 | 27.054 | 1.56x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.093 | 0.047 | 2.00x |
| Froxel `phi1(-u)` Integration (80x45x64) | 2.064 | 1.597 | 1.29x |
