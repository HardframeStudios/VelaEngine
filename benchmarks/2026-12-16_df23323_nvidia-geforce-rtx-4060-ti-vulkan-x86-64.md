# Vela Benchmark Results (2026-12-16 · `df23323`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `df23323` (`df2332316262b7e2f9e51291a08cf21c3b910f1a4cb7706fd918997e3dc8b5a8`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.326 | 4.851 | 9.259 | -- | -- | -- | -- | -- | -- | 2.44 | -- | 2.49 | 163.8 |
| 1: CSM Uncached | 5.802 | 23.870 | 28.239 | 6.90 | -- | -- | -- | -- | -- | 8.30 | -- | 15.24 | 42.2 |
| 1+2: CSM + Shadow Cache | 1.750 | 14.439 | 16.857 | 0.52 | -- | -- | -- | -- | -- | 11.30 | -- | 11.84 | 70.8 |
| 1-3: + HDR + Prepass Split | 1.629 | 6.886 | 8.809 | 0.52 | 3.15 | -- | -- | -- | -- | 0.22 | 0.03 | 4.01 | 135.5 |
| 1-5: + GTAO/Bent + Contact | 1.375 | 6.740 | 9.433 | 0.52 | 3.15 | -- | 0.19 | 0.04 | -- | 0.22 | 0.03 | 4.24 | 136.5 |
| 1-6: + F+ Lights | 1.876 | 7.595 | 9.881 | 0.52 | 3.15 | -- | 0.19 | 0.04 | -- | 0.22 | 0.03 | 4.25 | 126.1 |
| Sunset: + Haze + Shafts | 2.077 | 10.558 | 11.948 | 0.52 | 3.16 | -- | 0.19 | 0.04 | 0.15 | 0.26 | 0.04 | 4.46 | 95.7 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 2.009 | 10.455 | 12.848 | 0.52 | 3.52 | -- | 0.29 | 0.27 | 4.70 | 96.8 | -- |
| ab: no retained table | 7629840 | 4.518 | 10.074 | 13.298 | -- | 3.54 | -- | 0.13 | 0.22 | 4.14 | 95.8 | -- |
| ab: 512 mesh edits/frame | 263664 | 2.204 | 10.476 | 13.557 | 0.52 | 3.52 | -- | 2.39 | 0.27 | 6.93 | 92.6 | -- |
| ab: clusters | 102832 | 2.207 | 10.829 | 13.861 | 0.52 | 3.51 | 0.06 | 2.40 | 0.27 | 6.99 | 90.5 | -- |
| ab: clusters + occlusion | 102832 | 1.793 | 9.933 | 12.632 | 0.52 | 3.19 | 0.11 | 0.15 | 0.26 | 4.49 | 100.0 | 18730/33698 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.326 ms | 0.135 ms | 2.42x |
| `simd::cull_boxes_slabs` (4x) | 1.262 ms | 0.221 ms | 5.72x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 3.516 ms | 0.031 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.899 ms | 1.082 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 7.80 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 956.2 | 2.86x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2736.8 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2596.7 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 58325.1 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 2.141 | 30.338 | 32.813 | 4.09 | 34.0 |
| shader: runtime GLSL #450 | 2736.8 | 16550 | 2.842 | 30.234 | 31.924 | 4.00 | 33.7 |
| shader: runtime TSL NodeMaterial | 956.2 | 6387 | 2.918 | 30.366 | 33.647 | 4.02 | 33.2 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1633 ms** (7900 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.061 | 5.247 | 6.546 | 0.48 | 0.60 | -- | 0.06 | 1.29 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.061 | 5.822 | 6.274 | 0.48 | 0.60 | -- | 0.06 | 1.31 |
| clusters | 0 | 0/35157 | 0 | -- | 0.071 | 2.674 | 2.875 | 0.04 | 0.06 | 0.04 | 0.06 | 0.36 |
| clusters + occlusion | 0 | 0/35157 | 0 | 368/1939 (e1403 l28) | 0.081 | 2.725 | 3.234 | 0.04 | 0.05 | 0.07 | 0.06 | 0.39 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.048 | 0.036 | 1.34x | 0.052 |
| 62500 | 0.078 | 0.064 | 1.23x | 0.095 |
| 140625 | 0.202 | 0.195 | 1.03x | 0.083 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.37 | 2.75 | 367.8 | -- | -- | 0.11 | 0.42 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.28 | 2.77 | 384.6 | -- | -- | 0.15 | 0.45 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.28 | 2.79 | 382.4 | -- | -- | 0.17 | 0.46 | 0 | 0 |
| 3: Analytic Local Fog | 0.30 | 2.81 | 370.7 | -- | -- | 0.19 | 0.48 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.29 | 3.11 | 330.9 | 0.34 | -- | 0.15 | 0.80 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.34 | 2.86 | 340.2 | -- | 0.09 | 0.14 | 0.53 | 6 | 230400 |
| 6: All 5 Combined | 0.34 | 2.89 | 352.6 | 0.02 | 0.09 | 0.14 | 0.55 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 6.718 | 2.737 | 2.45x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 104.840 | 60.539 | 1.73x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.152 | 0.102 | 1.49x |
| Froxel `phi1(-u)` Integration (80x45x64) | 4.957 | 2.610 | 1.90x |
