# Vela Benchmark Results (2026-12-16 · `852e9c8`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `852e9c8` (`852e9c8c08a6adc4018e9c683f13327939b41f9da751b64e1e55c7311d4b56bb`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.505 | 15.800 | 17.540 | -- | -- | -- | -- | -- | -- | 13.99 | -- | 0.24 | 62.1 |
| 1: CSM Uncached | 3.093 | 27.787 | 31.073 | 10.40 | -- | -- | -- | -- | -- | 17.74 | -- | 11.65 | 35.2 |
| 1+2: CSM + Shadow Cache | 0.678 | 23.771 | 26.623 | 3.07 | -- | -- | -- | -- | -- | 19.80 | -- | 20.37 | 41.2 |
| 1-3: + HDR + Prepass Split | 0.718 | 8.998 | 10.562 | 6.15 | 4.59 | -- | -- | -- | -- | 1.29 | 1.47 | 12.68 | 107.6 |
| 1-5: + GTAO/Bent + Contact | 0.572 | 9.816 | 10.165 | 6.40 | 4.61 | -- | 1.14 | 0.70 | -- | 4.25 | 4.76 | 19.63 | 101.1 |
| 1-6: + F+ Lights | 0.582 | 9.812 | 10.204 | 6.34 | 4.60 | -- | 1.14 | 0.70 | -- | 4.25 | 4.52 | 19.65 | 101.0 |
| Sunset: + Haze + Shafts | 0.555 | 11.031 | 11.489 | 6.20 | 4.62 | -- | 1.16 | 0.72 | 1.32 | 5.53 | -- | 22.25 | 89.9 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.509 | 12.327 | 12.638 | 7.64 | 6.43 | -- | 1.24 | 5.64 | 23.03 | 80.7 | -- |
| ab: no retained table | 7629840 | 1.784 | 12.126 | 12.385 | -- | 6.20 | -- | 1.01 | 5.38 | 14.91 | 82.1 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.716 | 12.570 | 14.263 | 7.66 | 6.44 | -- | 1.24 | 5.65 | 23.13 | 77.5 | -- |
| ab: clusters | 102832 | 0.548 | 12.213 | 13.344 | 8.03 | 6.08 | 0.23 | 1.22 | 5.74 | 23.36 | 80.5 | -- |
| ab: clusters + occlusion | 102832 | 0.580 | 11.141 | 12.903 | 6.22 | 4.80 | 0.42 | 1.25 | 3.75 | 19.27 | 86.8 | 18708/33702 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.182 ms | 0.093 ms | 1.96x |
| `simd::cull_boxes_slabs` (4x) | 0.592 ms | 0.183 ms | 3.23x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.517 ms | 0.019 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.365 ms | 0.389 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.70 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 425.7 | 3.17x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1350.1 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1305.3 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 26159.8 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.417 | 90.697 | 97.333 | 18.01 | 11.0 |
| shader: runtime GLSL #450 | 1350.1 | 16550 | 1.448 | 93.377 | 101.423 | 17.57 | 10.7 |
| shader: runtime TSL NodeMaterial | 425.7 | 6387 | 1.488 | 94.693 | 102.471 | 18.77 | 10.4 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1432 ms** (7892 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.043 | 5.990 | 7.528 | 1.86 | 2.41 | -- | 1.34 | 5.58 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.043 | 5.909 | 7.386 | 1.86 | 2.41 | -- | 1.74 | 5.54 |
| clusters | 0 | 0/35157 | 0 | -- | 0.058 | 2.264 | 2.787 | 0.10 | 0.20 | 0.09 | 1.66 | 1.90 |
| clusters + occlusion | 0 | 0/35157 | 0 | 370/1937 (e1375 l28) | 0.072 | 2.485 | 4.273 | 0.11 | 0.16 | 0.16 | 1.35 | 1.72 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.038 | 0.037 | 1.03x | 0.033 |
| 62500 | 0.067 | 0.064 | 1.06x | 0.061 |
| 140625 | 0.146 | 0.144 | 1.01x | 0.053 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.22 | 3.04 | 323.5 | -- | -- | 2.22 | 1.89 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.17 | 2.43 | 391.6 | -- | -- | 1.53 | 1.17 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.17 | 2.52 | 374.4 | -- | -- | 1.66 | 1.18 | 0 | 0 |
| 3: Analytic Local Fog | 0.18 | 2.62 | 359.9 | -- | -- | 1.74 | 1.17 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.18 | 4.21 | 226.5 | 2.01 | -- | 3.36 | 4.66 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.19 | 2.67 | 354.3 | -- | 0.75 | 1.82 | 2.19 | 6 | 230400 |
| 6: All 5 Combined | 0.22 | 2.78 | 342.0 | 0.07 | 0.77 | 1.85 | 2.27 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.838 | 1.097 | 2.59x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 41.565 | 27.866 | 1.49x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.083 | 0.046 | 1.81x |
| Froxel `phi1(-u)` Integration (80x45x64) | 2.076 | 1.578 | 1.32x |
