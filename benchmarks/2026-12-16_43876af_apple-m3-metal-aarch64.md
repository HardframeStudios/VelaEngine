# Vela Benchmark Results (2026-12-16 · `43876af`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `43876af` (`43876af504c1ca660a393becee4a9bc5c2defe0838614d5cd71c1feeb1212889`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 2.237 | 21.989 | 24.428 | -- | -- | -- | -- | -- | -- | 16.70 | -- | 16.74 | 44.9 |
| 1: CSM Uncached | 3.854 | 40.433 | 43.025 | 24.52 | -- | -- | -- | -- | -- | 22.25 | -- | 47.04 | 24.6 |
| 1+2: CSM + Shadow Cache | 1.032 | 34.543 | 36.579 | 7.94 | -- | -- | -- | -- | -- | 27.66 | -- | 36.17 | 28.9 |
| 1-3: + HDR + Prepass Split | 1.014 | 13.186 | 14.597 | 10.81 | 5.22 | -- | -- | -- | -- | 1.70 | 1.58 | 20.09 | 75.1 |
| 1-5: + GTAO/Bent + Contact | 0.952 | 14.925 | 16.253 | 11.71 | 5.25 | -- | 1.54 | 0.79 | -- | 5.47 | 5.51 | 30.09 | 66.7 |
| 1-6: + F+ Lights | 0.960 | 15.211 | 16.265 | 12.20 | 5.27 | 0.03 | 1.82 | 1.02 | -- | 5.56 | 2.83 | 31.25 | 65.9 |
| Sunset: + Haze + Shafts | 0.943 | 16.540 | 17.362 | 9.78 | 4.83 | 0.03 | 2.77 | 1.02 | 2.19 | 3.92 | 3.82 | 28.06 | 60.0 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 1.015 | 16.743 | 18.812 | 10.92 | 6.60 | -- | 1.96 | 6.59 | 29.85 | 58.1 | -- |
| ab: no retained table | 7629840 | 2.134 | 19.334 | 20.430 | 11.66 | 7.08 | -- | 1.84 | 7.50 | 35.46 | 51.8 | -- |
| ab: 512 mesh edits/frame | 263664 | 1.190 | 16.720 | 18.473 | 10.95 | 6.59 | -- | 1.96 | 6.56 | 29.95 | 58.3 | -- |
| ab: clusters | 102832 | 1.046 | 17.750 | 19.210 | 12.62 | 6.72 | 0.24 | 1.80 | 7.78 | 36.13 | 55.7 | -- |
| ab: clusters + occlusion | 102832 | 0.954 | 16.600 | 17.279 | 9.47 | 5.43 | 0.43 | 2.65 | 4.26 | 25.85 | 60.0 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.266 ms | 0.143 ms | 1.86x |
| `simd::cull_boxes_slabs` (4x) | 0.572 ms | 0.168 ms | 3.40x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.287 ms | 0.016 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.682 ms | 0.686 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.53 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 436.1 | 3.26x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1423.8 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1358.0 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 26994.4 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 8.038 | 115.237 | 119.538 | 21.95 | 8.7 |
| shader: runtime GLSL #450 | 1423.8 | 16550 | 8.159 | 115.973 | 118.321 | 21.73 | 8.6 |
| shader: runtime TSL NodeMaterial | 436.1 | 6387 | 8.166 | 115.286 | 117.381 | 21.73 | 8.7 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.051 | 7.872 | 10.121 | 2.18 | 2.66 | -- | 1.68 | 7.91 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.052 | 7.933 | 9.845 | 2.13 | 2.67 | -- | 2.06 | 7.85 |
| clusters | 0 | 0/35157 | 0 | -- | 0.063 | 2.763 | 4.187 | 0.12 | 0.21 | 0.10 | 1.46 | 1.87 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.069 | 2.950 | 4.510 | 0.12 | 0.18 | 0.17 | 1.13 | 1.57 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.038 | 0.037 | 1.03x | 0.054 |
| 62500 | 0.067 | 0.064 | 1.03x | 0.094 |
| 140625 | 0.146 | 0.147 | 1.00x | 0.069 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.24 | 2.94 | 318.1 | -- | -- | 1.40 | 1.94 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.23 | 2.71 | 333.5 | -- | -- | 1.78 | 1.65 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.23 | 2.83 | 321.7 | -- | -- | 1.97 | 1.57 | 0 | 0 |
| 3: Analytic Local Fog | 0.23 | 2.97 | 302.3 | -- | -- | 1.61 | 1.58 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.25 | 5.44 | 180.5 | 2.30 | -- | 5.23 | 4.49 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.28 | 3.02 | 298.1 | -- | 0.64 | 2.21 | 2.25 | 6 | 230400 |
| 6: All 5 Combined | 0.30 | 3.22 | 278.4 | 0.32 | 0.41 | 1.94 | 2.41 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 4.010 | 1.881 | 2.13x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.353 | 27.165 | 1.56x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.083 | 0.044 | 1.88x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.774 | 1.609 | 1.10x |
