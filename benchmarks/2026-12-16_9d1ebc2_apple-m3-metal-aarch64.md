# Vela Benchmark Results (2026-12-16 · `9d1ebc2`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `9d1ebc2` (`9d1ebc28e82edd214db87dff6cabe21844e21d0710e1d5998f8acbc06c191fa7`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.673 | 24.215 | 36.931 | -- | -- | -- | -- | -- | -- | 20.88 | -- | 20.91 | 38.0 |
| 1: CSM Uncached | 3.227 | 55.680 | 69.911 | 33.02 | -- | -- | -- | -- | -- | 32.71 | -- | 65.68 | 17.2 |
| 1+2: CSM + Shadow Cache | 3.022 | 46.579 | 53.046 | 6.81 | -- | -- | -- | -- | -- | 36.06 | -- | 44.11 | 21.3 |
| 1-3: + HDR + Prepass Split | 0.881 | 15.369 | 25.980 | 12.92 | 7.68 | -- | -- | -- | -- | 2.04 | 2.20 | 24.61 | 57.4 |
| 1-5: + GTAO/Bent + Contact | 0.869 | 16.966 | 24.742 | 9.73 | 6.62 | -- | 2.32 | 0.90 | -- | 6.90 | 7.48 | 32.28 | 55.1 |
| 1-6: + F+ Lights | 0.968 | 19.885 | 28.977 | 13.60 | 7.77 | -- | 2.83 | 0.93 | -- | 8.89 | 8.67 | 41.27 | 46.8 |
| Sunset: + Haze + Shafts | 1.037 | 25.606 | 34.185 | 15.61 | 8.62 | -- | 4.63 | 1.27 | 2.82 | 8.14 | 7.87 | 48.42 | 38.6 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.854 | 25.547 | 29.558 | 18.50 | 12.24 | -- | 2.75 | 11.38 | 55.87 | 38.7 | -- |
| ab: no retained table | 7629840 | 2.646 | 20.329 | 33.049 | -- | 10.20 | -- | 2.12 | 9.86 | 28.71 | 44.1 | -- |
| ab: 512 mesh edits/frame | 263664 | 1.016 | 21.051 | 27.657 | 14.65 | 10.28 | -- | 2.12 | 9.66 | 42.69 | 44.9 | -- |
| ab: clusters | 102832 | 1.220 | 16.688 | 20.452 | 10.82 | 6.95 | 0.30 | 1.53 | 6.90 | 29.30 | 57.9 | -- |
| ab: clusters + occlusion | 102832 | 0.903 | 13.413 | 14.507 | 7.87 | 4.97 | 0.46 | 1.44 | 3.48 | 20.13 | 73.4 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.954 ms | 0.500 ms | 1.91x |
| `simd::cull_boxes_slabs` (4x) | 1.936 ms | 0.509 ms | 3.80x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 1.804 ms | 0.073 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.693 ms | 1.920 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 10.65 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 1200.4 | 3.27x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 3920.5 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2689.7 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 27722.6 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.283 | 89.421 | 90.435 | -- | 11.2 |
| shader: runtime GLSL #450 | 3920.5 | 16550 | 1.181 | 89.206 | 89.823 | -- | 11.2 |
| shader: runtime TSL NodeMaterial | 1200.4 | 6387 | 1.162 | 89.198 | 89.400 | -- | 11.2 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.036 | 6.262 | 7.725 | 2.11 | 2.58 | -- | -- | 5.86 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.038 | 6.266 | 7.718 | 2.11 | 2.58 | -- | -- | 5.86 |
| clusters | 0 | 0/35157 | 0 | -- | 0.054 | 2.407 | 2.871 | 0.11 | 0.20 | 0.09 | -- | 1.61 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.055 | 2.547 | 2.870 | 0.11 | 0.17 | 0.17 | -- | 1.42 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.037 | 0.036 | 1.02x | 0.053 |
| 62500 | 0.064 | 0.062 | 1.03x | 0.093 |
| 140625 | 0.141 | 0.139 | 1.01x | 0.069 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.24 | 2.99 | 341.9 | -- | -- | -- | 1.71 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 2.53 | 396.8 | -- | -- | -- | 1.53 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 2.61 | 384.6 | -- | -- | -- | 1.53 | 0 | 0 |
| 3: Analytic Local Fog | 0.19 | 2.73 | 368.0 | -- | -- | -- | 1.53 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.20 | 4.30 | 229.3 | 1.96 | -- | -- | 3.56 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.22 | 2.79 | 355.2 | -- | 0.62 | -- | 2.18 | 6 | 230400 |
| 6: All 5 Combined | 0.23 | 2.87 | 349.5 | 0.31 | 0.39 | -- | 2.28 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 3.916 | 1.811 | 2.16x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 41.607 | 26.775 | 1.55x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.082 | 0.045 | 1.84x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.301 | 1.543 | 0.84x |
