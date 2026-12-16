# Vela Benchmark Results (2026-12-16 · `c96ad78`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `c96ad78` (`c96ad78041bf0e010eca5fa3f8cf7403d565aebb0230424638538d426d0fd978`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 2.307 | 5.761 | 6.470 | -- | -- | -- | -- | -- | -- | 2.31 | -- | 2.36 | 163.6 |
| 1: CSM Uncached | 6.920 | 14.780 | 16.819 | 2.40 | -- | -- | -- | -- | -- | 3.76 | -- | 6.21 | 65.4 |
| 1+2: CSM + Shadow Cache | 2.566 | 9.153 | 11.061 | 0.50 | -- | -- | -- | -- | -- | 4.66 | -- | 5.20 | 103.6 |
| 1-3: + HDR + Prepass Split | 2.340 | 5.509 | 6.971 | 0.51 | 0.93 | -- | -- | -- | -- | 0.21 | 0.03 | 1.78 | 170.7 |
| 1-5: + GTAO/Bent + Contact | 2.345 | 5.826 | 7.466 | 0.51 | 0.90 | -- | 0.18 | 0.04 | -- | 0.22 | 0.03 | 1.99 | 159.6 |
| 1-6: + F+ Lights | 2.290 | 6.747 | 6.942 | 0.52 | 0.93 | -- | 0.19 | 0.04 | -- | 0.22 | 0.03 | 2.04 | 148.9 |
| Sunset: + Haze + Shafts | 2.399 | 6.675 | 8.732 | 0.52 | 0.93 | -- | 0.19 | 0.04 | 0.16 | 0.26 | 0.03 | 2.23 | 141.4 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 2.464 | 6.186 | 6.885 | 0.52 | 1.27 | -- | 0.16 | 0.26 | 2.47 | 154.2 | -- |
| ab: no retained table | 7629840 | 8.014 | 11.291 | 13.085 | -- | 1.27 | -- | 0.14 | 0.22 | 1.89 | 86.9 | -- |
| ab: 512 mesh edits/frame | 263664 | 2.597 | 6.773 | 7.753 | 0.52 | 1.27 | -- | 0.16 | 0.26 | 2.47 | 139.5 | -- |
| ab: clusters | 102832 | 2.389 | 6.816 | 7.853 | 0.51 | 1.26 | 0.06 | 0.16 | 0.26 | 2.52 | 138.2 | -- |
| ab: clusters + occlusion | 102832 | 2.412 | 6.791 | 7.788 | 0.51 | 0.91 | 0.11 | 0.15 | 0.26 | 2.20 | 143.3 | 18730/33698 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.328 ms | 0.140 ms | 2.34x |
| `simd::cull_boxes_slabs` (4x) | 1.280 ms | 0.217 ms | 5.90x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 5.271 ms | 0.031 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.141 ms | 1.412 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 7.86 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 951.8 | 2.95x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2807.2 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2634.3 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 61482.0 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 3.114 | 29.129 | 31.944 | 2.81 | 33.8 |
| shader: runtime GLSL #450 | 2807.2 | 16550 | 2.768 | 35.525 | 40.056 | 4.29 | 28.7 |
| shader: runtime TSL NodeMaterial | 951.8 | 6387 | 2.785 | 36.266 | 40.363 | 4.28 | 27.9 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.088 | 2.023 | 2.998 | 0.44 | 0.60 | -- | 0.06 | 1.27 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.103 | 2.082 | 3.774 | 0.44 | 0.59 | -- | 0.06 | 1.26 |
| clusters | 0 | 0/35157 | 0 | -- | 0.084 | 0.960 | 2.801 | 0.03 | 0.06 | 0.03 | 0.06 | 0.34 |
| clusters + occlusion | 0 | 0/35157 | 0 | 374/1904 (e1405 l28) | 0.086 | 1.016 | 2.737 | 0.03 | 0.05 | 0.06 | 0.06 | 0.37 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.043 | 0.038 | 1.13x | 0.053 |
| 62500 | 0.077 | 0.070 | 1.09x | 0.099 |
| 140625 | 0.240 | 0.263 | 0.91x | 0.223 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.57 | 2.72 | 433.1 | -- | -- | 0.11 | 0.42 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.52 | 2.72 | 447.9 | -- | -- | 0.15 | 0.45 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.35 | 1.10 | 582.8 | -- | -- | 0.17 | 0.46 | 0 | 0 |
| 3: Analytic Local Fog | 0.62 | 2.79 | 371.2 | -- | -- | 0.19 | 0.48 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.51 | 3.11 | 356.2 | 0.34 | -- | 0.15 | 0.80 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.60 | 2.84 | 401.2 | -- | 0.09 | 0.14 | 0.53 | 6 | 230400 |
| 6: All 5 Combined | 0.53 | 1.43 | 522.7 | 0.02 | 0.07 | 0.14 | 0.52 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 6.754 | 3.244 | 2.08x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 107.904 | 62.296 | 1.73x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.149 | 0.101 | 1.47x |
| Froxel `phi1(-u)` Integration (80x45x64) | 5.973 | 4.374 | 1.37x |
