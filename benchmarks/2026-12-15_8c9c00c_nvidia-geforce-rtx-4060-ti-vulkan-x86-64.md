# Vela Benchmark Results (2026-12-15 · `8c9c00c`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `8c9c00c` (`8c9c00cfd3f42725393b3119baa285a255316b0a4e8fceece1ad69e58a62ec63`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 3.373 | 6.918 | 10.440 | -- | -- | -- | -- | -- | -- | 2.36 | -- | 2.42 | 128.8 |
| 1: CSM Uncached | 10.772 | 21.745 | 35.767 | 4.47 | -- | -- | -- | -- | -- | 3.95 | -- | 8.45 | 40.8 |
| 1+2: CSM + Shadow Cache | 4.007 | 11.758 | 12.748 | 1.21 | -- | -- | -- | -- | -- | 5.01 | -- | 6.29 | 80.9 |
| 1-3: + HDR + Prepass Split | 3.909 | 8.682 | 8.797 | 1.21 | 0.90 | -- | -- | -- | -- | 0.23 | 0.03 | 2.50 | 114.0 |
| 1-5: + GTAO/Bent + Contact | 4.319 | 9.593 | 10.597 | 1.21 | 0.90 | -- | 0.19 | 0.04 | -- | 0.24 | 0.03 | 2.75 | 104.2 |
| 1-6: + F+ Lights | 4.003 | 8.991 | 9.899 | 1.23 | 0.91 | 0.01 | 0.19 | 0.04 | -- | 0.24 | 0.03 | 2.80 | 106.1 |
| Sunset: + Haze + Shafts | 4.008 | 9.629 | 11.709 | 1.23 | 0.92 | 0.01 | 0.19 | 0.04 | 0.22 | 0.29 | 0.03 | 3.07 | 100.7 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 4.300 | 10.437 | 14.472 | 1.32 | 1.30 | -- | 0.22 | 0.29 | 3.46 | 86.7 | -- |
| ab: no retained table | 7629840 | 8.324 | 14.009 | 18.833 | 1.24 | 1.27 | -- | 0.22 | 0.29 | 3.43 | 68.0 | -- |
| ab: 512 mesh edits/frame | 263664 | 5.022 | 11.044 | 15.768 | 1.23 | 1.28 | -- | 0.22 | 0.29 | 3.38 | 84.8 | -- |
| ab: clusters | 102832 | 4.165 | 9.867 | 11.137 | 1.23 | 1.26 | 0.06 | 0.22 | 0.29 | 3.39 | 94.4 | -- |
| ab: clusters + occlusion | 102832 | 4.197 | 9.756 | 11.725 | 1.24 | 0.93 | 0.14 | 0.22 | 0.29 | 3.09 | 95.6 | 18784/33698 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.497 ms | 0.231 ms | 2.15x |
| `simd::cull_boxes_slabs` (4x) | 1.243 ms | 0.219 ms | 5.67x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 4.194 ms | 0.027 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 2.548 ms | 2.765 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 7.91 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 970.5 | 2.88x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2799.0 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2658.1 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 60976.9 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 5.365 | 26.528 | 28.051 | 2.00 | 37.5 |
| shader: runtime GLSL #450 | 2799.0 | 16550 | 3.999 | 25.300 | 37.185 | 2.01 | 36.0 |
| shader: runtime TSL NodeMaterial | 970.5 | 6387 | 5.252 | 26.120 | 27.287 | 1.80 | 38.0 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 0 | 0/35157 | 0 | 288/1681 (e1388 l25) | 0.146 | 1.639 | 3.710 | 0.03 | 0.05 | 0.08 | 0.06 | 0.39 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.65 | 3.67 | 265.9 | -- | -- | 0.29 | 1.07 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.35 | 1.15 | 819.0 | -- | -- | 0.15 | 0.45 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.38 | 1.38 | 644.6 | -- | -- | 0.17 | 0.47 | 0 | 0 |
| 3: Analytic Local Fog | 0.37 | 1.18 | 843.9 | -- | -- | 0.19 | 0.49 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.45 | 1.73 | 589.0 | 0.42 | -- | 0.15 | 0.87 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.45 | 1.36 | 764.9 | -- | 0.08 | 0.14 | 0.52 | 6 | 230400 |
| 6: All 5 Combined | 0.46 | 1.36 | 701.7 | 0.02 | 0.09 | 0.14 | 0.55 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 20.971 | 13.899 | 1.51x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 118.066 | 58.555 | 2.02x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.144 | 0.094 | 1.53x |
| Froxel `phi1(-u)` Integration (80x45x64) | 5.844 | 3.972 | 1.47x |
