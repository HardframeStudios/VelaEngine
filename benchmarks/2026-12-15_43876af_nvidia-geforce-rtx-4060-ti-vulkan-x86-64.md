# Vela Benchmark Results (2026-12-15 · `43876af`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `43876af` (`43876af504c1ca660a393becee4a9bc5c2defe0838614d5cd71c1feeb1212889`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 2.611 | 6.075 | 6.726 | -- | -- | -- | -- | -- | -- | 2.35 | -- | 2.41 | 155.6 |
| 1: CSM Uncached | 9.753 | 19.876 | 21.550 | 4.37 | -- | -- | -- | -- | -- | 3.92 | -- | 8.43 | 49.0 |
| 1+2: CSM + Shadow Cache | 3.972 | 12.008 | 13.737 | 1.21 | -- | -- | -- | -- | -- | 5.18 | -- | 6.57 | 78.1 |
| 1-3: + HDR + Prepass Split | 4.224 | 8.581 | 10.394 | 1.20 | 0.90 | -- | -- | -- | -- | 0.23 | 0.03 | 2.49 | 109.7 |
| 1-5: + GTAO/Bent + Contact | 3.937 | 8.769 | 9.859 | 1.20 | 0.90 | -- | 0.19 | 0.04 | -- | 0.24 | 0.03 | 2.73 | 109.5 |
| 1-6: + F+ Lights | 4.059 | 8.796 | 9.384 | 1.20 | 0.90 | 0.01 | 0.19 | 0.04 | -- | 0.24 | 0.03 | 2.74 | 109.2 |
| Sunset: + Haze + Shafts | 4.151 | 9.240 | 10.222 | 1.20 | 0.90 | 0.01 | 0.19 | 0.04 | 0.21 | 0.29 | 0.03 | 3.00 | 104.0 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 4.539 | 9.577 | 10.585 | 1.23 | 1.29 | -- | 0.21 | 0.29 | 3.31 | 101.9 | -- |
| ab: no retained table | 7629840 | 11.116 | 16.108 | 19.886 | 1.20 | 1.27 | -- | 0.21 | 0.29 | 3.28 | 59.1 | -- |
| ab: 512 mesh edits/frame | 263664 | 4.564 | 10.316 | 11.324 | 1.24 | 1.30 | -- | 0.22 | 0.29 | 3.33 | 93.7 | -- |
| ab: clusters | 102832 | 3.966 | 9.521 | 11.824 | 1.20 | 1.27 | 0.06 | 0.21 | 0.29 | 3.41 | 99.0 | -- |
| ab: clusters + occlusion | 102832 | 3.552 | 8.943 | 10.786 | 1.20 | 0.93 | 0.13 | 0.21 | 0.29 | 3.04 | 107.0 | 18784/33698 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.488 ms | 0.232 ms | 2.11x |
| `simd::cull_boxes_slabs` (4x) | 1.275 ms | 0.221 ms | 5.78x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 4.284 ms | 0.026 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 2.821 ms | 2.334 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 8.97 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 940.4 | 2.90x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2727.7 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2590.7 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 62568.6 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 5.034 | 26.624 | 27.769 | 2.04 | 37.5 |
| shader: runtime GLSL #450 | 2727.7 | 16550 | 4.687 | 25.954 | 27.096 | 2.04 | 38.0 |
| shader: runtime TSL NodeMaterial | 940.4 | 6387 | 5.514 | 27.146 | 29.444 | 1.94 | 36.2 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 0 | 0/35157 | 0 | 288/1681 (e1388 l25) | 0.196 | 4.480 | 7.623 | 0.07 | 0.09 | 0.15 | 0.12 | 0.76 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.48 | 1.30 | 638.7 | -- | -- | 0.11 | 0.43 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.38 | 1.12 | 820.7 | -- | -- | 0.15 | 0.45 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.50 | 1.43 | 718.3 | -- | -- | 0.16 | 0.47 | 0 | 0 |
| 3: Analytic Local Fog | 0.46 | 1.33 | 716.3 | -- | -- | 0.18 | 0.49 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.60 | 1.99 | 483.8 | 0.42 | -- | 0.15 | 0.87 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.67 | 1.69 | 521.9 | -- | 0.08 | 0.14 | 0.52 | 6 | 230400 |
| 6: All 5 Combined | 0.70 | 2.03 | 408.6 | 0.02 | 0.08 | 0.14 | 0.54 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 14.226 | 16.120 | 0.88x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 129.965 | 59.949 | 2.17x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.154 | 0.097 | 1.59x |
| Froxel `phi1(-u)` Integration (80x45x64) | 5.764 | 3.951 | 1.46x |
