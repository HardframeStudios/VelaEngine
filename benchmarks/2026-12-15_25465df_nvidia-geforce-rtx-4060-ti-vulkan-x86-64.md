# Vela Benchmark Results (2026-12-15 · `25465df`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `25465df` (`25465dfb03abd959b13204e8752a3fa23161198724175bf6eb63e1503ed066cb`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 2.916 | 6.426 | 8.412 | -- | -- | -- | -- | -- | -- | 2.23 | -- | 2.29 | 146.6 |
| 1: CSM Uncached | 12.206 | 20.472 | 23.150 | 3.22 | -- | -- | -- | -- | -- | 2.93 | -- | 6.32 | 48.0 |
| 1+2: CSM + Shadow Cache | 3.467 | 8.824 | 11.390 | 0.71 | -- | -- | -- | -- | -- | 3.37 | -- | 4.13 | 104.6 |
| 1-3: + HDR + Prepass Split | 1.731 | 5.162 | 6.348 | 0.71 | 1.03 | -- | -- | -- | -- | 0.14 | 0.03 | 2.01 | 186.2 |
| 1-5: + GTAO/Bent + Contact | 1.407 | 5.129 | 5.968 | 0.71 | 1.08 | -- | 0.19 | 0.04 | -- | 0.14 | 0.03 | 2.30 | 186.6 |
| 1-6: + F+ Lights | 1.518 | 5.540 | 6.315 | 0.71 | 1.11 | 0.12 | 0.19 | 0.04 | -- | 0.15 | 0.03 | 2.46 | 177.8 |
| Sunset: + Haze + Shafts | 1.365 | 5.347 | 6.108 | 0.71 | 0.93 | 0.12 | 0.19 | 0.04 | 0.14 | 0.18 | 0.03 | 2.66 | 181.5 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 1.306 | 5.205 | 5.542 | 0.71 | 1.44 | -- | 0.13 | 0.18 | 2.95 | 185.3 | -- |
| ab: no retained table | 7629840 | 3.471 | 7.711 | 8.459 | 0.72 | 1.41 | -- | 0.21 | 0.18 | 3.06 | 127.1 | -- |
| ab: 512 mesh edits/frame | 263664 | 1.805 | 6.212 | 7.238 | 0.71 | 1.41 | -- | 0.34 | 0.18 | 3.24 | 156.2 | -- |
| ab: clusters | 102832 | 1.572 | 5.955 | 14.174 | 0.71 | 1.40 | 0.06 | 0.14 | 0.18 | 3.02 | 133.3 | -- |
| ab: clusters + occlusion | 102832 | 1.736 | 6.083 | 7.035 | 0.71 | 0.91 | 0.13 | 0.14 | 0.18 | 2.76 | 158.7 | 18461/33914 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.294 ms | 0.080 ms | 3.69x |
| `simd::cull_boxes_slabs` (4x) | 0.638 ms | 0.078 ms | 8.18x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.185 ms | 0.015 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.854 ms | 1.079 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.85 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 892.1 | 2.16x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1930.0 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1631.4 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 46501.9 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 14878 | 3.562 | 24.261 | 25.293 | 2.06 | 41.3 |
| shader: runtime GLSL #450 | 1930.0 | 16556 | 3.900 | 24.833 | 26.684 | 1.87 | 39.7 |
| shader: runtime TSL NodeMaterial | 892.1 | 6387 | 4.567 | 26.128 | 29.207 | 1.74 | 37.9 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.
