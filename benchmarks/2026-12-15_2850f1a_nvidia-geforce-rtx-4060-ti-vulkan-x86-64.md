# Vela Benchmark Results (2026-12-15 · `2850f1a`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `2850f1a` (`2850f1a7c5c0e4fe5fb7bea478266d383639ef027b8af11e87a4db80c62396c3`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.686 | 3.051 | 3.321 | -- | -- | -- | -- | -- | -- | 2.07 | -- | 2.13 | 315.2 |
| 1: CSM Uncached | 4.543 | 11.689 | 13.682 | 3.25 | -- | -- | -- | -- | -- | 2.81 | -- | 6.13 | 81.6 |
| 1+2: CSM + Shadow Cache | 1.175 | 5.796 | 6.209 | 0.78 | -- | -- | -- | -- | -- | 3.14 | -- | 3.98 | 169.6 |
| 1-3: + HDR + Prepass Split | 1.026 | 3.681 | 4.191 | 0.79 | 0.91 | -- | -- | -- | -- | 0.14 | 0.03 | 2.01 | 261.3 |
| 1-5: + GTAO/Bent + Contact | 1.076 | 4.139 | 4.904 | 0.79 | 0.92 | -- | 0.19 | 0.04 | -- | 0.14 | 0.03 | 2.24 | 231.4 |
| 1-6: + F+ Lights | 1.173 | 5.928 | 9.236 | 0.79 | 1.18 | 0.12 | 0.73 | 0.04 | -- | 0.15 | 0.03 | 3.22 | 158.6 |
| Sunset: + Haze + Shafts | 1.232 | 4.688 | 5.264 | 0.79 | 0.91 | 0.12 | 0.19 | 0.04 | 0.13 | 0.18 | 0.03 | 2.54 | 205.2 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 1.217 | 4.687 | 5.120 | 0.79 | 1.25 | -- | 0.13 | 0.18 | 2.74 | 209.6 | -- |
| ab: no retained table | 7629840 | 2.450 | 5.956 | 6.564 | 0.79 | 1.25 | -- | 0.13 | 0.18 | 2.74 | 163.6 | -- |
| ab: 512 mesh edits/frame | 263664 | 1.331 | 4.811 | 5.281 | 0.79 | 1.25 | -- | 0.13 | 0.18 | 2.74 | 202.2 | -- |
| ab: clusters | 102832 | 1.234 | 4.802 | 5.289 | 0.79 | 1.25 | 0.06 | 0.13 | 0.18 | 2.80 | 203.0 | -- |
| ab: clusters + occlusion | 102832 | 1.260 | 4.760 | 6.856 | 0.79 | 0.92 | 0.13 | 0.13 | 0.18 | 2.55 | 190.5 | 18340/33914 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.287 ms | 0.073 ms | 3.95x |
| `simd::cull_boxes_slabs` (4x) | 0.629 ms | 0.087 ms | 7.24x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.192 ms | 0.014 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.806 ms | 0.823 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.63 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 528.5 | 2.28x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1206.5 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1067.7 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 27436.1 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 14878 | 2.253 | 21.820 | 22.513 | 1.63 | 45.5 |
| shader: runtime GLSL #450 | 1206.5 | 16556 | 2.426 | 21.990 | 23.285 | 1.65 | 45.1 |
| shader: runtime TSL NodeMaterial | 528.5 | 6387 | 2.205 | 21.661 | 22.071 | 1.67 | 45.8 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.
