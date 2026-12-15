# Vela Benchmark Results (2026-12-15 · `438006b`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `438006b` (`438006b5e763cf7dc236612a27a04b4c69d4c7dfa5d0bbbe2f8c063f30283fb6`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.330 | 4.022 | 5.206 | -- | -- | -- | -- | -- | -- | 2.05 | -- | 2.11 | 234.0 |
| 1: CSM Uncached | 4.655 | 11.805 | 12.748 | 3.07 | -- | -- | -- | -- | -- | 2.78 | -- | 5.91 | 83.4 |
| 1+2: CSM + Shadow Cache | 1.502 | 7.343 | 8.395 | 1.54 | -- | -- | -- | -- | -- | 3.17 | -- | 4.89 | 132.3 |
| 1-3: + HDR + Prepass Split | 1.367 | 5.332 | 6.565 | 1.54 | 1.00 | -- | -- | -- | -- | 0.13 | -- | 2.82 | 179.2 |
| 1-5: + GTAO/Bent + Contact | 2.963 | 8.230 | 13.589 | 1.55 | 1.00 | -- | 0.19 | 0.04 | -- | 0.13 | -- | 3.05 | 107.6 |
| 1-6: + F+ Lights | 3.540 | 9.636 | 14.877 | 1.55 | 1.03 | 0.13 | 0.19 | 0.04 | -- | 0.14 | -- | 3.40 | 97.3 |
| Sunset: + Haze + Shafts | 2.948 | 8.694 | 14.585 | 1.55 | 1.00 | 0.13 | 0.18 | 0.04 | 0.12 | 0.18 | -- | 3.50 | 104.5 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 222624 | 2.386 | 7.510 | 10.112 | 1.61 | 1.32 | -- | 0.12 | 0.18 | 3.80 | 127.9 | -- |
| ab: no retained table | 7623120 | 3.692 | 8.729 | 11.883 | 1.58 | 1.32 | -- | 0.12 | 0.18 | 3.76 | 106.7 | -- |
| ab: 512 mesh edits/frame | 344608 | 1.961 | 6.916 | 9.578 | 1.59 | 1.32 | -- | 0.12 | 0.18 | 3.73 | 135.1 | -- |
| ab: clusters | 222624 | 2.081 | 7.080 | 9.619 | 1.55 | 1.17 | 0.05 | 0.12 | 0.18 | 3.56 | 134.1 | -- |
| ab: clusters + occlusion | 222624 | 1.569 | 6.453 | 7.537 | 1.54 | 1.03 | 0.13 | 0.12 | 0.18 | 3.51 | 150.1 | 9638/33951 |

### Garden CPU & SIMD Micro-benchmarks (95289 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.281 ms | 0.071 ms | 3.98x |
| `simd::cull_boxes_slabs` (4x) | 0.617 ms | 0.083 ms | 7.42x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.172 ms | 0.027 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.776 ms | 0.767 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.86 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 530.0 | 2.29x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1213.0 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1093.2 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 27305.8 | Naga IR + binding/layout check |

| Pipeline (95289 meshes, 26020 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 14865 | 2.582 | 23.867 | 24.818 | 1.86 | 41.6 |
| shader: runtime GLSL #450 | 1213.0 | 16547 | 3.681 | 24.386 | 30.676 | 1.79 | 39.0 |
| shader: runtime TSL NodeMaterial | 530.0 | 6377 | 4.067 | 25.789 | 29.792 | 1.87 | 37.9 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.
