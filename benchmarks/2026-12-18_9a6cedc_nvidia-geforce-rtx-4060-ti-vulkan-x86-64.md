# Vela Benchmark Results (2026-12-18 · `9a6cedc`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `9a6cedc` (`9a6cedc4c2da5212559313767546275dd7bb3071c28e90649dd07ac901fb08a2`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Shader gallery (60 frames, GPU timestamp except sync wall rows)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 0.0715 | 0.0717 |
| Textured atmosphere | 0.0768 | 0.0778 |
| Standard PBR maps | 0.1165 | 0.1178 |
| Runtime GLSL #version 450 | 0.0695 | 0.0696 |
| Runtime TSL NodeMaterial | 0.0870 | 0.0881 |
| Lit PBR (sum of GPU stages) | 0.5671 | 0.5752 |
| Lit PBR frame (sync wall) | 2.8605 | 2.9158 |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.422 | 8.459 | 12.032 | -- | -- | -- | -- | -- | -- | 5.31 | -- | 5.37 | 116.6 |
| 1: CSM Uncached | 2.500 | 18.358 | 21.569 | 4.78 | -- | -- | -- | -- | -- | 9.46 | -- | 14.30 | 55.1 |
| 1+2: CSM + Shadow Cache | 0.641 | 14.804 | 18.243 | 0.54 | -- | -- | -- | -- | -- | 10.62 | -- | 11.18 | 67.6 |
| 1-3: + HDR + Prepass Split | 0.549 | 7.767 | 9.202 | 0.54 | 3.27 | -- | -- | -- | -- | 0.38 | 0.03 | 4.31 | 139.5 |
| 1-5: + GTAO/Bent + Contact | 0.529 | 8.039 | 9.370 | 0.54 | 3.27 | -- | 0.18 | 0.04 | -- | 0.39 | 0.04 | 4.55 | 131.5 |
| 1-6: All enabled stages | 0.836 | 8.483 | 10.165 | 0.54 | 3.27 | 0.01 | 0.18 | 0.04 | -- | 0.40 | 0.04 | 4.58 | 125.8 |
| Sunset: + Haze + Shafts | 0.943 | 9.299 | 10.691 | 0.54 | 3.28 | 0.01 | 0.18 | 0.04 | 0.16 | 0.44 | 0.04 | 4.77 | 117.4 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 143792 | 0.710 | 8.540 | 10.064 | 0.54 | 3.69 | -- | 0.16 | 0.44 | 6.15 | 121.6 | -- |
| ab: no retained table | 7670800 | 2.375 | 9.309 | 11.438 | -- | 3.69 | -- | 0.13 | 0.35 | 4.44 | 111.7 | -- |
| ab: 512 mesh edits/frame | 309312 | 1.035 | 8.934 | 10.624 | 0.55 | 3.69 | -- | 0.16 | 0.44 | 6.23 | 118.9 | -- |
| ab: clusters | 143792 | 0.745 | 8.352 | 10.750 | 0.54 | 3.75 | 0.06 | 0.16 | 0.44 | 5.36 | 121.5 | -- |
| ab: clusters + occlusion | 143792 | 0.799 | 8.542 | 10.284 | 0.55 | 3.28 | 0.12 | 0.16 | 0.44 | 4.77 | 125.4 | 18825/33837 |

### Garden CPU & SIMD Micro-benchmarks (95885 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.175 ms | 0.044 ms | 4.01x |
| `simd::cull_boxes_slabs` (4x) | 0.635 ms | 0.084 ms | 7.54x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.509 ms | 0.022 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.427 ms | 0.453 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.61 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 633.6 | 4.06x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2569.4 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2666.4 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 34097.4 | Naga IR + binding/layout check |

| Pipeline (95885 meshes, 24405 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19597 | 1.470 | 28.055 | 30.573 | 3.82 | 35.6 |
| shader: runtime GLSL #450 | 2569.4 | 16550 | 1.462 | 27.550 | 30.613 | 3.79 | 36.2 |
| shader: runtime TSL NodeMaterial | 633.6 | 7820 | 1.346 | 27.671 | 30.519 | 4.12 | 36.1 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 39.39 dB**, mean channel diff **1.5426 / 255**.
