# Vela Benchmark Results (2026-12-15 · `415c8e0`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `415c8e0` (`415c8e092d7b6dda0e6882efadce246fc4aa1ed5044bb87e06622025a3d95224`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 2.594 | 6.758 | 7.806 | -- | -- | -- | -- | -- | -- | 2.46 | -- | 2.52 | 143.2 |
| 1: CSM Uncached | 9.447 | 21.762 | 21.819 | 4.65 | -- | -- | -- | -- | -- | 5.44 | -- | 10.23 | 45.9 |
| 1+2: CSM + Shadow Cache | 3.585 | 14.683 | 15.993 | 1.36 | -- | -- | -- | -- | -- | 7.78 | -- | 9.11 | 67.0 |
| 1-3: + HDR + Prepass Split | 3.591 | 8.775 | 9.799 | 1.35 | 0.90 | -- | -- | -- | -- | 0.49 | 0.03 | 2.90 | 108.9 |
| 1-5: + GTAO/Bent + Contact | 3.693 | 8.973 | 13.298 | 1.35 | 0.90 | -- | 0.19 | 0.04 | -- | 0.49 | 0.03 | 3.15 | 100.7 |
| 1-6: + F+ Lights | 3.504 | 8.809 | 10.757 | 1.40 | 0.90 | 0.01 | 0.19 | 0.04 | -- | 0.49 | 0.03 | 3.20 | 106.0 |
| Sunset: + Haze + Shafts | 3.903 | 10.293 | 12.312 | 1.27 | 0.90 | 0.01 | 0.19 | 0.04 | 0.22 | 0.53 | 0.03 | 3.33 | 94.0 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 3.682 | 9.640 | 9.900 | 1.32 | 1.31 | -- | 0.21 | 0.53 | 3.71 | 102.0 | -- |
| ab: no retained table | 7629840 | 9.529 | 15.791 | 18.596 | 1.33 | 1.47 | -- | 0.21 | 0.53 | 3.73 | 62.9 | -- |
| ab: 512 mesh edits/frame | 263664 | 3.596 | 9.726 | 10.312 | 1.35 | 1.46 | -- | 0.21 | 0.52 | 3.81 | 100.0 | -- |
| ab: clusters | 102832 | 3.518 | 9.781 | 13.046 | 1.36 | 1.46 | 0.06 | 0.21 | 0.53 | 3.89 | 94.5 | -- |
| ab: clusters + occlusion | 102832 | 3.681 | 9.540 | 11.038 | 1.34 | 0.93 | 0.14 | 0.22 | 0.53 | 3.42 | 101.3 | 18698/33778 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.487 ms | 0.236 ms | 2.06x |
| `simd::cull_boxes_slabs` (4x) | 1.264 ms | 0.221 ms | 5.72x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 4.327 ms | 0.027 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 2.443 ms | 2.380 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 7.90 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 932.2 | 2.92x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2722.6 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2606.4 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 61282.0 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 5.101 | 27.227 | 30.649 | 2.04 | 35.6 |
| shader: runtime GLSL #450 | 2722.6 | 16550 | 4.918 | 26.628 | 27.704 | 1.98 | 37.3 |
| shader: runtime TSL NodeMaterial | 932.2 | 6387 | 5.031 | 26.721 | 27.715 | 1.98 | 37.2 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.
