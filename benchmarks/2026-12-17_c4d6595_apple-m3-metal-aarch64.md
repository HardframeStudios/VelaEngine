# Vela Benchmark Results (2026-12-17 · `c4d6595`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `c4d6595` (`c4d6595e4b4c29ef15bff7ee77f69786fb6c11015facc810ec386154466e0d95`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Animation (12 joints, 4753 vertices)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 303.07 |
| Quarter rate + palette | 86.00 |
| Culled clock | 7.00 |

GPU skinning + render (wall, 120 frames): 0.266 ms/frame

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.485 | 16.125 | 16.879 | -- | -- | -- | -- | -- | -- | 14.66 | -- | 0.23 | 61.6 |
| 1: CSM Uncached | 5.179 | 34.863 | 36.638 | 10.46 | -- | -- | -- | -- | -- | 21.51 | -- | 26.24 | 28.8 |
| 1+2: CSM + Shadow Cache | 0.608 | 31.706 | 32.730 | 3.08 | -- | -- | -- | -- | -- | 26.15 | -- | 27.30 | 31.7 |
| 1-3: + HDR + Prepass Split | 0.582 | 11.295 | 12.083 | 7.20 | 5.92 | -- | -- | -- | -- | 2.59 | -- | 9.71 | 87.3 |
| 1-5: + GTAO/Bent + Contact | 0.618 | 12.744 | 14.018 | 7.41 | 5.96 | -- | 1.36 | 1.12 | -- | 6.26 | -- | 11.04 | 77.1 |
| 1-6: All enabled stages | 0.587 | 12.597 | 12.919 | 7.42 | 5.92 | -- | 1.36 | 1.13 | -- | 6.22 | -- | 10.98 | 78.8 |
| Sunset: + Haze + Shafts | 0.994 | 14.856 | 17.860 | 7.44 | 5.92 | -- | 1.40 | 1.11 | 1.19 | 7.50 | -- | 12.37 | 65.5 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.543 | 15.566 | 15.671 | 8.75 | 8.12 | -- | 1.24 | 7.67 | 14.05 | 63.9 | -- |
| ab: no retained table | 7629840 | 1.774 | 14.717 | 15.004 | -- | 7.89 | -- | 0.97 | 6.86 | 11.88 | 67.6 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.878 | 16.260 | 17.647 | 8.87 | 8.27 | -- | 1.27 | 7.85 | 14.26 | 60.7 | -- |
| ab: clusters | 102832 | 0.755 | 16.572 | 18.428 | 9.63 | 8.02 | 0.26 | 1.27 | 8.24 | 14.61 | 59.2 | -- |
| ab: clusters + occlusion | 102832 | 0.611 | 14.647 | 15.072 | 7.52 | 6.14 | 0.42 | 1.37 | 5.57 | 12.92 | 68.0 | 18761/33702 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.183 ms | 0.087 ms | 2.11x |
| `simd::cull_boxes_slabs` (4x) | 0.610 ms | 0.166 ms | 3.67x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.584 ms | 0.019 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.386 ms | 0.455 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.68 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 542.7 | 4.05x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2200.4 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2209.3 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 27804.8 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19597 | 5.981 | 94.817 | 97.315 | 16.11 | 10.7 |
| shader: runtime GLSL #450 | 2200.4 | 16550 | 1.381 | 89.048 | 90.106 | 16.40 | 11.2 |
| shader: runtime TSL NodeMaterial | 542.7 | 7820 | 1.367 | 89.632 | 90.633 | 18.18 | 11.2 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 39.39 dB**, mean channel diff **1.5353 / 255**.

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 60

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.30 | 3.59 | 0.00 | 0.00 |
| Clean | 0.48 | 4.32 | 0.18 | 0.73 |
| Bodycam | 0.49 | 4.39 | 0.19 | 0.81 |
| Rain | 0.49 | 4.80 | 0.19 | 1.21 |
| Underwater | 0.50 | 4.58 | 0.20 | 0.99 |
| Spatial | 0.33 | 3.57 | 0.03 | -0.01 |
| TAA | 0.35 | 3.93 | 0.05 | 0.34 |
