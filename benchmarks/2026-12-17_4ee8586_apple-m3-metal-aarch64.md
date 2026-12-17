# Vela Benchmark Results (2026-12-17 · `4ee8586`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `4ee8586` (`4ee85863a78a9174425a8d1b334b4d763dd47be4f3991c9db147e8c6d23852a3`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Animation (12 joints, 4753 vertices)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 379.22 |
| Quarter rate + palette | 103.69 |
| Culled clock | 7.83 |

GPU skinning + render (wall, 120 frames): 0.343 ms/frame

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.258 | 17.582 | 20.554 | -- | -- | -- | -- | -- | -- | 14.53 | -- | 0.27 | 55.6 |
| 1: CSM Uncached | 2.863 | 26.802 | 27.872 | 10.38 | -- | -- | -- | -- | -- | 16.72 | -- | 10.62 | 37.1 |
| 1+2: CSM + Shadow Cache | 1.002 | 23.634 | 28.602 | 3.06 | -- | -- | -- | -- | -- | 16.07 | -- | 3.31 | 40.0 |
| 1-3: + HDR + Prepass Split | 0.603 | 10.194 | 10.570 | 7.22 | 5.87 | -- | -- | -- | -- | 1.39 | -- | 15.21 | 97.2 |
| 1-5: + GTAO/Bent + Contact | 0.586 | 11.391 | 11.628 | 7.37 | 5.89 | -- | 1.36 | 1.12 | -- | 5.01 | -- | 23.73 | 87.2 |
| 1-6: + F+ Lights | 0.579 | 11.350 | 11.591 | 7.34 | 5.89 | -- | 1.36 | 1.13 | -- | 5.01 | -- | 23.66 | 87.6 |
| Sunset: + Haze + Shafts | 0.734 | 13.148 | 15.453 | 7.41 | 5.91 | -- | 1.39 | 1.12 | 1.17 | 6.31 | -- | 26.38 | 73.9 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.650 | 14.739 | 18.124 | 8.89 | 8.14 | -- | 1.24 | 6.49 | 27.85 | 64.8 | -- |
| ab: no retained table | 7629840 | 1.775 | 14.134 | 14.593 | -- | 7.87 | -- | 1.32 | 6.16 | 17.56 | 70.3 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.696 | 14.536 | 15.141 | 8.72 | 8.12 | -- | 1.25 | 6.50 | 27.97 | 68.0 | -- |
| ab: clusters | 102832 | 1.277 | 18.611 | 21.674 | 9.75 | 8.53 | 0.28 | 1.33 | 7.01 | 29.76 | 55.8 | -- |
| ab: clusters + occlusion | 102832 | 0.631 | 13.067 | 13.363 | 7.39 | 6.10 | 0.42 | 1.33 | 4.26 | 22.83 | 75.9 | 18761/33702 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.182 ms | 0.082 ms | 2.23x |
| `simd::cull_boxes_slabs` (4x) | 0.566 ms | 0.166 ms | 3.40x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.519 ms | 0.019 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.386 ms | 0.401 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.69 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 425.8 | 3.12x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1329.3 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1354.5 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 26739.2 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19597 | 1.290 | 86.493 | 88.220 | 16.22 | 11.5 |
| shader: runtime GLSL #450 | 1329.3 | 16550 | 7.266 | 93.857 | 95.432 | 16.42 | 10.8 |
| shader: runtime TSL NodeMaterial | 425.8 | 6387 | 6.075 | 93.279 | 97.112 | 15.99 | 10.8 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 60

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.31 | 3.50 | 0.00 | 0.00 |
| Clean | 0.49 | 4.13 | 0.18 | 0.64 |
| Bodycam | 0.49 | 4.25 | 0.19 | 0.76 |
| Rain | 0.52 | 4.52 | 0.21 | 1.02 |
| Underwater | 0.49 | 4.34 | 0.18 | 0.84 |
| Spatial | 0.33 | 3.52 | 0.02 | 0.02 |
| TAA | 0.34 | 3.69 | 0.03 | 0.20 |
