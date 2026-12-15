# Vela Benchmark Results (2026-12-15 · `ad9cba9`)

| Field | Value |
| --- | --- |
| Date | `2026-12-15` |
| Commit | `ad9cba9` (`ad9cba9a89d1c6920e39b1affa889d45fee17163e9bba9bb30d2fe8fbeea0110`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.303 | 4.283 | 5.089 | -- | -- | -- | -- | -- | -- | 2.16 | -- | 2.21 | 218.1 |
| 1: CSM Uncached | 7.055 | 14.925 | 16.559 | 3.23 | -- | -- | -- | -- | -- | 2.95 | -- | 6.31 | 67.2 |
| 1+2: CSM + Shadow Cache | 1.449 | 6.401 | 7.419 | 0.71 | -- | -- | -- | -- | -- | 3.32 | -- | 4.04 | 151.1 |
| 1-3: + HDR + Prepass Split | 1.286 | 4.491 | 5.273 | 0.72 | 0.92 | -- | -- | -- | -- | 0.14 | 0.03 | 1.95 | 210.6 |
| 1-5: + GTAO/Bent + Contact | 1.636 | 5.330 | 6.402 | 0.71 | 0.92 | -- | 0.19 | 0.04 | -- | 0.14 | 0.03 | 2.20 | 179.3 |
| 1-6: + F+ Lights | 1.677 | 6.067 | 6.843 | 0.72 | 0.92 | 0.12 | 0.19 | 0.04 | -- | 0.15 | 0.03 | 2.43 | 160.5 |
| Sunset: + Haze + Shafts | 1.614 | 6.224 | 7.288 | 0.72 | 0.92 | 0.12 | 0.19 | 0.04 | 0.13 | 0.18 | 0.03 | 2.47 | 155.6 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 1.510 | 5.240 | 6.037 | 0.72 | 1.27 | -- | 0.13 | 0.18 | 2.69 | 183.0 | -- |
| ab: no retained table | 7629840 | 3.372 | 7.158 | 8.249 | 0.72 | 1.28 | -- | 0.13 | 0.18 | 2.79 | 134.7 | -- |
| ab: 512 mesh edits/frame | 263664 | 1.568 | 5.411 | 5.979 | 0.72 | 1.27 | -- | 0.13 | 0.18 | 2.69 | 177.6 | -- |
| ab: clusters | 102832 | 1.574 | 5.631 | 6.338 | 0.72 | 1.25 | 0.06 | 0.13 | 0.18 | 2.73 | 171.3 | -- |
| ab: clusters + occlusion | 102832 | 1.421 | 5.760 | 6.787 | 0.72 | 0.93 | 0.13 | 0.13 | 0.18 | 2.51 | 168.2 | 18409/33914 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.469 ms | 0.220 ms | 2.13x |
| `simd::cull_boxes_slabs` (4x) | 1.194 ms | 0.213 ms | 5.60x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.192 ms | 0.026 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.599 ms | 1.314 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 7.16 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 852.8 | 2.16x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1839.5 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1714.5 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 28700.6 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 14878 | 3.561 | 23.649 | 76.080 | 1.75 | 31.7 |
| shader: runtime GLSL #450 | 1839.5 | 16556 | 3.694 | 24.092 | 24.861 | 1.80 | 40.5 |
| shader: runtime TSL NodeMaterial | 852.8 | 6387 | 4.696 | 25.564 | 31.014 | 1.82 | 37.7 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

### Garden: alternating release binaries

Five runs per build and view, `--benchmark --single --frames 180`, adding `--camera-move` for traversal. Order reverses each round. The values below are medians across the five runs; the JSON includes every sample. Background CPU load varied during this session, so the isolated runs above and in the single-run files are not paired comparisons.

| View | Revision | CPU p50 (ms) | Frame p50 (ms) | Frame p95 (ms) | Shadow p50 (ms) | GPU p50 (ms) | Wall FPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| standing | `607b2e3` | 1.411 | 4.932 | 6.958 | 0.790 | 2.750 | 169.0 |
| standing | `63eee4e` | 1.179 | 4.538 | 5.645 | 0.710 | 2.530 | 201.0 |
| moving | `607b2e3` | 1.499 | 5.230 | 9.293 | 0.930 | 2.980 | 172.7 |
| moving | `63eee4e` | 1.191 | 5.063 | 8.863 | 0.880 | 2.950 | 176.9 |

Six `--benchmark --single --frames 45 --no-hud --output` captures matched byte for byte. Flags and PPM SHA-256 values are in `garden.paired_trials.matching_frames`.
