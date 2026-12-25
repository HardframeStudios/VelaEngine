# Vela Benchmark Results (2026-12-25 · `87ddca4`)

| Field | Value |
| --- | --- |
| Date | `2026-12-25` |
| Commit | `87ddca4` (`87ddca4e7ec554cfa391271fe950562eff5c41ddb6415daf13ac80fae7699845`) |
| GPU / Backend | Apple M1 (Metal) |
| CPU / OS | Apple M1 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 3.643 | 27.238 | 27.818 | -- | -- | -- | -- | -- | -- | 20.84 | -- | 20.93 | 36.2 |
| 1: CSM Uncached | 14.663 | 51.511 | 54.121 | 4.05 | -- | -- | -- | -- | -- | 31.29 | -- | 33.30 | 19.2 |
| 1+2: CSM + Shadow Cache | 4.580 | 42.075 | 42.908 | 0.33 | -- | -- | -- | -- | -- | 33.85 | -- | 34.14 | 23.5 |
| 1-3: + HDR + Prepass Split | 3.923 | 17.803 | 19.242 | 0.41 | 6.34 | -- | -- | -- | -- | 2.41 | 3.07 | 9.94 | 54.6 |
| 1-5: + GTAO/Bent + Contact | 3.909 | 18.872 | 19.933 | 0.37 | 5.89 | -- | 1.35 | 0.19 | -- | 7.38 | 8.04 | 11.03 | 51.8 |
| 1-6: All enabled stages | 3.900 | 18.805 | 19.362 | 0.37 | 5.90 | -- | 1.35 | 0.19 | -- | 7.42 | 8.08 | 11.02 | 52.1 |
| Sunset: + Haze + Shafts | 5.084 | 24.713 | 25.113 | 0.35 | 5.83 | -- | 2.48 | 0.27 | 2.70 | 11.11 | 11.79 | 14.72 | 39.8 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 143792 | 4.537 | 24.063 | 24.344 | 0.33 | 6.77 | -- | 1.52 | 12.19 | 15.62 | 41.0 | -- |
| ab: no retained table | 7792480 | 9.420 | 28.046 | 29.378 | 0.36 | 6.88 | -- | 1.51 | 12.21 | 15.63 | 35.4 | -- |
| ab: 512 mesh edits/frame | 302128 | 7.205 | 26.525 | 27.117 | 0.35 | 6.79 | -- | 1.53 | 12.15 | 15.56 | 37.5 | -- |
| ab: clusters | 143792 | 4.685 | 23.935 | 24.176 | 0.33 | 6.30 | 0.11 | 2.33 | 11.86 | 15.06 | 41.0 | -- |
| ab: clusters + occlusion | 143792 | 5.120 | 24.444 | 24.983 | 0.36 | 5.74 | 0.31 | 2.26 | 7.75 | 14.61 | 40.6 | 4239/15703 |

### Garden CPU & SIMD Micro-benchmarks (97406 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.195 ms | 0.087 ms | 2.25x |
| `simd::cull_boxes_slabs` (4x) | 0.995 ms | 0.185 ms | 5.38x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.887 ms | 0.032 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.718 ms | 0.757 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 5.69 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 1111.0 | 2.77x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 3079.5 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 3211.3 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 53645.2 | Naga IR + binding/layout check |

| Pipeline (97406 meshes, 12825 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19619 | 10.186 | 96.787 | 97.124 | 6.83 | 10.3 |
| shader: runtime GLSL #450 | 3079.5 | 16550 | 10.205 | 96.528 | 96.785 | 6.56 | 10.3 |
| shader: runtime TSL NodeMaterial | 1111.0 | 7820 | 10.165 | 97.044 | 97.525 | 7.05 | 10.3 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 42.34 dB**, mean channel diff **0.8551 / 255**.
