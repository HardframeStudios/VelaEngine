# Vela Benchmark Results (2026-12-16 · `dbbe0fd`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `dbbe0fd` (`dbbe0fd69e2df3a15caed7f725191830ad4388ac47d0ddd69f1bbeedbe0299cb`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.654 | 16.656 | 17.450 | -- | -- | -- | -- | -- | -- | 14.62 | -- | 0.23 | 59.7 |
| 1: CSM Uncached | 3.514 | 34.579 | 36.033 | 22.38 | -- | -- | -- | -- | -- | 17.73 | -- | 37.72 | 28.8 |
| 1+2: CSM + Shadow Cache | 0.777 | 26.038 | 27.526 | 5.21 | -- | -- | -- | -- | -- | 20.08 | -- | 25.24 | 38.3 |
| 1-3: + HDR + Prepass Split | 0.847 | 10.459 | 11.173 | 7.56 | 4.65 | -- | -- | -- | -- | 1.31 | -- | 14.20 | 95.3 |
| 1-5: + GTAO/Bent + Contact | 0.817 | 11.427 | 12.068 | 7.67 | 4.65 | -- | 1.15 | 0.69 | -- | 4.28 | -- | 21.08 | 87.0 |
| 1-6: + F+ Lights | 0.810 | 11.443 | 12.160 | 7.54 | 4.66 | -- | 1.15 | 0.69 | -- | 4.29 | 4.49 | 21.08 | 86.8 |
| Sunset: + Haze + Shafts | 0.818 | 12.891 | 13.571 | 7.64 | 4.66 | -- | 1.25 | 0.69 | 1.45 | 3.42 | -- | 21.87 | 77.2 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.760 | 13.980 | 14.792 | 8.99 | 6.47 | -- | 1.42 | 6.06 | 25.74 | 71.0 | -- |
| ab: no retained table | 7629840 | 1.776 | 12.595 | 13.204 | -- | 6.24 | -- | 1.12 | 5.58 | 15.58 | 79.0 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.882 | 14.117 | 15.158 | 8.97 | 6.45 | -- | 1.41 | 6.07 | 25.51 | 69.9 | -- |
| ab: clusters | 102832 | 0.789 | 13.969 | 15.037 | 9.42 | 6.17 | 0.24 | 1.40 | 6.16 | 25.82 | 70.8 | -- |
| ab: clusters + occlusion | 102832 | 0.811 | 12.906 | 13.617 | 7.52 | 4.87 | 0.42 | 1.46 | 3.52 | 19.80 | 77.1 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.266 ms | 0.142 ms | 1.87x |
| `simd::cull_boxes_slabs` (4x) | 0.567 ms | 0.166 ms | 3.41x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.276 ms | 0.016 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.660 ms | 0.687 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.69 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 425.6 | 3.10x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1318.3 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1258.0 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 25962.6 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 2.297 | 95.136 | 97.425 | 17.09 | 10.5 |
| shader: runtime GLSL #450 | 1318.3 | 16550 | 2.274 | 94.480 | 97.764 | 18.37 | 10.5 |
| shader: runtime TSL NodeMaterial | 425.6 | 6387 | 2.278 | 94.990 | 97.413 | 18.15 | 10.5 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.044 | 6.563 | 8.629 | 2.10 | 2.56 | -- | -- | 6.18 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.045 | 6.533 | 7.872 | 2.10 | 2.56 | -- | 1.74 | 6.23 |
| clusters | 0 | 0/35157 | 0 | -- | 0.058 | 2.430 | 2.979 | 0.11 | 0.19 | 0.08 | 1.36 | 1.57 |
| clusters + occlusion | 0 | 0/35157 | 0 | 306/1677 (e1363 l27) | 0.059 | 2.575 | 3.971 | 0.11 | 0.17 | 0.17 | 0.89 | 1.34 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.036 | 0.036 | 1.02x | 0.058 |
| 62500 | 0.064 | 0.062 | 1.02x | 0.102 |
| 140625 | 0.141 | 0.138 | 1.02x | 0.073 |
