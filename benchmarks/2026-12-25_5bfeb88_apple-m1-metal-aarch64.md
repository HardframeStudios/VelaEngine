# Vela Benchmark Results (2026-12-25 · `5bfeb88`)

| Field | Value |
| --- | --- |
| Date | `2026-12-25` |
| Commit | `5bfeb88` (`5bfeb884bc243bb0ac920682ae3056563557072bbe9282809b5adf5109568c66`) |
| GPU / Backend | Apple M1 (Metal) |
| CPU / OS | Apple M1 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 3.647 | 27.321 | 27.574 | -- | -- | -- | -- | -- | -- | 20.91 | -- | 21.00 | 36.0 |
| 1: CSM Uncached | 14.754 | 51.468 | 53.735 | 4.00 | -- | -- | -- | -- | -- | 31.14 | -- | 33.21 | 19.2 |
| 1+2: CSM + Shadow Cache | 4.518 | 42.107 | 42.649 | 0.33 | -- | -- | -- | -- | -- | 33.97 | -- | 34.27 | 23.5 |
| 1-3: + HDR + Prepass Split | 3.844 | 17.473 | 19.070 | 0.39 | 6.13 | -- | -- | -- | -- | 2.37 | 3.02 | 9.65 | 55.4 |
| 1-5: + GTAO/Bent + Contact | 3.847 | 18.772 | 20.310 | 0.38 | 5.85 | -- | 1.34 | 0.19 | -- | 7.31 | 7.96 | 10.97 | 51.9 |
| 1-6: All enabled stages | 3.856 | 18.629 | 19.246 | 0.37 | 5.80 | -- | 1.34 | 0.19 | -- | 7.29 | 7.96 | 10.92 | 52.4 |
| Sunset: + Haze + Shafts | 5.076 | 24.675 | 25.056 | 0.36 | 5.75 | -- | 2.47 | 0.28 | 2.69 | 11.09 | 11.76 | 14.70 | 39.8 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 143792 | 4.500 | 24.076 | 24.910 | 0.33 | 6.79 | -- | 1.51 | 12.21 | 15.64 | 40.7 | -- |
| ab: no retained table | 7792480 | 9.683 | 28.428 | 29.868 | 4.34 | 6.90 | -- | 1.51 | 12.24 | 15.62 | 35.2 | -- |
| ab: 512 mesh edits/frame | 302128 | 7.298 | 26.733 | 27.287 | 0.34 | 6.82 | -- | 1.51 | 12.16 | 15.59 | 37.2 | -- |
| ab: clusters | 143792 | 4.741 | 24.202 | 24.535 | 0.33 | 6.42 | 0.11 | 2.33 | 11.91 | 15.23 | 40.5 | -- |
| ab: clusters + occlusion | 143792 | 4.785 | 24.254 | 25.328 | 0.38 | 5.79 | 0.31 | 2.26 | 7.79 | 14.70 | 40.7 | 4239/15703 |

### Garden CPU & SIMD Micro-benchmarks (97406 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.210 ms | 0.091 ms | 2.32x |
| `simd::cull_boxes_slabs` (4x) | 1.074 ms | 0.199 ms | 5.40x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.945 ms | 0.033 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.777 ms | 0.742 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 6.26 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 1105.5 | 3.01x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 3323.5 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 3215.5 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 53426.9 | Naga IR + binding/layout check |

| Pipeline (97406 meshes, 12825 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19619 | 10.046 | 96.635 | 96.935 | 6.85 | 10.3 |
| shader: runtime GLSL #450 | 3323.5 | 16550 | 9.990 | 96.425 | 97.332 | 6.50 | 10.4 |
| shader: runtime TSL NodeMaterial | 1105.5 | 7820 | 9.666 | 95.993 | 96.581 | 6.93 | 10.4 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 42.34 dB**, mean channel diff **0.8551 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1899 ms** (8154 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.634 | 18.257 | 21.840 | 3.19 | 6.08 | -- | 8.63 | 15.37 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.700 | 18.078 | 21.386 | 3.07 | 6.04 | -- | 8.61 | 15.12 |
| clusters | 4500000 | 0/35157 | 0 | -- | 0.843 | 11.480 | 12.927 | 0.17 | 1.50 | 0.18 | 7.32 | 7.97 |
| clusters + occlusion | 4500000 | 0/35157 | 0 | 608/2544 (e1708 l35) | 0.742 | 11.743 | 13.958 | 0.18 | 1.33 | 0.27 | 6.16 | 7.94 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.226 | 0.147 | 1.54x | 0.053 |
| 62500 | 0.168 | 0.143 | 1.17x | 0.060 |
| 140625 | 0.224 | 0.177 | 1.26x | 0.073 |

## Baked light (1280x720)

480 frames each. Bake: 373.4 ms.

| GPU median (ms) | Prepass | Lighting | Total |
| --- | ---: | ---: | ---: |
| Live | 0.457 | 5.853 | 6.602 |
| Baked | 0.538 | 5.883 | 6.686 |
