# Vela Benchmark Results (2026-12-16 · `8272ee6`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `8272ee6` (`8272ee6c661554955a693b6f0680d39c6fc10b9905255ae293a78d28e3e5d764`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.924 | 20.255 | 20.441 | -- | -- | -- | -- | -- | 17.53 | -- | 17.78 | 48.9 |
| 1: CSM Uncached (4x2K) | 3.723 | 39.613 | 39.749 | 26.11 | -- | -- | -- | -- | 19.43 | -- | 45.88 | 25.1 |
| 1+2: CSM + Shadow Cache | 1.429 | 30.774 | 31.185 | 14.41 | -- | -- | -- | -- | 20.63 | -- | 35.37 | 32.7 |
| 1-3: + HDR + Prepass Split | 1.459 | 16.815 | 17.083 | 14.43 | 6.28 | -- | -- | -- | -- | -- | 21.33 | 60.5 |
| 1-5: + GTAO/Bent + Contact | 1.634 | 18.070 | 21.976 | 14.50 | 6.30 | -- | 1.13 | 0.66 | 1.98 | -- | 23.25 | 53.1 |
| 1-6: FULL + F+ Lights | 1.521 | 18.337 | 20.232 | 14.46 | 6.32 | 1.13 | 1.19 | 0.11 | 2.27 | -- | 23.93 | 53.2 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 1.375 | 20.409 | 21.780 | 15.22 | 10.92 | -- | 3.40 | 28.98 | 48.8 | -- |
| ab: no retained table | 7623280 | 2.526 | 21.971 | 24.464 | 15.26 | 10.93 | -- | 3.46 | 29.07 | 45.2 | -- |
| ab: 512 mesh edits/frame | 758288 | 1.810 | 21.819 | 26.216 | 15.78 | 11.00 | -- | 3.81 | 30.43 | 44.3 | -- |
| ab: clusters | 641776 | 1.458 | 20.250 | 21.489 | 14.10 | 8.85 | 0.42 | 5.35 | 25.62 | 48.8 | -- |
| ab: clusters + occlusion | 641776 | 1.557 | 18.424 | 20.285 | 14.51 | 6.37 | 0.62 | 2.12 | 24.33 | 53.3 | 21983/38591 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.265 ms | 0.142 ms | 1.87x |
| `simd::cull_boxes_slabs` (4x) | 0.568 ms | 0.169 ms | 3.36x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.266 ms | 0.087 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.864 ms | 0.863 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.66 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 429.4 | 2.28x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 978.4 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 863.3 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 20274.6 | Naga IR + binding/layout check |

| Pipeline (95291 meshes, 28749 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 14865 | 2.284 | 70.652 | 71.344 | 16.65 | 14.1 |
| shader: runtime GLSL #450 | 978.4 | 16547 | 2.210 | 70.736 | 71.158 | 16.64 | 14.1 |
| shader: runtime TSL NodeMaterial | 429.4 | 6377 | 2.202 | 70.727 | 71.354 | -- | 14.1 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.041 | 5.583 | 6.536 | 1.84 | 2.34 | -- | 1.84 | 5.07 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.043 | 5.592 | 6.164 | 1.85 | 2.33 | -- | -- | 5.05 |
| clusters | 0 | 0/41686 | 0 | -- | 0.068 | 2.540 | 3.041 | 0.24 | 0.18 | 0.09 | -- | 1.72 |
| clusters + occlusion | 0 | 0/41686 | 0 | 256/1635 (e1366 l18) | 0.069 | 2.865 | 3.390 | 0.28 | 0.16 | 0.19 | -- | 1.52 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.044 | 0.042 | 1.04x | 0.065 |
| 62500 | 0.063 | 0.062 | 1.01x | 0.099 |
| 140625 | 0.141 | 0.140 | 1.01x | 0.073 |
