# Vela Benchmark Results (2026-12-16 · `c96ad78`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `c96ad78` (`c96ad78041bf0e010eca5fa3f8cf7403d565aebb0230424638538d426d0fd978`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.580 | 19.862 | 21.172 | -- | -- | -- | -- | -- | -- | 17.09 | -- | 16.91 | 50.2 |
| 1: CSM Uncached | 3.326 | 40.847 | 78.449 | 12.55 | -- | -- | -- | -- | -- | 27.92 | -- | 39.95 | 21.0 |
| 1+2: CSM + Shadow Cache | 0.822 | 39.539 | 45.307 | 3.90 | -- | -- | -- | -- | -- | 33.58 | -- | 37.98 | 24.9 |
| 1-3: + HDR + Prepass Split | 0.721 | 12.466 | 16.688 | 8.56 | 6.46 | -- | -- | -- | -- | 1.74 | 1.80 | 18.15 | 77.2 |
| 1-5: + GTAO/Bent + Contact | 0.827 | 17.004 | 23.739 | 11.44 | 7.63 | -- | 2.55 | 1.24 | -- | 8.22 | 9.03 | 38.22 | 55.8 |
| 1-6: + F+ Lights | 0.852 | 15.979 | 36.910 | 10.30 | 7.82 | -- | 2.38 | 1.16 | -- | 7.34 | 8.97 | 33.12 | 49.4 |
| Sunset: + Haze + Shafts | 0.820 | 15.815 | 19.242 | 8.63 | 6.19 | -- | 2.88 | 1.08 | 1.76 | 7.96 | 8.14 | 33.28 | 62.2 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.810 | 22.649 | 29.973 | 13.83 | 11.19 | -- | 2.67 | 11.40 | 47.30 | 43.3 | -- |
| ab: no retained table | 7629840 | 2.270 | 17.271 | 20.834 | -- | 8.12 | -- | 1.80 | 7.82 | 22.51 | 56.8 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.947 | 19.109 | 31.243 | 12.61 | 9.21 | -- | 2.30 | 9.19 | 39.09 | 47.7 | -- |
| ab: clusters | 102832 | 0.794 | 23.704 | 27.249 | 15.53 | 10.86 | 0.38 | 2.74 | 11.93 | 50.56 | 42.1 | -- |
| ab: clusters + occlusion | 102832 | 0.832 | 22.495 | 26.495 | 10.55 | 8.33 | 0.61 | 2.82 | 7.67 | 40.21 | 47.1 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.288 ms | 0.118 ms | 2.44x |
| `simd::cull_boxes_slabs` (4x) | 0.756 ms | 0.205 ms | 3.68x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.613 ms | 0.030 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.454 ms | 0.483 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.21 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 522.5 | 3.25x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1697.1 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1622.6 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 30521.0 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.475 | 118.432 | 131.140 | 23.37 | 8.4 |
| shader: runtime GLSL #450 | 1697.1 | 16550 | 1.472 | 122.950 | 128.921 | 24.22 | 8.1 |
| shader: runtime TSL NodeMaterial | 522.5 | 6387 | 1.526 | 124.137 | 130.413 | 24.97 | 8.1 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.049 | 8.095 | 10.128 | 2.27 | 2.77 | -- | 1.70 | 8.07 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.056 | 9.374 | 12.754 | 2.96 | 3.63 | -- | 2.21 | 10.44 |
| clusters | 0 | 0/35157 | 0 | -- | 0.075 | 5.087 | 8.294 | 0.25 | 0.42 | 0.18 | 3.33 | 5.12 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.080 | 4.085 | 7.776 | 0.22 | 0.29 | 0.26 | 2.51 | 3.68 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.043 | 0.044 | 0.98x | 0.039 |
| 62500 | 0.077 | 0.075 | 1.04x | 0.074 |
| 140625 | 0.179 | 0.192 | 0.93x | 0.058 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.22 | 2.47 | 363.2 | -- | -- | 1.38 | 1.67 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 2.58 | 340.7 | -- | -- | 1.56 | 1.62 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 2.69 | 330.1 | -- | -- | 1.65 | 1.69 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 2.78 | 307.2 | -- | -- | 1.73 | 1.62 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.23 | 5.57 | 182.8 | 2.34 | -- | 4.45 | 6.35 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.21 | 3.06 | 299.1 | -- | 0.80 | 1.85 | 2.48 | 6 | 230400 |
| 6: All 5 Combined | 0.23 | 3.34 | 279.9 | 0.07 | 0.80 | 2.40 | 2.79 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.847 | 1.096 | 2.60x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.309 | 27.168 | 1.56x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.083 | 0.058 | 1.42x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.577 | 1.617 | 0.97x |
