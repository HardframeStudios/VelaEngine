# Vela Benchmark Results (2026-12-16 · `8d14c86`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `8d14c86` (`8d14c86a24d707eea41f1f1f293805ced176585b528b9ae3a91973e6cf368e91`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.780 | 18.135 | 19.447 | -- | -- | -- | -- | -- | -- | 15.58 | -- | 15.09 | 54.6 |
| 1: CSM Uncached | 3.594 | 33.382 | 34.894 | 16.77 | -- | -- | -- | -- | -- | 17.99 | -- | 35.20 | 30.0 |
| 1+2: CSM + Shadow Cache | 1.154 | 25.719 | 27.590 | 5.30 | -- | -- | -- | -- | -- | 18.32 | -- | 24.01 | 39.1 |
| 1-3: + HDR + Prepass Split | 1.074 | 11.925 | 13.155 | 7.93 | 5.22 | -- | -- | -- | -- | 1.10 | 1.24 | 15.69 | 84.0 |
| 1-5: + GTAO/Bent + Contact | 1.071 | 14.235 | 17.358 | 10.52 | 5.75 | -- | 1.84 | 0.80 | -- | 5.27 | 5.38 | 29.16 | 68.6 |
| 1-6: + F+ Lights | 1.241 | 16.749 | 22.964 | 10.93 | 6.31 | 0.45 | 2.33 | 0.96 | -- | 6.04 | 3.13 | 32.02 | 57.4 |
| Sunset: + Haze + Shafts | 1.269 | 16.727 | 18.131 | 8.71 | 5.36 | 0.36 | 3.22 | 0.80 | 2.31 | 4.08 | 3.75 | 28.86 | 59.5 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 1.179 | 20.368 | 26.832 | 14.64 | 9.67 | -- | 2.20 | 8.86 | 42.69 | 46.6 | -- |
| ab: no retained table | 7629840 | 2.486 | 19.786 | 21.518 | 12.57 | 7.85 | -- | 1.90 | 7.47 | 35.90 | 50.4 | -- |
| ab: 512 mesh edits/frame | 263664 | 1.360 | 18.764 | 29.867 | 12.99 | 8.29 | -- | 1.99 | 7.67 | 37.77 | 49.5 | -- |
| ab: clusters | 102832 | 1.264 | 23.325 | 34.083 | 16.00 | 10.90 | 0.35 | 2.68 | 10.72 | 50.90 | 40.3 | -- |
| ab: clusters + occlusion | 102832 | 1.195 | 16.552 | 17.844 | 8.80 | 5.73 | 0.49 | 1.93 | 4.49 | 27.88 | 60.0 | 18409/33914 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.336 ms | 0.171 ms | 1.97x |
| `simd::cull_boxes_slabs` (4x) | 0.674 ms | 0.200 ms | 3.38x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.278 ms | 0.023 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.881 ms | 0.928 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.16 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 579.2 | 2.43x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1408.1 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1249.8 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 32063.1 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 14878 | 2.105 | 103.054 | 104.679 | 18.94 | 9.7 |
| shader: runtime GLSL #450 | 1408.1 | 16556 | 2.135 | 104.743 | 107.734 | 20.00 | 9.5 |
| shader: runtime TSL NodeMaterial | 579.2 | 6387 | 2.078 | 93.056 | 100.767 | 16.78 | 10.6 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.048 | 5.764 | 7.433 | 1.86 | 2.40 | -- | 1.80 | 5.44 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.054 | 5.729 | 7.607 | 1.87 | 2.40 | -- | 1.61 | 5.14 |
| clusters | 0 | 0/41686 | 0 | -- | 0.078 | 2.852 | 3.688 | 0.26 | 0.21 | 0.11 | 1.51 | 2.02 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.081 | 3.054 | 4.449 | 0.29 | 0.17 | 0.19 | 1.13 | 1.61 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.043 | 0.042 | 1.03x | 0.063 |
| 62500 | 0.068 | 0.065 | 1.04x | 0.094 |
| 140625 | 0.144 | 0.144 | 1.01x | 0.068 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.25 | 2.86 | 326.1 | -- | -- | 2.22 | 2.06 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.21 | 2.67 | 359.1 | -- | -- | 1.45 | 1.75 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.22 | 2.68 | 360.3 | -- | -- | 1.49 | 1.75 | 0 | 0 |
| 3: Analytic Local Fog | 0.23 | 2.77 | 348.7 | -- | -- | 1.55 | 1.75 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.24 | 3.48 | 272.9 | 0.72 | -- | 2.56 | 2.94 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.26 | 2.91 | 330.7 | -- | 0.45 | 2.35 | 2.25 | 6 | 230400 |
| 6: All 5 Combined | 0.28 | 3.66 | 259.6 | 0.72 | 0.46 | 2.58 | 3.26 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 3.940 | 1.860 | 2.12x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 20.825 | 11.621 | 1.79x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.096 | 0.044 | 2.18x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.777 | 1.606 | 1.11x |
