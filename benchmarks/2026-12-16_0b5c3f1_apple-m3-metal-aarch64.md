# Vela Benchmark Results (2026-12-16 · `0b5c3f1`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `0b5c3f1` (`0b5c3f114acb1920401f3ab371bb065d6fc160aef6df2d5c57ed3ed5d65cf2ee`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.558 | 20.072 | 21.662 | -- | -- | -- | -- | -- | -- | 16.96 | -- | 17.18 | 49.7 |
| 1: CSM Uncached | 3.360 | 39.572 | 73.591 | 13.11 | -- | -- | -- | -- | -- | 26.96 | -- | 39.36 | 21.5 |
| 1+2: CSM + Shadow Cache | 0.801 | 39.317 | 46.630 | 4.02 | -- | -- | -- | -- | -- | 33.60 | -- | 38.15 | 24.9 |
| 1-3: + HDR + Prepass Split | 0.685 | 12.456 | 14.718 | 7.59 | 6.38 | -- | -- | -- | -- | 1.74 | 1.74 | 17.48 | 79.5 |
| 1-5: + GTAO/Bent + Contact | 0.831 | 18.008 | 28.321 | 12.80 | 8.73 | -- | 2.46 | 1.38 | -- | 8.33 | 9.81 | 41.47 | 50.5 |
| 1-6: + F+ Lights | 0.747 | 13.610 | 20.998 | 8.77 | 6.10 | -- | 1.81 | 0.92 | -- | 6.18 | 6.66 | 28.62 | 69.2 |
| Sunset: + Haze + Shafts | 0.836 | 17.625 | 25.413 | 8.65 | 7.33 | -- | 2.88 | 1.40 | 1.80 | 9.18 | 9.74 | 36.77 | 53.3 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.706 | 21.438 | 26.130 | 14.49 | 10.16 | -- | 2.24 | 10.61 | 44.17 | 46.2 | -- |
| ab: no retained table | 7629840 | 2.344 | 17.771 | 24.726 | -- | 8.48 | -- | 1.70 | 8.38 | 23.77 | 53.2 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.957 | 18.899 | 28.038 | 12.65 | 8.75 | -- | 2.02 | 9.12 | 42.27 | 48.6 | -- |
| ab: clusters | 102832 | 0.803 | 22.196 | 26.908 | 15.11 | 10.24 | 0.38 | 2.24 | 11.55 | 49.53 | 44.1 | -- |
| ab: clusters + occlusion | 102832 | 0.822 | 19.465 | 25.952 | 10.27 | 7.80 | 0.60 | 2.26 | 7.12 | 35.28 | 50.0 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.295 ms | 0.126 ms | 2.34x |
| `simd::cull_boxes_slabs` (4x) | 0.811 ms | 0.225 ms | 3.61x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.607 ms | 0.023 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.538 ms | 0.594 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.21 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 550.6 | 3.25x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1788.5 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1714.0 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 30796.0 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 5.812 | 116.687 | 120.416 | 21.36 | 8.6 |
| shader: runtime GLSL #450 | 1788.5 | 16550 | 6.140 | 117.676 | 121.524 | 21.56 | 8.5 |
| shader: runtime TSL NodeMaterial | 550.6 | 6387 | 5.603 | 117.762 | 127.942 | 21.66 | 8.4 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.050 | 8.142 | 10.063 | 2.22 | 2.84 | -- | 1.87 | 8.33 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.052 | 9.186 | 11.736 | 2.67 | 3.17 | -- | 2.06 | 9.43 |
| clusters | 0 | 0/35157 | 0 | -- | 0.068 | 3.741 | 7.171 | 0.18 | 0.34 | 0.15 | 2.77 | 3.16 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.080 | 4.411 | 7.659 | 0.21 | 0.29 | 0.28 | 2.06 | 3.74 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.043 | 0.042 | 1.02x | 0.038 |
| 62500 | 0.077 | 0.078 | 0.98x | 0.074 |
| 140625 | 0.183 | 0.187 | 0.98x | 0.056 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.22 | 2.45 | 361.2 | -- | -- | 1.30 | 1.62 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.20 | 2.66 | 348.8 | -- | -- | 1.47 | 1.62 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 2.72 | 336.8 | -- | -- | 1.59 | 1.66 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 2.84 | 312.1 | -- | -- | 1.75 | 1.64 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.21 | 5.17 | 193.4 | 2.19 | -- | 4.31 | 5.29 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.22 | 2.93 | 299.2 | -- | 0.70 | 2.07 | 2.46 | 6 | 230400 |
| 6: All 5 Combined | 0.23 | 3.01 | 301.2 | 0.07 | 0.71 | 1.74 | 2.46 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.842 | 1.094 | 2.60x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.256 | 27.296 | 1.55x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.083 | 0.044 | 1.89x |
| Froxel `phi1(-u)` Integration (80x45x64) | 2.049 | 1.567 | 1.31x |
