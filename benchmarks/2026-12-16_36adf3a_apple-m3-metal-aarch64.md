# Vela Benchmark Results (2026-12-16 · `36adf3a`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `36adf3a` (`36adf3a9d2afe0e69890e4f10809016d9af8a6cc2c1de3645b3dcef8da2c4add`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 2.242 | 21.815 | 25.561 | -- | -- | -- | -- | -- | -- | 16.11 | -- | 16.16 | 45.0 |
| 1: CSM Uncached | 3.216 | 32.868 | 34.697 | 10.74 | -- | -- | -- | -- | -- | 21.26 | -- | 32.25 | 30.3 |
| 1+2: CSM + Shadow Cache | 0.816 | 29.812 | 34.272 | 3.08 | -- | -- | -- | -- | -- | 24.82 | -- | 28.27 | 33.0 |
| 1-3: + HDR + Prepass Split | 0.700 | 10.436 | 11.509 | 6.37 | 4.88 | -- | -- | -- | -- | 1.37 | 1.47 | 14.40 | 96.6 |
| 1-5: + GTAO/Bent + Contact | 0.679 | 11.816 | 12.830 | 6.59 | 5.21 | -- | 1.25 | 0.71 | -- | 5.32 | 6.02 | 23.61 | 85.4 |
| 1-6: + F+ Lights | 0.649 | 11.670 | 12.700 | 6.56 | 5.15 | -- | 1.22 | 0.72 | -- | 5.24 | 5.81 | 22.74 | 86.0 |
| Sunset: + Haze + Shafts | 0.683 | 13.199 | 14.257 | 6.77 | 4.74 | -- | 2.61 | 0.80 | 1.51 | 6.84 | 7.26 | 27.14 | 75.1 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.631 | 14.984 | 16.258 | 7.82 | 7.25 | -- | 1.77 | 7.04 | 28.31 | 66.6 | -- |
| ab: no retained table | 7629840 | 1.935 | 14.174 | 15.386 | -- | 6.64 | -- | 1.18 | 6.70 | 18.82 | 69.9 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.814 | 15.174 | 16.076 | 7.88 | 7.16 | -- | 1.73 | 7.25 | 26.87 | 66.1 | -- |
| ab: clusters | 102832 | 0.686 | 15.000 | 16.110 | 8.36 | 6.93 | 0.23 | 1.77 | 7.24 | 28.08 | 66.7 | -- |
| ab: clusters + occlusion | 102832 | 0.680 | 13.281 | 14.307 | 6.63 | 4.89 | 0.42 | 1.50 | 4.45 | 22.52 | 75.1 | 18719/33697 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.178 ms | 0.082 ms | 2.18x |
| `simd::cull_boxes_slabs` (4x) | 0.571 ms | 0.166 ms | 3.44x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.527 ms | 0.019 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.380 ms | 0.402 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.70 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 432.6 | 3.29x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1424.0 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1356.5 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 27174.4 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.448 | 106.574 | 108.283 | 20.86 | 9.4 |
| shader: runtime GLSL #450 | 1424.0 | 16550 | 1.468 | 106.312 | 109.128 | 21.38 | 9.3 |
| shader: runtime TSL NodeMaterial | 432.6 | 6387 | 1.395 | 105.952 | 108.130 | 22.00 | 9.4 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1500 ms** (7898 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.050 | 7.946 | 9.536 | 2.13 | 2.68 | -- | 1.73 | 7.69 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.051 | 8.027 | 10.287 | 2.13 | 2.71 | -- | 2.29 | 8.15 |
| clusters | 0 | 0/35157 | 0 | -- | 0.061 | 2.537 | 4.034 | 0.11 | 0.22 | 0.09 | 1.62 | 2.15 |
| clusters + occlusion | 0 | 0/35157 | 0 | 339/1876 (e1366 l28) | 0.065 | 2.503 | 4.078 | 0.10 | 0.17 | 0.16 | 1.33 | 1.87 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.037 | 0.037 | 1.01x | 0.033 |
| 62500 | 0.064 | 0.063 | 1.01x | 0.061 |
| 140625 | 0.148 | 0.142 | 1.04x | 0.054 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.23 | 2.85 | 328.4 | -- | -- | 1.69 | 1.85 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 2.54 | 348.4 | -- | -- | 1.49 | 1.60 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 2.69 | 345.3 | -- | -- | 1.72 | 1.59 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 2.77 | 318.6 | -- | -- | 2.02 | 1.61 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.21 | 4.79 | 201.6 | 2.11 | -- | 3.41 | 5.36 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.21 | 2.76 | 314.5 | -- | 0.75 | 2.19 | 2.24 | 6 | 230400 |
| 6: All 5 Combined | 0.22 | 2.84 | 306.9 | 0.07 | 0.75 | 2.45 | 2.32 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.845 | 1.095 | 2.60x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.189 | 27.298 | 1.55x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.084 | 0.045 | 1.86x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.336 | 1.593 | 0.84x |
