# Vela Benchmark Results (2026-12-16 · `c6fac9d`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `c6fac9d` (`c6fac9dbdc647e4cde7acb01f77de4daec4052aaf12194fd8a4b02686a3571d1`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.632 | 19.768 | 21.137 | -- | -- | -- | -- | -- | -- | 17.05 | -- | 16.93 | 50.3 |
| 1: CSM Uncached | 3.396 | 38.300 | 69.931 | 12.76 | -- | -- | -- | -- | -- | 25.93 | -- | 38.45 | 22.5 |
| 1+2: CSM + Shadow Cache | 3.138 | 38.749 | 45.483 | 3.56 | -- | -- | -- | -- | -- | 28.69 | -- | 32.67 | 25.5 |
| 1-3: + HDR + Prepass Split | 0.772 | 12.095 | 13.615 | 7.51 | 5.98 | -- | -- | -- | -- | 1.63 | 1.77 | 17.12 | 82.3 |
| 1-5: + GTAO/Bent + Contact | 0.933 | 18.489 | 27.178 | 11.49 | 8.33 | -- | 2.84 | 1.30 | -- | 9.13 | 9.22 | 41.20 | 51.0 |
| 1-6: + F+ Lights | 0.818 | 14.343 | 15.759 | 8.06 | 6.26 | -- | 1.86 | 0.93 | -- | 6.20 | 6.63 | 29.02 | 69.7 |
| Sunset: + Haze + Shafts | 0.954 | 19.338 | 27.639 | 11.66 | 7.72 | -- | 3.63 | 1.29 | 2.33 | 10.11 | 11.11 | 42.97 | 48.1 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.759 | 19.814 | 22.585 | 12.87 | 9.18 | -- | 2.23 | 9.76 | 40.27 | 50.3 | -- |
| ab: no retained table | 7629840 | 2.359 | 19.212 | 28.936 | -- | 9.46 | -- | 1.99 | 9.47 | 27.81 | 47.8 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.999 | 19.720 | 23.423 | 13.11 | 9.40 | -- | 2.24 | 9.72 | 40.72 | 49.4 | -- |
| ab: clusters | 102832 | 0.864 | 22.322 | 28.225 | 15.08 | 10.42 | 0.38 | 2.35 | 11.41 | 47.16 | 43.5 | -- |
| ab: clusters + occlusion | 102832 | 0.895 | 19.289 | 22.745 | 10.45 | 7.21 | 0.59 | 2.37 | 6.75 | 33.92 | 51.8 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.414 ms | 0.171 ms | 2.42x |
| `simd::cull_boxes_slabs` (4x) | 0.819 ms | 0.234 ms | 3.49x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.591 ms | 0.030 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.544 ms | 0.598 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.20 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 545.4 | 3.30x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1801.5 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1706.1 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 30918.8 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.511 | 112.490 | 118.460 | 23.64 | 8.8 |
| shader: runtime GLSL #450 | 1801.5 | 16550 | 6.211 | 119.896 | 123.666 | 22.09 | 8.3 |
| shader: runtime TSL NodeMaterial | 545.4 | 6387 | 2.722 | 122.126 | 127.196 | 23.82 | 8.2 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.048 | 8.149 | 10.115 | 2.21 | 2.77 | -- | 1.88 | 8.05 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.051 | 9.319 | 12.203 | 2.70 | 3.58 | -- | 1.72 | 10.26 |
| clusters | 0 | 0/35157 | 0 | -- | 0.075 | 4.314 | 8.855 | 0.24 | 0.37 | 0.19 | 3.25 | 3.79 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.084 | 4.658 | 8.546 | 0.23 | 0.31 | 0.31 | 2.84 | 3.86 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.044 | 0.043 | 1.03x | 0.061 |
| 62500 | 0.075 | 0.080 | 0.94x | 0.118 |
| 140625 | 0.180 | 0.204 | 0.89x | 0.084 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.22 | 2.85 | 318.3 | -- | -- | 1.65 | 2.02 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 2.64 | 360.4 | -- | -- | 1.46 | 1.63 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.20 | 2.85 | 327.1 | -- | -- | 2.21 | 1.66 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 2.85 | 319.2 | -- | -- | 2.13 | 1.64 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.23 | 5.32 | 185.8 | 2.32 | -- | 4.06 | 5.72 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.22 | 2.94 | 304.5 | -- | 0.73 | 2.47 | 2.37 | 6 | 230400 |
| 6: All 5 Combined | 0.24 | 3.09 | 294.5 | 0.07 | 0.75 | 1.93 | 2.53 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.868 | 1.098 | 2.61x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.553 | 27.220 | 1.56x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.082 | 0.045 | 1.82x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.941 | 1.618 | 1.20x |
