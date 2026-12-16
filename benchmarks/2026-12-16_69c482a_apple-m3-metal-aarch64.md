# Vela Benchmark Results (2026-12-16 · `69c482a`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `69c482a` (`69c482af6654124bff13019c1ad54098080a4c8acf7fd1a5f9926a38643ad4d1`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.619 | 20.169 | 21.830 | -- | -- | -- | -- | -- | -- | 17.30 | -- | 17.41 | 49.1 |
| 1: CSM Uncached | 3.371 | 41.814 | 73.391 | 13.75 | -- | -- | -- | -- | -- | 28.40 | -- | 42.64 | 20.7 |
| 1+2: CSM + Shadow Cache | 0.871 | 39.262 | 46.485 | 3.92 | -- | -- | -- | -- | -- | 33.20 | -- | 37.67 | 24.9 |
| 1-3: + HDR + Prepass Split | 0.842 | 12.921 | 28.467 | 9.82 | 7.13 | -- | -- | -- | -- | 2.03 | 2.42 | 19.57 | 63.9 |
| 1-5: + GTAO/Bent + Contact | 0.832 | 13.735 | 19.424 | 7.84 | 6.17 | -- | 1.86 | 0.99 | -- | 6.04 | 6.33 | 28.45 | 68.8 |
| 1-6: + F+ Lights | 0.985 | 21.244 | 27.320 | 13.25 | 9.37 | -- | 3.14 | 1.64 | -- | 10.22 | 10.83 | 46.18 | 46.3 |
| Sunset: + Haze + Shafts | 0.847 | 16.928 | 20.480 | 8.06 | 6.13 | -- | 2.42 | 1.19 | 1.84 | 8.71 | 8.47 | 34.89 | 57.4 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.869 | 20.561 | 32.715 | 13.17 | 10.38 | -- | 2.37 | 10.17 | 42.14 | 43.7 | -- |
| ab: no retained table | 7629840 | 2.484 | 18.949 | 33.229 | -- | 8.61 | -- | 1.93 | 9.05 | 26.37 | 47.1 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.997 | 18.935 | 25.028 | 12.80 | 8.96 | -- | 2.13 | 9.15 | 39.12 | 50.1 | -- |
| ab: clusters | 102832 | 1.640 | 25.613 | 30.983 | 15.93 | 11.56 | 0.38 | 2.85 | 12.29 | 52.70 | 38.5 | -- |
| ab: clusters + occlusion | 102832 | 1.187 | 19.434 | 28.600 | 9.91 | 7.78 | 0.57 | 2.28 | 6.16 | 33.82 | 49.0 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.629 ms | 0.285 ms | 2.20x |
| `simd::cull_boxes_slabs` (4x) | 1.110 ms | 0.290 ms | 3.82x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.846 ms | 0.037 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.696 ms | 0.743 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 5.63 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 673.3 | 3.05x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2053.6 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1951.8 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 30834.0 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.511 | 119.382 | 134.367 | 24.43 | 8.2 |
| shader: runtime GLSL #450 | 2053.6 | 16550 | 3.003 | 139.960 | 174.512 | 29.29 | 6.9 |
| shader: runtime TSL NodeMaterial | 673.3 | 6387 | 6.182 | 128.770 | 135.861 | 23.49 | 7.8 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.050 | 8.050 | 10.224 | 2.24 | 2.83 | -- | 1.74 | 7.97 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.055 | 9.827 | 14.907 | 3.04 | 3.69 | -- | 2.28 | 10.57 |
| clusters | 0 | 0/35157 | 0 | -- | 0.085 | 6.390 | 9.951 | 0.47 | 0.55 | 0.25 | 4.38 | 5.99 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.088 | 4.482 | 7.632 | 0.21 | 0.29 | 0.28 | 3.02 | 3.24 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.046 | 0.048 | 0.96x | 0.068 |
| 62500 | 0.082 | 0.085 | 0.97x | 0.135 |
| 140625 | 0.208 | 0.213 | 0.97x | 0.077 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.23 | 2.99 | 308.5 | -- | -- | 2.00 | 2.25 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 2.62 | 339.3 | -- | -- | 2.91 | 1.22 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 2.70 | 328.9 | -- | -- | 1.61 | 1.70 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 2.88 | 300.0 | -- | -- | -- | 1.29 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.23 | 5.49 | 172.6 | 2.73 | -- | 4.37 | 6.62 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.22 | 3.31 | 291.4 | -- | 0.91 | 2.28 | 2.80 | 6 | 230400 |
| 6: All 5 Combined | 0.23 | 3.57 | 266.3 | 0.08 | 0.95 | 2.40 | 2.92 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 4.002 | 1.839 | 2.18x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.456 | 28.123 | 1.51x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.089 | 0.048 | 1.85x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.435 | 1.587 | 0.90x |
