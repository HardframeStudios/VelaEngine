# Vela Benchmark Results (2026-12-16 · `89e1ab9`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `89e1ab9` (`89e1ab9297a3111b641d85ee3550b23fd65b3b7545c5769478345922998c6cfb`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.633 | 20.528 | 22.150 | -- | -- | -- | -- | -- | -- | 17.32 | -- | 16.95 | 48.6 |
| 1: CSM Uncached | 3.602 | 44.617 | 79.261 | 15.56 | -- | -- | -- | -- | -- | 29.11 | -- | 44.92 | 19.6 |
| 1+2: CSM + Shadow Cache | 0.887 | 41.198 | 46.087 | 3.99 | -- | -- | -- | -- | -- | 35.09 | -- | 39.70 | 24.2 |
| 1-3: + HDR + Prepass Split | 0.890 | 14.911 | 25.308 | 10.19 | 8.12 | -- | -- | -- | -- | 2.07 | 2.51 | 22.01 | 59.7 |
| 1-5: + GTAO/Bent + Contact | 0.940 | 16.873 | 20.867 | 9.69 | 7.13 | -- | 2.31 | 0.78 | -- | 6.93 | 7.42 | 32.33 | 57.3 |
| 1-6: + F+ Lights | 1.176 | 17.728 | 26.678 | 10.96 | 8.03 | -- | 2.19 | 0.67 | -- | 7.81 | 7.83 | 37.68 | 52.1 |
| Sunset: + Haze + Shafts | 1.214 | 22.278 | 37.848 | 12.15 | 7.85 | -- | 4.51 | 0.85 | 2.65 | 8.44 | 8.22 | 44.32 | 40.9 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.849 | 19.349 | 27.130 | 12.80 | 9.63 | -- | 2.17 | 9.34 | 40.07 | 48.8 | -- |
| ab: no retained table | 7629840 | 3.154 | 19.036 | 21.078 | -- | 8.51 | -- | 1.92 | 8.60 | 23.77 | 52.2 | -- |
| ab: 512 mesh edits/frame | 263664 | 1.346 | 19.808 | 25.169 | 12.25 | 9.04 | -- | 2.22 | 9.00 | 37.43 | 48.4 | -- |
| ab: clusters | 102832 | 0.979 | 22.620 | 29.855 | 14.88 | 10.95 | 0.39 | 2.55 | 11.52 | 48.96 | 42.7 | -- |
| ab: clusters + occlusion | 102832 | 1.057 | 24.431 | 31.369 | 13.84 | 10.02 | 0.74 | 2.97 | 7.91 | 44.35 | 41.1 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.462 ms | 0.208 ms | 2.22x |
| `simd::cull_boxes_slabs` (4x) | 0.837 ms | 0.233 ms | 3.60x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.794 ms | 0.033 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.651 ms | 0.675 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 5.20 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 584.4 | 3.24x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1891.0 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1704.7 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 29814.6 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.568 | 126.536 | 137.129 | 24.95 | 8.0 |
| shader: runtime GLSL #450 | 1891.0 | 16550 | 1.575 | 131.514 | 136.760 | 25.52 | 7.6 |
| shader: runtime TSL NodeMaterial | 584.4 | 6387 | 7.067 | 131.677 | 137.870 | 25.99 | 7.6 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.048 | 8.308 | 10.506 | 2.34 | 2.97 | -- | 1.93 | 8.83 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.062 | 13.397 | 18.536 | 5.38 | 5.46 | -- | 2.93 | 15.13 |
| clusters | 0 | 0/35157 | 0 | -- | 0.078 | 5.121 | 7.958 | 0.24 | 0.44 | 0.20 | 2.97 | 4.31 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.084 | 4.784 | 6.838 | 0.20 | 0.29 | 0.28 | 2.15 | 3.74 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.047 | 0.047 | 1.01x | 0.068 |
| 62500 | 0.081 | 0.081 | 0.99x | 0.126 |
| 140625 | 0.179 | 0.212 | 0.85x | 0.083 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.26 | 2.77 | 323.4 | -- | -- | 1.50 | 1.80 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.23 | 3.05 | 299.0 | -- | -- | 1.76 | 1.91 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.26 | 3.48 | 264.5 | -- | -- | 2.00 | 2.14 | 0 | 0 |
| 3: Analytic Local Fog | 0.26 | 3.74 | 238.5 | -- | -- | 2.98 | 2.62 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.33 | 7.85 | 121.9 | 3.21 | -- | 7.84 | 8.06 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.33 | 4.81 | 200.2 | -- | 0.93 | 3.66 | 4.06 | 6 | 230400 |
| 6: All 5 Combined | 0.31 | 5.36 | 186.8 | 0.47 | 0.64 | 2.96 | 4.05 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 4.541 | 2.047 | 2.22x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 70.698 | 38.035 | 1.86x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.111 | 0.066 | 1.67x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.851 | 2.114 | 0.88x |
