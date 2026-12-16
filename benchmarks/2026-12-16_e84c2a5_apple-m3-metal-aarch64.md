# Vela Benchmark Results (2026-12-16 · `e84c2a5`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `e84c2a5` (`e84c2a5ca60176fa5611eac926215b57413b866f91a8d5f4b817dac6472ad5dd`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.564 | 19.435 | 20.916 | -- | -- | -- | -- | -- | -- | 16.59 | -- | 16.21 | 51.4 |
| 1: CSM Uncached | 3.263 | 33.353 | 34.679 | 10.64 | -- | -- | -- | -- | -- | 21.79 | -- | 32.59 | 30.1 |
| 1+2: CSM + Shadow Cache | 0.757 | 29.120 | 31.402 | 3.07 | -- | -- | -- | -- | -- | 24.45 | -- | 27.87 | 34.1 |
| 1-3: + HDR + Prepass Split | 0.682 | 10.264 | 11.030 | 6.27 | 4.65 | -- | -- | -- | -- | 1.36 | 1.43 | 14.13 | 99.0 |
| 1-5: + GTAO/Bent + Contact | 0.676 | 11.724 | 12.645 | 6.58 | 4.96 | -- | 1.19 | 0.71 | -- | 5.09 | 5.98 | 23.05 | 85.9 |
| 1-6: + F+ Lights | 0.668 | 11.700 | 12.732 | 6.64 | 5.24 | -- | 1.25 | 0.73 | -- | 5.29 | 5.70 | 24.02 | 84.7 |
| Sunset: + Haze + Shafts | 0.675 | 13.168 | 14.521 | 6.73 | 5.04 | -- | 2.21 | 0.85 | 1.47 | 6.78 | 7.33 | 26.81 | 74.8 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.611 | 16.062 | 17.248 | 8.44 | 7.70 | -- | 1.86 | 7.63 | 29.69 | 62.5 | -- |
| ab: no retained table | 7629840 | 2.054 | 16.739 | 19.732 | -- | 7.97 | -- | 1.68 | 8.02 | 21.78 | 58.7 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.901 | 17.321 | 23.685 | 11.71 | 7.99 | -- | 1.74 | 8.59 | 36.23 | 54.6 | -- |
| ab: clusters | 102832 | 0.693 | 18.170 | 22.314 | 9.54 | 8.12 | 0.29 | 2.21 | 9.24 | 36.83 | 53.7 | -- |
| ab: clusters + occlusion | 102832 | 0.747 | 17.732 | 21.541 | 9.17 | 7.02 | 0.52 | 2.35 | 6.55 | 32.24 | 54.5 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.231 ms | 0.103 ms | 2.23x |
| `simd::cull_boxes_slabs` (4x) | 0.667 ms | 0.190 ms | 3.50x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.592 ms | 0.022 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.444 ms | 0.476 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.97 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 499.5 | 3.25x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1624.6 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1554.0 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 29571.5 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.436 | 110.366 | 113.752 | 21.57 | 9.1 |
| shader: runtime GLSL #450 | 1624.6 | 16550 | 1.478 | 124.649 | 128.777 | 24.80 | 8.0 |
| shader: runtime TSL NodeMaterial | 499.5 | 6387 | 1.436 | 125.405 | 130.113 | 25.09 | 8.0 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.048 | 8.128 | 9.978 | 2.38 | 2.91 | -- | 1.81 | 8.89 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.053 | 10.690 | 15.327 | 3.07 | 3.90 | -- | 3.03 | 11.61 |
| clusters | 0 | 0/35157 | 0 | -- | 0.075 | 5.073 | 8.388 | 0.33 | 0.43 | 0.19 | 2.95 | 5.31 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.077 | 4.547 | 7.411 | 0.25 | 0.30 | 0.27 | 2.35 | 3.83 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.041 | 0.043 | 0.97x | 0.038 |
| 62500 | 0.069 | 0.068 | 1.01x | 0.074 |
| 140625 | 0.174 | 0.182 | 0.96x | 0.059 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.19 | 2.58 | 391.1 | -- | -- | -- | 1.66 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.17 | 2.47 | 394.3 | -- | -- | -- | 1.28 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.17 | 2.58 | 376.4 | -- | -- | -- | 1.50 | 0 | 0 |
| 3: Analytic Local Fog | 0.18 | 2.85 | 355.8 | -- | -- | -- | 1.54 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.18 | 4.73 | 210.5 | 2.10 | -- | 3.58 | 4.02 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.21 | 2.89 | 335.1 | -- | 0.78 | 1.82 | 2.35 | 6 | 230400 |
| 6: All 5 Combined | 0.22 | 3.04 | 317.8 | 0.07 | 0.80 | 1.95 | 2.56 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.862 | 1.092 | 2.62x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.017 | 27.851 | 1.51x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.084 | 0.044 | 1.90x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.340 | 1.600 | 0.84x |
