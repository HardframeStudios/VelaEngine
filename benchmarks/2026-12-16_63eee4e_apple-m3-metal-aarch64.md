# Vela Benchmark Results (2026-12-16 · `63eee4e`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `63eee4e` (`63eee4e86aa17cfa9ccfddc1f3de1056c069486a76209b2aba6cfe7b02fd546b`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.025 | 25.196 | 48.983 | -- | -- | -- | -- | -- | -- | 21.92 | -- | 22.09 | 32.5 |
| 1: CSM Uncached | 6.571 | 49.658 | 63.807 | 24.21 | -- | -- | -- | -- | -- | 25.74 | -- | 50.64 | 19.4 |
| 1+2: CSM + Shadow Cache | 1.083 | 34.092 | 44.570 | 6.35 | -- | -- | -- | -- | -- | 26.73 | -- | 33.68 | 28.0 |
| 1-3: + HDR + Prepass Split | 1.081 | 15.284 | 40.153 | 12.31 | 7.89 | -- | -- | -- | -- | 1.57 | 2.59 | 22.72 | 47.5 |
| 1-5: + GTAO/Bent + Contact | 1.103 | 16.613 | 17.514 | 9.61 | 5.51 | -- | 2.32 | 0.87 | -- | 5.88 | 5.87 | 29.13 | 59.9 |
| 1-6: + F+ Lights | 1.278 | 17.255 | 21.636 | 11.72 | 6.82 | 0.44 | 2.24 | 1.18 | -- | 6.44 | 3.64 | 34.69 | 56.5 |
| Sunset: + Haze + Shafts | 1.222 | 17.530 | 25.126 | 10.21 | 5.92 | 0.39 | 3.35 | 0.83 | 2.36 | 4.18 | 4.56 | 33.01 | 54.0 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 1.159 | 22.267 | 33.604 | 16.30 | 10.46 | -- | 2.53 | 9.43 | 48.62 | 40.8 | -- |
| ab: no retained table | 7629840 | 2.631 | 23.089 | 42.456 | 14.59 | 10.36 | -- | 2.47 | 9.38 | 45.81 | 37.8 | -- |
| ab: 512 mesh edits/frame | 263664 | 1.314 | 20.158 | 27.406 | 13.89 | 9.01 | -- | 2.09 | 8.40 | 41.40 | 47.4 | -- |
| ab: clusters | 102832 | 1.123 | 20.379 | 23.719 | 14.88 | 9.18 | 0.31 | 2.34 | 8.86 | 42.03 | 48.1 | -- |
| ab: clusters + occlusion | 102832 | 1.171 | 19.434 | 25.594 | 12.36 | 7.29 | 0.59 | 2.30 | 4.64 | 34.45 | 50.0 | 18409/33914 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.462 ms | 0.248 ms | 1.86x |
| `simd::cull_boxes_slabs` (4x) | 0.838 ms | 0.286 ms | 2.93x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.339 ms | 0.032 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.120 ms | 1.090 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 5.70 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 625.0 | 2.42x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1513.8 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1333.7 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 28861.0 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 14878 | 2.136 | 103.200 | 105.586 | 20.15 | 9.7 |
| shader: runtime GLSL #450 | 1513.8 | 16556 | 2.158 | 102.930 | 105.047 | 19.28 | 9.7 |
| shader: runtime TSL NodeMaterial | 625.0 | 6387 | 8.606 | 110.182 | 112.389 | 19.41 | 9.2 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.052 | 5.988 | 8.379 | 1.89 | 2.48 | -- | 2.08 | 5.84 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.054 | 6.018 | 8.066 | 1.88 | 2.46 | -- | 1.88 | 5.86 |
| clusters | 0 | 0/41686 | 0 | -- | 0.081 | 2.975 | 4.296 | 0.27 | 0.20 | 0.11 | 1.42 | 2.01 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.081 | 3.182 | 4.729 | 0.28 | 0.17 | 0.19 | 1.22 | 1.69 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.043 | 0.042 | 1.01x | 0.063 |
| 62500 | 0.065 | 0.064 | 1.02x | 0.094 |
| 140625 | 0.141 | 0.142 | 0.99x | 0.069 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.24 | 2.77 | 343.6 | -- | -- | 1.76 | 2.03 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.22 | 2.83 | 318.2 | -- | -- | 1.82 | 2.04 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.22 | 2.77 | 322.4 | -- | -- | 1.82 | 2.08 | 0 | 0 |
| 3: Analytic Local Fog | 0.23 | 2.88 | 307.9 | -- | -- | 2.09 | 2.08 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.25 | 3.79 | 241.7 | 0.81 | -- | 2.58 | 3.27 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.26 | 3.10 | 298.8 | -- | 0.31 | 1.92 | 2.43 | 6 | 230400 |
| 6: All 5 Combined | 0.28 | 3.90 | 236.9 | 0.72 | 0.54 | 2.81 | 3.40 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 4.025 | 1.830 | 2.20x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 20.722 | 11.947 | 1.73x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.097 | 0.045 | 2.17x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.941 | 1.593 | 1.22x |
