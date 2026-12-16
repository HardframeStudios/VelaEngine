# Vela Benchmark Results (2026-12-16 · `c81b175`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `c81b175` (`c81b175c8bb16ea8adcd675c391651eb961e85e735f14f34aedf19fb2ad0a2bb`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.877 | 16.843 | 18.200 | -- | -- | -- | -- | -- | -- | 14.41 | -- | 0.21 | 58.1 |
| 1: CSM Uncached | 3.927 | 33.176 | 34.955 | 16.14 | -- | -- | -- | -- | -- | 16.92 | -- | 33.47 | 30.1 |
| 1+2: CSM + Shadow Cache | 1.465 | 26.717 | 28.525 | 9.12 | -- | -- | -- | -- | -- | 16.70 | -- | 26.70 | 37.1 |
| 1-3: + HDR + Prepass Split | 1.347 | 15.924 | 16.965 | 11.02 | 5.67 | -- | -- | -- | -- | 0.66 | -- | 17.81 | 62.8 |
| 1-5: + GTAO/Bent + Contact | 1.307 | 16.540 | 17.179 | 9.16 | 4.78 | -- | 1.80 | 0.39 | -- | 2.74 | -- | 17.66 | 60.0 |
| 1-6: + F+ Lights | 1.334 | 16.603 | 17.176 | 9.15 | 4.78 | 1.11 | 1.59 | 0.26 | -- | 2.83 | -- | 17.98 | 60.0 |
| Sunset: + Haze + Shafts | 1.470 | 18.232 | 19.112 | 9.23 | 5.25 | 0.92 | 2.00 | 0.27 | 1.28 | 3.82 | -- | 20.91 | 55.1 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 222624 | 1.400 | 16.793 | 19.571 | 11.41 | 6.54 | -- | 1.59 | 4.94 | 22.13 | 58.1 | -- |
| ab: no retained table | 7623120 | 2.528 | 19.728 | 20.841 | 12.89 | 6.91 | -- | 1.58 | 5.45 | 27.80 | 51.0 | -- |
| ab: 512 mesh edits/frame | 344608 | 1.464 | 18.284 | 19.529 | 12.73 | 6.92 | -- | 1.53 | 5.29 | 27.71 | 54.2 | -- |
| ab: clusters | 222624 | 1.434 | 18.346 | 19.028 | 9.18 | 5.64 | 0.28 | 1.32 | 6.88 | 21.39 | 55.0 | -- |
| ab: clusters + occlusion | 222624 | 1.458 | 18.201 | 19.217 | 9.24 | 5.21 | 0.48 | 1.89 | 3.37 | 21.50 | 55.2 | 9638/33951 |

### Garden CPU & SIMD Micro-benchmarks (95289 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.265 ms | 0.143 ms | 1.86x |
| `simd::cull_boxes_slabs` (4x) | 0.566 ms | 0.165 ms | 3.42x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.293 ms | 0.031 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.705 ms | 0.692 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.51 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 433.3 | 2.42x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1050.3 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 927.1 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 24295.6 | Naga IR + binding/layout check |

| Pipeline (95289 meshes, 26020 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 14865 | 2.130 | 99.976 | 101.231 | 16.36 | 10.0 |
| shader: runtime GLSL #450 | 1050.3 | 16547 | 2.092 | 99.741 | 101.704 | 16.30 | 10.0 |
| shader: runtime TSL NodeMaterial | 433.3 | 6377 | 8.753 | 108.306 | 111.003 | 17.19 | 9.2 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.050 | 6.002 | 8.135 | 1.89 | 2.47 | -- | 2.11 | 5.88 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.051 | 5.983 | 8.289 | 1.89 | 2.48 | -- | 2.44 | 5.74 |
| clusters | 0 | 0/41686 | 0 | -- | 0.082 | 2.976 | 4.548 | 0.28 | 0.20 | 0.11 | 1.35 | 2.13 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.081 | 3.132 | 4.796 | 0.29 | 0.17 | 0.20 | 1.28 | 1.66 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.043 | 0.044 | 0.97x | 0.063 |
| 62500 | 0.064 | 0.062 | 1.02x | 0.093 |
| 140625 | 0.142 | 0.143 | 0.99x | 0.068 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.26 | 2.75 | 327.1 | -- | -- | 1.76 | 2.04 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.22 | 2.79 | 323.7 | -- | -- | 1.81 | 2.03 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.22 | 2.81 | 322.2 | -- | -- | 2.05 | 2.05 | 0 | 0 |
| 3: Analytic Local Fog | 0.23 | 2.93 | 310.7 | -- | -- | 2.16 | 2.07 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.24 | 3.68 | 249.3 | 0.71 | -- | 2.50 | 3.15 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.26 | 3.15 | 297.2 | -- | 0.31 | 2.45 | 2.29 | 6 | 230400 |
| 6: All 5 Combined | 0.30 | 3.81 | 240.4 | 0.71 | 0.51 | 2.47 | 3.34 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 3.965 | 1.796 | 2.21x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 21.167 | 11.677 | 1.81x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.083 | 0.054 | 1.53x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.336 | 1.590 | 0.84x |
