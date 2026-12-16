# Vela Benchmark Results (2026-12-16 · `a751ad4`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `a751ad4` (`a751ad48a671face78d64583b20b43912ad0ed33564d1f8aace5c39908ca64e5`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.380 | 9.068 | 10.461 | -- | -- | -- | -- | -- | -- | 4.57 | -- | 4.62 | 111.7 |
| 1: CSM Uncached | 6.024 | 22.989 | 26.925 | 6.90 | -- | -- | -- | -- | -- | 8.28 | -- | 13.18 | 43.9 |
| 1+2: CSM + Shadow Cache | 2.198 | 15.301 | 18.019 | 0.51 | -- | -- | -- | -- | -- | 11.42 | -- | 11.95 | 66.4 |
| 1-3: + HDR + Prepass Split | 2.375 | 10.943 | 13.280 | 0.52 | 3.22 | -- | -- | -- | -- | 0.22 | 0.03 | 4.08 | 92.3 |
| 1-5: + GTAO/Bent + Contact | 2.249 | 11.715 | 13.959 | 0.52 | 3.23 | -- | 0.19 | 0.04 | -- | 0.22 | 0.03 | 4.34 | 87.1 |
| 1-6: + F+ Lights | 2.190 | 11.531 | 13.927 | 0.52 | 3.28 | -- | 0.19 | 0.04 | -- | 0.22 | 0.03 | 4.36 | 86.7 |
| Sunset: + Haze + Shafts | 2.258 | 14.532 | 17.567 | 0.51 | 3.22 | -- | 0.19 | 0.04 | 0.15 | 0.26 | 0.04 | 4.54 | 70.8 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 2.134 | 13.837 | 17.287 | 0.52 | 3.56 | -- | 0.15 | 0.26 | 4.76 | 72.5 | -- |
| ab: no retained table | 7629840 | 5.932 | 14.866 | 17.857 | -- | 3.58 | -- | 0.13 | 0.22 | 4.19 | 67.1 | -- |
| ab: 512 mesh edits/frame | 263664 | 2.541 | 15.573 | 18.761 | 0.52 | 3.64 | -- | 1.33 | 0.28 | 6.67 | 66.4 | -- |
| ab: clusters | 102832 | 2.433 | 14.961 | 18.416 | 0.52 | 3.57 | 0.06 | 2.48 | 0.27 | 7.87 | 67.3 | -- |
| ab: clusters + occlusion | 102832 | 2.403 | 10.849 | 15.821 | 0.52 | 3.16 | 0.11 | 0.15 | 0.26 | 4.46 | 86.7 | 18730/33698 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.334 ms | 0.138 ms | 2.42x |
| `simd::cull_boxes_slabs` (4x) | 1.294 ms | 0.231 ms | 5.60x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 3.932 ms | 0.031 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.870 ms | 0.928 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 7.82 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 943.3 | 2.88x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2716.0 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2581.5 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 60105.3 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 2.933 | 31.840 | 33.650 | 4.20 | 32.1 |
| shader: runtime GLSL #450 | 2716.0 | 16550 | 3.302 | 30.388 | 32.808 | 4.11 | 32.6 |
| shader: runtime TSL NodeMaterial | 943.3 | 6387 | 3.417 | 31.718 | 34.767 | 4.12 | 32.0 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1743 ms** (7901 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.128 | 5.791 | 6.532 | 0.48 | 0.60 | -- | 0.06 | 1.31 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.121 | 5.800 | 6.293 | 0.48 | 0.60 | -- | 0.06 | 1.31 |
| clusters | 0 | 0/35157 | 0 | -- | 0.187 | 2.685 | 3.364 | 0.04 | 0.06 | 0.03 | 0.06 | 0.36 |
| clusters + occlusion | 0 | 0/35157 | 0 | 374/1904 (e1405 l28) | 0.178 | 2.721 | 3.430 | 0.04 | 0.05 | 0.07 | 0.06 | 0.39 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.044 | 0.039 | 1.13x | 0.053 |
| 62500 | 0.073 | 0.068 | 1.09x | 0.099 |
| 140625 | 0.218 | 0.223 | 0.98x | 0.147 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.57 | 2.73 | 381.1 | -- | -- | 0.11 | 0.41 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.61 | 2.75 | 365.4 | -- | -- | 0.15 | 0.45 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.52 | 2.78 | 369.8 | -- | -- | 0.17 | 0.46 | 0 | 0 |
| 3: Analytic Local Fog | 0.63 | 2.79 | 362.7 | -- | -- | 0.19 | 0.48 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.59 | 3.12 | 326.1 | 0.35 | -- | 0.15 | 0.80 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.63 | 2.85 | 361.5 | -- | 0.09 | 0.14 | 0.53 | 6 | 230400 |
| 6: All 5 Combined | 0.59 | 2.88 | 354.1 | 0.02 | 0.09 | 0.14 | 0.55 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 3.670 | 2.079 | 1.77x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 84.906 | 43.605 | 1.95x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.121 | 0.075 | 1.61x |
| Froxel `phi1(-u)` Integration (80x45x64) | 5.827 | 4.726 | 1.23x |
