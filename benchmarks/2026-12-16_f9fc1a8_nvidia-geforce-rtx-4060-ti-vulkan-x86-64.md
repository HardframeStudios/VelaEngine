# Vela Benchmark Results (2026-12-16 · `f9fc1a8`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `f9fc1a8` (`f9fc1a8967948f712de2b55bdad4c07393f5e1ab13eeb14ba4312e4ff7956ed4`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.806 | 9.992 | 11.868 | -- | -- | -- | -- | -- | -- | 4.56 | -- | 4.62 | 98.3 |
| 1: CSM Uncached | 5.497 | 24.643 | 27.843 | 7.07 | -- | -- | -- | -- | -- | 8.45 | -- | 15.40 | 41.2 |
| 1+2: CSM + Shadow Cache | 1.900 | 15.835 | 17.854 | 0.53 | -- | -- | -- | -- | -- | 11.39 | -- | 11.98 | 64.1 |
| 1-3: + HDR + Prepass Split | 1.962 | 8.835 | 9.863 | 0.52 | 3.16 | -- | -- | -- | -- | 0.22 | 0.03 | 4.05 | 115.8 |
| 1-5: + GTAO/Bent + Contact | 1.879 | 8.850 | 10.838 | 0.52 | 3.17 | -- | 0.19 | 0.04 | -- | 0.22 | 0.03 | 4.30 | 111.5 |
| 1-6: + F+ Lights | 1.862 | 8.853 | 11.851 | 0.52 | 3.18 | -- | 0.19 | 0.04 | -- | 0.22 | 0.03 | 4.29 | 106.3 |
| Sunset: + Haze + Shafts | 1.871 | 10.854 | 12.889 | 0.52 | 3.15 | -- | 0.19 | 0.04 | 0.16 | 0.26 | 0.04 | 4.49 | 92.0 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 2.020 | 11.849 | 13.983 | 0.53 | 3.56 | -- | 0.54 | 0.27 | 5.15 | 87.0 | -- |
| ab: no retained table | 7629840 | 5.315 | 11.832 | 14.799 | -- | 3.57 | -- | 0.13 | 0.22 | 4.18 | 83.7 | -- |
| ab: 512 mesh edits/frame | 263664 | 1.978 | 11.570 | 12.830 | 0.53 | 3.50 | -- | 0.38 | 0.27 | 4.94 | 90.3 | -- |
| ab: clusters | 102832 | 1.890 | 11.851 | 13.828 | 0.53 | 3.49 | 0.06 | 2.41 | 0.27 | 7.13 | 86.6 | -- |
| ab: clusters + occlusion | 102832 | 1.894 | 11.835 | 13.832 | 0.53 | 3.23 | 0.11 | 0.16 | 0.27 | 4.53 | 87.9 | 18730/33698 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.313 ms | 0.134 ms | 2.34x |
| `simd::cull_boxes_slabs` (4x) | 1.276 ms | 0.222 ms | 5.74x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 2.600 ms | 0.031 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.807 ms | 0.850 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 7.70 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 928.8 | 2.86x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2656.0 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2528.3 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 56403.9 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 2.585 | 31.846 | 34.856 | 4.23 | 32.1 |
| shader: runtime GLSL #450 | 2656.0 | 16550 | 2.550 | 29.863 | 32.849 | 4.11 | 33.3 |
| shader: runtime TSL NodeMaterial | 928.8 | 6387 | 2.544 | 29.854 | 33.830 | 4.13 | 33.1 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **2260 ms** (7901 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.084 | 5.993 | 7.038 | 0.48 | 0.60 | -- | 0.06 | 1.30 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.079 | 5.996 | 7.176 | 0.48 | 0.60 | -- | 0.06 | 1.31 |
| clusters | 0 | 0/35157 | 0 | -- | 0.099 | 2.754 | 3.191 | 0.04 | 0.06 | 0.03 | 0.06 | 0.36 |
| clusters + occlusion | 0 | 0/35157 | 0 | 374/1904 (e1405 l28) | 0.097 | 2.943 | 5.090 | 0.04 | 0.05 | 0.07 | 0.06 | 0.41 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.042 | 0.036 | 1.17x | 0.052 |
| 62500 | 0.075 | 0.068 | 1.11x | 0.095 |
| 140625 | 0.197 | 0.196 | 1.00x | 0.216 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.28 | 3.00 | 346.8 | -- | -- | 0.12 | 0.42 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.27 | 3.00 | 355.0 | -- | -- | 0.15 | 0.45 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.27 | 3.00 | 348.8 | -- | -- | 0.17 | 0.47 | 0 | 0 |
| 3: Analytic Local Fog | 0.29 | 3.00 | 340.9 | -- | -- | 0.19 | 0.49 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.31 | 3.00 | 309.3 | 0.35 | -- | 0.15 | 0.80 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.34 | 3.00 | 331.9 | -- | 0.09 | 0.14 | 0.53 | 6 | 230400 |
| 6: All 5 Combined | 0.36 | 3.02 | 339.4 | 0.02 | 0.09 | 0.14 | 0.55 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 6.908 | 2.622 | 2.63x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 106.695 | 61.036 | 1.75x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.160 | 0.099 | 1.62x |
| Froxel `phi1(-u)` Integration (80x45x64) | 4.940 | 2.849 | 1.73x |
