# Vela Benchmark Results (2026-12-16 · `7e2f393`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `7e2f393` (`7e2f393d92b35742bdbf89892af00371cb7c109b5655da486aac4d9c5a751095`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.971 | 10.198 | 17.513 | -- | -- | -- | -- | -- | -- | 4.55 | -- | 4.61 | 89.6 |
| 1: CSM Uncached | 7.718 | 26.613 | 84.823 | 6.89 | -- | -- | -- | -- | -- | 8.27 | -- | 15.21 | 27.9 |
| 1+2: CSM + Shadow Cache | 2.338 | 15.806 | 27.541 | 0.52 | -- | -- | -- | -- | -- | 11.28 | -- | 11.83 | 58.0 |
| 1-3: + HDR + Prepass Split | 2.151 | 7.877 | 10.972 | 0.52 | 3.15 | -- | -- | -- | -- | 0.22 | 0.03 | 4.01 | 118.7 |
| 1-5: + GTAO/Bent + Contact | 2.160 | 11.057 | 49.912 | 0.52 | 3.16 | -- | 0.18 | 0.04 | -- | 0.22 | 0.03 | 4.25 | 50.8 |
| 1-6: + F+ Lights | 1.956 | 8.894 | 25.992 | 0.52 | 3.15 | -- | 0.18 | 0.04 | -- | 0.22 | 0.03 | 4.24 | 84.1 |
| Sunset: + Haze + Shafts | 2.630 | 11.710 | 18.084 | 0.51 | 3.15 | -- | 0.18 | 0.04 | 0.15 | 0.26 | 0.04 | 4.45 | 78.9 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 2.336 | 11.135 | 22.621 | 0.51 | 3.49 | -- | 0.15 | 0.26 | 4.66 | 76.1 | -- |
| ab: no retained table | 7629840 | 7.505 | 13.824 | 23.900 | -- | 3.50 | -- | 0.13 | 0.22 | 4.11 | 66.5 | -- |
| ab: 512 mesh edits/frame | 263664 | 2.439 | 11.731 | 22.292 | 0.52 | 3.49 | -- | 0.28 | 0.27 | 4.70 | 75.5 | -- |
| ab: clusters | 102832 | 2.336 | 10.828 | 13.854 | 0.52 | 3.47 | 0.05 | 2.39 | 0.27 | 6.93 | 88.8 | -- |
| ab: clusters + occlusion | 102832 | 3.382 | 12.834 | 19.845 | 0.52 | 3.16 | 0.11 | 0.15 | 0.26 | 4.45 | 75.6 | 18730/33698 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.323 ms | 0.134 ms | 2.41x |
| `simd::cull_boxes_slabs` (4x) | 1.331 ms | 0.223 ms | 5.97x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 5.852 ms | 0.031 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.977 ms | 0.977 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 15.09 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 950.8 | 2.86x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2717.4 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2644.6 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 61289.9 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 2.865 | 31.408 | 35.448 | 4.09 | 32.1 |
| shader: runtime GLSL #450 | 2717.4 | 16550 | 2.980 | 32.466 | 47.793 | 4.00 | 28.1 |
| shader: runtime TSL NodeMaterial | 950.8 | 6387 | 2.857 | 31.827 | 37.779 | 4.02 | 31.3 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1761 ms** (7901 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.092 | 5.797 | 6.511 | 0.48 | 0.59 | -- | 0.06 | 1.30 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.096 | 5.924 | 6.848 | 0.48 | 0.59 | -- | 0.06 | 1.30 |
| clusters | 0 | 0/35157 | 0 | -- | 0.129 | 2.679 | 3.901 | 0.04 | 0.06 | 0.03 | 0.06 | 0.36 |
| clusters + occlusion | 0 | 0/35157 | 0 | 374/1904 (e1405 l28) | 0.106 | 2.720 | 3.299 | 0.04 | 0.05 | 0.07 | 0.06 | 0.39 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.049 | 0.036 | 1.38x | 0.053 |
| 62500 | 0.082 | 0.065 | 1.26x | 0.096 |
| 140625 | 0.204 | 0.194 | 1.05x | 0.225 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.37 | 2.77 | 342.5 | -- | -- | 0.11 | 0.42 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.36 | 2.78 | 370.3 | -- | -- | 0.15 | 0.45 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.37 | 2.77 | 374.8 | -- | -- | 0.17 | 0.46 | 0 | 0 |
| 3: Analytic Local Fog | 0.40 | 2.81 | 353.6 | -- | -- | 0.19 | 0.48 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.42 | 3.12 | 338.2 | 0.35 | -- | 0.15 | 0.80 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.44 | 2.86 | 295.2 | -- | 0.09 | 0.14 | 0.53 | 6 | 230400 |
| 6: All 5 Combined | 0.46 | 2.90 | 317.7 | 0.02 | 0.09 | 0.14 | 0.55 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 6.665 | 2.998 | 2.22x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 109.172 | 60.050 | 1.82x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.145 | 0.097 | 1.50x |
| Froxel `phi1(-u)` Integration (80x45x64) | 5.389 | 3.465 | 1.56x |
