# Vela Benchmark Results (2026-12-16 · `be1964d`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `be1964d` (`be1964d9fd4ba986469fb32eabbfed82cf76a40d3108b89ab8da6176da1665a6`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.848 | 9.873 | 12.373 | -- | -- | -- | -- | -- | -- | 4.56 | -- | 4.62 | 99.9 |
| 1: CSM Uncached | 7.106 | 26.049 | 29.166 | 6.91 | -- | -- | -- | -- | -- | 8.30 | -- | 15.06 | 39.6 |
| 1+2: CSM + Shadow Cache | 2.831 | 17.268 | 19.559 | 0.53 | -- | -- | -- | -- | -- | 11.84 | -- | 12.41 | 59.4 |
| 1-3: + HDR + Prepass Split | 2.948 | 9.627 | 14.012 | 0.53 | 3.22 | -- | -- | -- | -- | 0.22 | 0.03 | 4.09 | 95.6 |
| 1-5: + GTAO/Bent + Contact | 3.360 | 10.747 | 13.121 | 0.53 | 3.21 | -- | 0.18 | 0.04 | -- | 0.22 | 0.03 | 4.31 | 92.0 |
| 1-6: + F+ Lights | 3.082 | 10.657 | 12.726 | 0.52 | 3.18 | -- | 0.18 | 0.04 | -- | 0.22 | 0.03 | 4.30 | 94.6 |
| Sunset: + Haze + Shafts | 3.429 | 12.821 | 15.748 | 0.52 | 3.18 | -- | 0.18 | 0.04 | 0.16 | 0.27 | 0.04 | 4.51 | 76.8 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 3.477 | 12.835 | 14.651 | 0.53 | 3.52 | -- | 2.40 | 0.28 | 7.00 | 76.3 | -- |
| ab: no retained table | 7629840 | 11.272 | 17.188 | 21.790 | -- | 3.54 | -- | 0.13 | 0.22 | 4.14 | 55.2 | -- |
| ab: 512 mesh edits/frame | 263664 | 3.058 | 11.911 | 14.702 | 0.53 | 3.52 | -- | 2.39 | 0.27 | 6.99 | 82.7 | -- |
| ab: clusters | 102832 | 2.783 | 11.805 | 14.251 | 0.53 | 3.52 | 0.06 | 2.41 | 0.27 | 7.05 | 86.1 | -- |
| ab: clusters + occlusion | 102832 | 2.961 | 11.996 | 14.730 | 0.52 | 3.19 | 0.11 | 0.16 | 0.27 | 4.54 | 81.7 | 18730/33698 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.314 ms | 0.133 ms | 2.36x |
| `simd::cull_boxes_slabs` (4x) | 1.260 ms | 0.223 ms | 5.66x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 7.007 ms | 0.032 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 2.252 ms | 2.566 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 8.75 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 949.4 | 2.94x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2791.5 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2648.8 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 64716.3 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 3.524 | 27.694 | 35.786 | 2.32 | 34.0 |
| shader: runtime GLSL #450 | 2791.5 | 16550 | 3.901 | 32.694 | 35.834 | 4.12 | 31.7 |
| shader: runtime TSL NodeMaterial | 949.4 | 6387 | 4.840 | 35.427 | 39.373 | 4.20 | 28.5 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **2654 ms** (7901 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.117 | 6.036 | 7.763 | 0.48 | 0.59 | -- | 0.06 | 1.31 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.121 | 5.983 | 6.988 | 0.48 | 0.59 | -- | 0.06 | 1.31 |
| clusters | 0 | 0/35157 | 0 | -- | 0.195 | 2.902 | 3.426 | 0.04 | 0.06 | 0.03 | 0.06 | 0.35 |
| clusters + occlusion | 0 | 0/35157 | 0 | 374/1904 (e1405 l28) | 0.186 | 2.747 | 3.774 | 0.04 | 0.05 | 0.08 | 0.06 | 0.40 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.045 | 0.036 | 1.24x | 0.053 |
| 62500 | 0.076 | 0.072 | 1.06x | 0.096 |
| 140625 | 0.195 | 0.234 | 0.83x | 0.222 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.62 | 2.87 | 372.6 | -- | -- | 0.12 | 0.42 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.62 | 2.89 | 367.2 | -- | -- | 0.15 | 0.45 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.60 | 2.75 | 425.6 | -- | -- | 0.17 | 0.46 | 0 | 0 |
| 3: Analytic Local Fog | 0.60 | 2.81 | 359.7 | -- | -- | 0.19 | 0.48 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.62 | 3.23 | 311.0 | 0.35 | -- | 0.15 | 0.80 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.68 | 2.96 | 339.1 | -- | 0.09 | 0.14 | 0.53 | 6 | 230400 |
| 6: All 5 Combined | 0.69 | 2.96 | 335.5 | 0.02 | 0.09 | 0.14 | 0.56 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 6.601 | 4.679 | 1.41x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 116.388 | 62.327 | 1.87x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.178 | 0.101 | 1.76x |
| Froxel `phi1(-u)` Integration (80x45x64) | 6.072 | 5.488 | 1.11x |
