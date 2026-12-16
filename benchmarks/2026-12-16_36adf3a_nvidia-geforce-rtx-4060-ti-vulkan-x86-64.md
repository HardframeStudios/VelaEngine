# Vela Benchmark Results (2026-12-16 · `36adf3a`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `36adf3a` (`36adf3a9d2afe0e69890e4f10809016d9af8a6cc2c1de3645b3dcef8da2c4add`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.670 | 4.732 | 5.351 | -- | -- | -- | -- | -- | -- | 2.31 | -- | 2.37 | 203.6 |
| 1: CSM Uncached | 7.772 | 15.492 | 19.333 | 2.41 | -- | -- | -- | -- | -- | 3.77 | -- | 6.23 | 60.6 |
| 1+2: CSM + Shadow Cache | 2.188 | 8.383 | 9.249 | 0.50 | -- | -- | -- | -- | -- | 4.51 | -- | 5.06 | 115.4 |
| 1-3: + HDR + Prepass Split | 1.925 | 5.826 | 7.942 | 0.51 | 0.93 | -- | -- | -- | -- | 0.21 | 0.03 | 1.79 | 157.5 |
| 1-5: + GTAO/Bent + Contact | 1.749 | 4.855 | 5.845 | 0.51 | 0.90 | -- | 0.18 | 0.04 | -- | 0.22 | 0.03 | 2.00 | 191.9 |
| 1-6: + F+ Lights | 1.730 | 5.841 | 6.023 | 0.51 | 0.90 | -- | 0.18 | 0.04 | -- | 0.22 | 0.03 | 2.00 | 174.1 |
| Sunset: + Haze + Shafts | 1.874 | 6.219 | 8.827 | 0.51 | 0.90 | -- | 0.18 | 0.04 | 0.15 | 0.26 | 0.03 | 2.19 | 145.6 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 1.913 | 5.769 | 6.233 | 0.51 | 1.26 | -- | 0.15 | 0.26 | 2.42 | 171.0 | -- |
| ab: no retained table | 7629840 | 4.774 | 7.829 | 9.821 | -- | 1.24 | -- | 0.13 | 0.22 | 1.85 | 126.1 | -- |
| ab: 512 mesh edits/frame | 263664 | 2.072 | 5.608 | 6.277 | 0.51 | 1.24 | -- | 0.15 | 0.26 | 2.42 | 168.6 | -- |
| ab: clusters | 102832 | 2.058 | 5.727 | 8.083 | 0.50 | 1.23 | 0.06 | 0.15 | 0.26 | 2.47 | 162.1 | -- |
| ab: clusters + occlusion | 102832 | 2.043 | 5.866 | 9.781 | 0.51 | 0.91 | 0.11 | 0.15 | 0.26 | 2.19 | 143.6 | 18719/33700 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.339 ms | 0.140 ms | 2.42x |
| `simd::cull_boxes_slabs` (4x) | 1.310 ms | 0.226 ms | 5.81x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 3.377 ms | 0.036 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.896 ms | 0.931 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 9.63 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 997.0 | 2.78x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2768.4 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2643.4 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 61660.1 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 2.692 | 22.838 | 24.698 | 1.84 | 42.9 |
| shader: runtime GLSL #450 | 2768.4 | 16550 | 2.767 | 22.847 | 23.726 | 1.86 | 42.7 |
| shader: runtime TSL NodeMaterial | 997.0 | 6387 | 2.659 | 23.133 | 25.041 | 1.88 | 41.7 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1403 ms** (7906 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.038 | 1.715 | 2.269 | 0.45 | 0.60 | -- | 0.07 | 1.28 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.037 | 1.685 | 2.232 | 0.44 | 0.60 | -- | 0.06 | 1.27 |
| clusters | 0 | 0/35157 | 0 | -- | 0.047 | 0.671 | 0.891 | 0.03 | 0.06 | 0.03 | 0.06 | 0.34 |
| clusters + occlusion | 0 | 0/35157 | 0 | 339/1876 (e1366 l28) | 0.047 | 0.772 | 0.968 | 0.03 | 0.05 | 0.06 | 0.06 | 0.37 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.042 | 0.031 | 1.35x | 0.029 |
| 62500 | 0.077 | 0.061 | 1.26x | 0.059 |
| 140625 | 0.172 | 0.139 | 1.24x | 0.111 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.20 | 0.73 | 1307.9 | -- | -- | 0.11 | 0.41 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.20 | 0.76 | 1258.2 | -- | -- | 0.15 | 0.44 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.21 | 0.85 | 1081.0 | -- | -- | 0.16 | 0.45 | 0 | 0 |
| 3: Analytic Local Fog | 0.27 | 0.90 | 1088.4 | -- | -- | 0.18 | 0.47 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.27 | 1.22 | 815.7 | 0.34 | -- | 0.15 | 0.78 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.30 | 0.98 | 992.6 | -- | 0.07 | 0.14 | 0.50 | 6 | 230400 |
| 6: All 5 Combined | 0.32 | 1.01 | 957.7 | 0.02 | 0.07 | 0.14 | 0.52 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 6.688 | 2.825 | 2.37x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 104.487 | 59.820 | 1.75x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.149 | 0.101 | 1.48x |
| Froxel `phi1(-u)` Integration (80x45x64) | 5.300 | 3.506 | 1.51x |
