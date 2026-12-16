# Vela Benchmark Results (2026-12-16 · `7e2f393`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `7e2f393` (`7e2f393d92b35742bdbf89892af00371cb7c109b5655da486aac4d9c5a751095`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.564 | 19.332 | 20.854 | -- | -- | -- | -- | -- | -- | 16.63 | -- | 16.53 | 51.4 |
| 1: CSM Uncached | 3.243 | 33.087 | 34.765 | 10.58 | -- | -- | -- | -- | -- | 21.28 | -- | 32.21 | 30.1 |
| 1+2: CSM + Shadow Cache | 0.778 | 29.530 | 30.868 | 3.07 | -- | -- | -- | -- | -- | 24.49 | -- | 28.23 | 34.1 |
| 1-3: + HDR + Prepass Split | 0.680 | 10.300 | 11.146 | 6.27 | 4.66 | -- | -- | -- | -- | 1.38 | 1.48 | 13.68 | 98.6 |
| 1-5: + GTAO/Bent + Contact | 0.673 | 11.826 | 12.681 | 6.59 | 5.22 | -- | 1.25 | 0.71 | -- | 5.42 | 5.86 | 23.48 | 84.9 |
| 1-6: + F+ Lights | 0.679 | 11.886 | 12.703 | 6.56 | 5.15 | -- | 1.23 | 0.73 | -- | 5.22 | 6.02 | 22.72 | 85.2 |
| Sunset: + Haze + Shafts | 0.743 | 13.420 | 14.795 | 6.80 | 4.88 | -- | 2.47 | 0.83 | 1.45 | 6.97 | 6.95 | 28.22 | 73.1 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 1.399 | 16.304 | 17.536 | 7.97 | 7.19 | -- | 1.78 | 7.22 | 27.39 | 61.4 | -- |
| ab: no retained table | 7629840 | 1.905 | 14.139 | 15.220 | -- | 6.70 | -- | 1.44 | 6.69 | 18.85 | 70.3 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.796 | 15.129 | 16.045 | 8.07 | 7.06 | -- | 1.74 | 7.21 | 30.80 | 66.1 | -- |
| ab: clusters | 102832 | 0.659 | 14.971 | 16.061 | 8.30 | 6.88 | 0.23 | 1.74 | 7.34 | 28.63 | 67.0 | -- |
| ab: clusters + occlusion | 102832 | 0.682 | 13.302 | 14.136 | 6.61 | 4.88 | 0.43 | 1.58 | 4.45 | 21.94 | 75.0 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.216 ms | 0.085 ms | 2.55x |
| `simd::cull_boxes_slabs` (4x) | 0.620 ms | 0.190 ms | 3.26x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.526 ms | 0.022 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.412 ms | 0.418 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.06 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 461.5 | 3.32x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1531.5 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1407.5 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 27281.6 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.467 | 105.947 | 108.742 | 20.42 | 9.4 |
| shader: runtime GLSL #450 | 1531.5 | 16550 | 1.468 | 106.337 | 108.710 | 21.24 | 9.4 |
| shader: runtime TSL NodeMaterial | 461.5 | 6387 | 1.402 | 106.432 | 109.463 | 21.35 | 9.4 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1533 ms** (7902 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.050 | 7.802 | 9.826 | 2.13 | 2.65 | -- | 1.72 | 7.83 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.051 | 7.829 | 9.819 | 2.13 | 2.69 | -- | 1.72 | 8.00 |
| clusters | 0 | 0/35157 | 0 | -- | 0.063 | 2.543 | 3.980 | 0.11 | 0.22 | 0.09 | 1.63 | 2.07 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.065 | 2.524 | 4.028 | 0.10 | 0.18 | 0.16 | 1.71 | 1.88 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.036 | 0.036 | 1.01x | 0.033 |
| 62500 | 0.063 | 0.066 | 0.97x | 0.061 |
| 140625 | 0.147 | 0.145 | 1.02x | 0.052 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.23 | 2.42 | 376.8 | -- | -- | 1.46 | 1.61 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 2.54 | 347.3 | -- | -- | 1.56 | 1.64 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 2.61 | 329.0 | -- | -- | 1.86 | 1.57 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 2.79 | 318.6 | -- | -- | 1.94 | 1.61 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.22 | 4.52 | 204.9 | 2.02 | -- | 2.77 | 5.29 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.22 | 2.73 | 307.1 | -- | 0.75 | 2.57 | 2.21 | 6 | 230400 |
| 6: All 5 Combined | 0.22 | 2.92 | 300.3 | 0.07 | 0.73 | 1.77 | 2.78 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.890 | 1.094 | 2.64x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.513 | 27.346 | 1.55x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.085 | 0.046 | 1.84x |
| Froxel `phi1(-u)` Integration (80x45x64) | 2.709 | 1.580 | 1.71x |
