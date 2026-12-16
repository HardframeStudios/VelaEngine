# Vela Benchmark Results (2026-12-16 · `f9fc1a8`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `f9fc1a8` (`f9fc1a8967948f712de2b55bdad4c07393f5e1ab13eeb14ba4312e4ff7956ed4`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.609 | 19.614 | 21.422 | -- | -- | -- | -- | -- | -- | 17.04 | -- | 16.97 | 50.6 |
| 1: CSM Uncached | 4.403 | 43.985 | 87.373 | 12.96 | -- | -- | -- | -- | -- | 27.07 | -- | 39.70 | 19.8 |
| 1+2: CSM + Shadow Cache | 0.904 | 40.084 | 48.533 | 3.97 | -- | -- | -- | -- | -- | 33.89 | -- | 38.25 | 24.4 |
| 1-3: + HDR + Prepass Split | 0.716 | 11.431 | 14.558 | 7.71 | 5.76 | -- | -- | -- | -- | 1.57 | 1.94 | 17.54 | 83.6 |
| 1-5: + GTAO/Bent + Contact | 0.846 | 16.534 | 26.965 | 10.98 | 7.34 | -- | 2.40 | 1.16 | -- | 7.52 | 8.06 | 35.75 | 54.9 |
| 1-6: + F+ Lights | 0.786 | 15.742 | 20.922 | 9.97 | 7.18 | -- | 2.20 | 1.14 | -- | 7.46 | 8.98 | 33.32 | 60.6 |
| Sunset: + Haze + Shafts | 0.829 | 17.812 | 23.206 | 10.84 | 6.75 | -- | 3.48 | 1.30 | 2.03 | 9.69 | 9.85 | 40.76 | 52.9 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.728 | 20.914 | 23.008 | 13.47 | 9.81 | -- | 2.33 | 10.26 | 42.28 | 47.6 | -- |
| ab: no retained table | 7629840 | 2.431 | 16.920 | 20.296 | -- | 7.96 | -- | 1.78 | 7.84 | 22.11 | 57.9 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.977 | 18.725 | 31.824 | 12.60 | 8.58 | -- | 2.10 | 8.87 | 40.92 | 48.0 | -- |
| ab: clusters | 102832 | 0.760 | 21.271 | 24.664 | 13.95 | 10.16 | 0.32 | 2.31 | 10.61 | 43.62 | 46.7 | -- |
| ab: clusters + occlusion | 102832 | 0.796 | 18.502 | 22.460 | 10.05 | 7.13 | 0.56 | 2.36 | 6.52 | 34.13 | 53.6 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.219 ms | 0.098 ms | 2.24x |
| `simd::cull_boxes_slabs` (4x) | 0.775 ms | 0.236 ms | 3.28x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.627 ms | 0.029 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.462 ms | 0.482 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.05 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 520.0 | 3.29x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1709.0 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1627.9 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 31245.6 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.463 | 110.703 | 117.134 | 22.26 | 8.9 |
| shader: runtime GLSL #450 | 1709.0 | 16550 | 1.454 | 118.947 | 129.128 | 23.33 | 8.3 |
| shader: runtime TSL NodeMaterial | 520.0 | 6387 | 1.478 | 118.219 | 126.343 | 23.36 | 8.4 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **2792 ms** (7902 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.050 | 8.072 | 10.188 | 2.22 | 2.84 | -- | 2.22 | 8.17 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.054 | 9.764 | 13.033 | 3.00 | 3.66 | -- | 1.17 | 10.47 |
| clusters | 0 | 0/35157 | 0 | -- | 0.074 | 4.185 | 7.786 | 0.23 | 0.35 | 0.15 | 3.73 | 3.98 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.076 | 4.009 | 7.342 | 0.21 | 0.27 | 0.24 | 2.41 | 3.38 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.042 | 0.042 | 0.99x | 0.038 |
| 62500 | 0.073 | 0.073 | 0.99x | 0.071 |
| 140625 | 0.180 | 0.186 | 0.97x | 0.061 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.22 | 2.88 | 319.8 | -- | -- | 1.98 | 2.05 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 2.61 | 332.1 | -- | -- | 1.63 | 1.65 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 2.72 | 326.5 | -- | -- | 1.69 | 1.66 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 2.93 | 309.0 | -- | -- | 1.81 | 1.77 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.22 | 4.79 | 197.8 | 2.11 | -- | 3.66 | 5.45 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.21 | 2.85 | 304.6 | -- | 0.64 | 1.71 | 2.38 | 6 | 230400 |
| 6: All 5 Combined | 0.22 | 3.02 | 299.6 | 0.07 | 0.65 | 1.78 | 2.42 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.856 | 1.093 | 2.61x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.333 | 27.009 | 1.57x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.092 | 0.046 | 2.00x |
| Froxel `phi1(-u)` Integration (80x45x64) | 2.745 | 1.561 | 1.76x |
