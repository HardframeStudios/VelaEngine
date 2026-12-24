# Vela Benchmark Results (2026-12-24 · `8425ddf`)

| Field | Value |
| --- | --- |
| Date | `2026-12-24` |
| Commit | `8425ddf` (`8425ddfb5525ff9da04b7187c4e6e13c378ecf72f750495ad513c6c81e7d94d7`) |
| GPU / Backend | Apple M1 (Metal) |
| CPU / OS | Apple M1 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 3.616 | 27.258 | 27.941 | -- | -- | -- | -- | -- | -- | 20.80 | -- | 20.88 | 36.2 |
| 1: CSM Uncached | 14.685 | 51.743 | 54.101 | 4.07 | -- | -- | -- | -- | -- | 31.58 | -- | 33.63 | 19.2 |
| 1+2: CSM + Shadow Cache | 4.494 | 42.179 | 43.000 | 0.33 | -- | -- | -- | -- | -- | 34.22 | -- | 34.48 | 23.6 |
| 1-3: + HDR + Prepass Split | 3.836 | 17.189 | 18.566 | 0.39 | 6.01 | -- | -- | -- | -- | 2.34 | 3.00 | 9.56 | 56.6 |
| 1-5: + GTAO/Bent + Contact | 3.849 | 18.738 | 20.636 | 0.37 | 5.78 | -- | 1.35 | 0.19 | -- | 7.35 | 8.02 | 10.99 | 51.7 |
| 1-6: All enabled stages | 3.591 | 18.437 | 19.875 | 0.38 | 5.82 | -- | 1.35 | 0.19 | -- | 7.36 | 8.02 | 10.97 | 52.9 |
| Sunset: + Haze + Shafts | 4.673 | 24.198 | 25.623 | 0.37 | 5.73 | -- | 2.45 | 0.28 | 2.70 | 11.21 | 11.88 | 14.80 | 40.8 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 143792 | 4.546 | 24.161 | 25.207 | 0.33 | 6.79 | -- | 1.51 | 12.24 | 15.68 | 40.6 | -- |
| ab: no retained table | 7792480 | 8.562 | 27.154 | 29.217 | 0.37 | 6.93 | -- | 1.51 | 12.23 | 15.69 | 36.2 | -- |
| ab: 512 mesh edits/frame | 302128 | 6.312 | 25.742 | 27.490 | 0.33 | 6.76 | -- | 1.51 | 12.18 | 15.60 | 38.3 | -- |
| ab: clusters | 143792 | 4.663 | 24.175 | 24.513 | 0.33 | 6.35 | 0.10 | 2.33 | 11.93 | 15.18 | 40.6 | -- |
| ab: clusters + occlusion | 143792 | 4.525 | 24.130 | 25.733 | 0.36 | 5.72 | 0.30 | 2.25 | 7.80 | 14.67 | 40.9 | 4239/15703 |

### Garden CPU & SIMD Micro-benchmarks (97406 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.195 ms | 0.089 ms | 2.20x |
| `simd::cull_boxes_slabs` (4x) | 0.995 ms | 0.185 ms | 5.38x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.891 ms | 0.032 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.718 ms | 0.759 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 5.70 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 1105.5 | 2.78x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 3069.5 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 3209.6 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 53575.4 | Naga IR + binding/layout check |

| Pipeline (97406 meshes, 12825 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19619 | 10.028 | 96.395 | 96.658 | 6.77 | 10.3 |
| shader: runtime GLSL #450 | 3069.5 | 16550 | 9.984 | 96.359 | 96.996 | 6.56 | 10.3 |
| shader: runtime TSL NodeMaterial | 1105.5 | 7820 | 9.630 | 95.220 | 95.705 | 6.75 | 10.5 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 42.34 dB**, mean channel diff **0.8551 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1903 ms** (8154 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.650 | 18.246 | 21.548 | 3.06 | 6.06 | -- | 8.71 | 15.21 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.640 | 18.006 | 21.071 | 3.04 | 6.07 | -- | 8.71 | 15.22 |
| clusters | 4500000 | 0/35157 | 0 | -- | 0.869 | 11.599 | 13.009 | 0.16 | 1.47 | 0.18 | 7.30 | 7.92 |
| clusters + occlusion | 4500000 | 0/35157 | 0 | 608/2544 (e1708 l35) | 0.831 | 12.251 | 13.024 | 0.18 | 1.32 | 0.27 | 6.21 | 7.99 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.225 | 0.143 | 1.57x | 0.052 |
| 62500 | 0.167 | 0.143 | 1.17x | 0.063 |
| 140625 | 0.224 | 0.177 | 1.27x | 0.076 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 2.52 | 11.37 | 89.1 | -- | -- | 6.25 | 7.80 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 2.53 | 12.54 | 79.6 | -- | -- | 7.42 | 8.89 | 0 | 0 |
| 2: DualHeight + Mie23 | 1.91 | 12.08 | 82.3 | -- | -- | 7.66 | 9.12 | 0 | 0 |
| 3: Analytic Local Fog | 2.57 | 13.14 | 77.1 | -- | -- | 8.04 | 9.50 | 6 | 0 |
| 4: CSM God-Rays + JBU | 2.61 | 18.00 | 55.8 | 3.92 | -- | 13.12 | 14.56 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 2.63 | 13.66 | 72.7 | -- | 0.44 | 7.63 | 9.56 | 6 | 230400 |
| 6: All 5 Combined | 3.14 | 13.56 | 74.9 | 0.12 | 0.44 | 7.83 | 9.29 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 7.017 | 2.062 | 3.40x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 55.751 | 32.125 | 1.74x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.113 | 0.064 | 1.76x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.606 | 0.455 | 3.53x |
