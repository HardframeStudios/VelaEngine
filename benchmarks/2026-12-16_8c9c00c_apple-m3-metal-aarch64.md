# Vela Benchmark Results (2026-12-16 · `8c9c00c`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `8c9c00c` (`8c9c00cfd3f42725393b3119baa285a255316b0a4e8fceece1ad69e58a62ec63`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.855 | 19.835 | 21.297 | -- | -- | -- | -- | -- | -- | 16.64 | -- | 16.31 | 50.4 |
| 1: CSM Uncached | 3.857 | 40.587 | 42.872 | 25.48 | -- | -- | -- | -- | -- | 21.66 | -- | 47.67 | 24.6 |
| 1+2: CSM + Shadow Cache | 1.072 | 34.094 | 36.984 | 7.96 | -- | -- | -- | -- | -- | 27.27 | -- | 35.98 | 29.0 |
| 1-3: + HDR + Prepass Split | 1.005 | 13.356 | 14.957 | 11.10 | 5.23 | -- | -- | -- | -- | 1.75 | 2.01 | 20.78 | 74.1 |
| 1-5: + GTAO/Bent + Contact | 0.954 | 15.078 | 16.316 | 12.04 | 5.37 | -- | 1.91 | 0.82 | -- | 5.60 | 5.42 | 30.36 | 66.2 |
| 1-6: + F+ Lights | 0.989 | 15.218 | 16.142 | 11.99 | 5.31 | 0.03 | 1.54 | 0.80 | -- | 5.59 | 3.12 | 30.59 | 65.8 |
| Sunset: + Haze + Shafts | 1.101 | 16.472 | 17.526 | 9.65 | 4.79 | 0.04 | 1.31 | 0.72 | 1.87 | 4.66 | 5.00 | 26.86 | 60.0 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.966 | 18.338 | 19.349 | 13.07 | 7.15 | -- | 1.99 | 7.75 | 36.59 | 54.3 | -- |
| ab: no retained table | 7629840 | 2.163 | 19.633 | 21.054 | 13.50 | 7.17 | -- | 1.94 | 7.64 | 36.12 | 50.5 | -- |
| ab: 512 mesh edits/frame | 263664 | 1.137 | 18.825 | 20.682 | 13.84 | 7.41 | -- | 1.94 | 7.85 | 37.09 | 52.7 | -- |
| ab: clusters | 102832 | 0.991 | 20.005 | 22.239 | 14.83 | 7.51 | 0.27 | 2.05 | 8.40 | 40.88 | 49.8 | -- |
| ab: clusters + occlusion | 102832 | 1.033 | 18.802 | 20.494 | 13.01 | 6.13 | 0.49 | 2.65 | 4.78 | 32.42 | 52.9 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.305 ms | 0.165 ms | 1.85x |
| `simd::cull_boxes_slabs` (4x) | 0.654 ms | 0.192 ms | 3.41x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.273 ms | 0.019 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.805 ms | 0.798 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.01 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 501.6 | 3.27x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1642.5 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1570.8 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 29639.2 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 7.850 | 115.560 | 118.294 | 22.84 | 8.7 |
| shader: runtime GLSL #450 | 1642.5 | 16550 | 7.988 | 115.398 | 118.480 | 22.17 | 8.6 |
| shader: runtime TSL NodeMaterial | 501.6 | 6387 | 2.631 | 110.650 | 120.780 | 23.01 | 8.9 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.052 | 8.909 | 11.755 | 2.46 | 3.23 | -- | 2.40 | 9.56 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.068 | 17.377 | 24.479 | 6.10 | 7.58 | -- | 6.39 | 20.18 |
| clusters | 0 | 0/35157 | 0 | -- | 0.079 | 4.757 | 8.130 | 0.24 | 0.40 | 0.18 | 3.36 | 3.97 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.088 | 4.394 | 7.054 | 0.20 | 0.27 | 0.27 | 1.86 | 2.94 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.046 | 0.045 | 1.02x | 0.068 |
| 62500 | 0.084 | 0.084 | 1.00x | 0.134 |
| 140625 | 0.211 | 0.180 | 1.17x | 0.088 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.27 | 3.78 | 244.5 | -- | -- | 3.00 | 2.69 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.23 | 3.72 | 253.6 | -- | -- | 2.57 | 2.20 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.23 | 3.71 | 239.6 | -- | -- | 2.16 | 2.14 | 0 | 0 |
| 3: Analytic Local Fog | 0.26 | 4.14 | 218.0 | -- | -- | 3.02 | 2.95 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.29 | 11.20 | 95.3 | 4.81 | -- | 9.89 | 14.77 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.32 | 5.60 | 164.9 | -- | 1.21 | 4.38 | 5.34 | 6 | 230400 |
| 6: All 5 Combined | 0.36 | 6.12 | 151.5 | 0.55 | 0.80 | 5.39 | 6.04 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 4.618 | 2.043 | 2.26x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 48.711 | 32.566 | 1.50x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.096 | 0.052 | 1.85x |
| Froxel `phi1(-u)` Integration (80x45x64) | 2.453 | 1.906 | 1.29x |
