# Vela Benchmark Results (2026-12-16 · `2f81e5f`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `2f81e5f` (`2f81e5fe26c81b47a64d5b71718831c6e6e1ce4771cdb44c4251b8b95d8fd18b`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.578 | 19.944 | 21.678 | -- | -- | -- | -- | -- | -- | 17.07 | -- | 17.00 | 49.7 |
| 1: CSM Uncached | 3.378 | 41.656 | 70.748 | 13.97 | -- | -- | -- | -- | -- | 27.69 | -- | 40.99 | 21.1 |
| 1+2: CSM + Shadow Cache | 0.803 | 39.096 | 45.196 | 3.88 | -- | -- | -- | -- | -- | 33.03 | -- | 37.38 | 25.1 |
| 1-3: + HDR + Prepass Split | 0.714 | 11.870 | 16.783 | 8.02 | 6.10 | -- | -- | -- | -- | 1.60 | 1.96 | 17.97 | 79.3 |
| 1-5: + GTAO/Bent + Contact | 0.806 | 15.545 | 22.618 | 8.78 | 6.71 | -- | 2.11 | 1.03 | -- | 6.86 | 7.48 | 31.30 | 60.6 |
| 1-6: + F+ Lights | 0.811 | 15.836 | 26.120 | 10.25 | 8.13 | -- | 2.23 | 1.21 | -- | 6.78 | 6.34 | 32.79 | 56.1 |
| Sunset: + Haze + Shafts | 0.776 | 17.044 | 19.635 | 8.68 | 6.76 | -- | 3.00 | 1.22 | 1.85 | 8.63 | 9.73 | 35.49 | 58.3 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.709 | 20.845 | 27.567 | 14.20 | 10.14 | -- | 2.29 | 10.50 | 43.40 | 46.6 | -- |
| ab: no retained table | 7629840 | 2.497 | 17.722 | 28.128 | -- | 8.46 | -- | 1.82 | 8.17 | 23.43 | 51.5 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.950 | 18.398 | 23.054 | 12.36 | 8.29 | -- | 1.95 | 8.72 | 36.82 | 53.2 | -- |
| ab: clusters | 102832 | 0.811 | 22.661 | 28.427 | 14.82 | 10.29 | 0.37 | 2.38 | 11.81 | 48.11 | 44.1 | -- |
| ab: clusters + occlusion | 102832 | 0.810 | 18.055 | 25.229 | 8.99 | 7.16 | 0.58 | 2.27 | 6.34 | 32.05 | 53.1 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.293 ms | 0.118 ms | 2.48x |
| `simd::cull_boxes_slabs` (4x) | 0.804 ms | 0.240 ms | 3.35x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.619 ms | 0.030 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.565 ms | 0.586 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.19 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 620.3 | 2.88x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1785.1 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1711.6 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 30903.7 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.469 | 110.972 | 113.992 | 21.59 | 9.0 |
| shader: runtime GLSL #450 | 1785.1 | 16550 | 1.454 | 116.623 | 122.778 | 22.89 | 8.5 |
| shader: runtime TSL NodeMaterial | 620.3 | 6387 | 5.659 | 117.463 | 122.225 | 20.96 | 8.5 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.048 | 8.115 | 9.874 | 2.23 | 2.86 | -- | 1.93 | 8.38 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.052 | 9.031 | 11.304 | 2.69 | 3.18 | -- | 1.96 | 9.82 |
| clusters | 0 | 0/35157 | 0 | -- | 0.071 | 4.098 | 7.676 | 0.20 | 0.36 | 0.16 | 2.33 | 3.62 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.077 | 4.151 | 6.920 | 0.20 | 0.27 | 0.25 | 1.92 | 3.09 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.043 | 0.042 | 1.02x | 0.038 |
| 62500 | 0.080 | 0.078 | 1.03x | 0.070 |
| 140625 | 0.184 | 0.195 | 0.94x | 0.059 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.21 | 2.47 | 359.0 | -- | -- | 1.25 | 1.60 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.20 | 2.71 | 348.0 | -- | -- | 1.49 | 1.64 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 2.79 | 330.9 | -- | -- | 1.53 | 1.65 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 2.88 | 308.7 | -- | -- | 2.22 | 1.68 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.22 | 5.03 | 195.3 | 2.22 | -- | 4.02 | 5.36 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.21 | 2.98 | 300.7 | -- | 0.71 | 2.42 | 2.35 | 6 | 230400 |
| 6: All 5 Combined | 0.22 | 2.92 | 299.4 | 0.07 | 0.71 | 1.77 | 2.35 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.847 | 1.097 | 2.60x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.391 | 27.213 | 1.56x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.083 | 0.045 | 1.86x |
| Froxel `phi1(-u)` Integration (80x45x64) | 2.048 | 1.588 | 1.29x |
