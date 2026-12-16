# Vela Benchmark Results (2026-12-16 · `c3e246f`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `c3e246f` (`c3e246ff86fc472a42efbf3fe9616b828f7c4860f4b6863c9ede012214530617`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.641 | 21.665 | 23.906 | -- | -- | -- | -- | -- | -- | 18.50 | -- | 18.35 | 46.0 |
| 1: CSM Uncached | 2.927 | 38.788 | 40.918 | 24.44 | -- | -- | -- | -- | -- | 22.17 | -- | 47.27 | 25.7 |
| 1+2: CSM + Shadow Cache | 0.841 | 31.068 | 32.891 | 5.22 | -- | -- | -- | -- | -- | 24.60 | -- | 30.38 | 32.3 |
| 1-3: + HDR + Prepass Split | 1.047 | 12.577 | 14.721 | 7.93 | 5.15 | -- | -- | -- | -- | 1.30 | 1.40 | 16.00 | 79.2 |
| 1-5: + GTAO/Bent + Contact | 0.834 | 13.288 | 14.830 | 8.02 | 5.29 | -- | 1.84 | 0.72 | -- | 5.54 | 5.43 | 25.88 | 74.1 |
| 1-6: + F+ Lights | 0.818 | 13.167 | 14.762 | 7.99 | 5.15 | -- | 1.51 | 0.70 | -- | 5.42 | 5.52 | 26.18 | 74.2 |
| Sunset: + Haze + Shafts | 0.817 | 15.183 | 16.284 | 8.03 | 5.23 | -- | 2.57 | 0.70 | 1.51 | 4.44 | 3.81 | 28.04 | 66.1 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.682 | 16.634 | 17.611 | 10.89 | 8.41 | -- | 1.71 | 6.65 | 31.31 | 60.1 | -- |
| ab: no retained table | 7629840 | 1.975 | 14.617 | 15.758 | -- | 6.67 | -- | 1.66 | 6.91 | 19.25 | 68.3 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.901 | 16.474 | 17.548 | 9.29 | 6.95 | -- | 1.90 | 7.44 | 29.68 | 60.0 | -- |
| ab: clusters | 102832 | 0.709 | 16.675 | 17.438 | 9.98 | 7.82 | 0.24 | 1.72 | 7.01 | 31.67 | 60.0 | -- |
| ab: clusters + occlusion | 102832 | 0.768 | 14.942 | 15.953 | 8.88 | 5.32 | 0.44 | 1.51 | 3.99 | 24.83 | 66.9 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.267 ms | 0.142 ms | 1.88x |
| `simd::cull_boxes_slabs` (4x) | 0.571 ms | 0.167 ms | 3.41x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.591 ms | 0.019 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.448 ms | 0.467 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.92 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 436.5 | 3.27x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1426.9 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1364.9 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 27466.1 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 7.782 | 115.441 | 118.395 | 22.02 | 8.7 |
| shader: runtime GLSL #450 | 1426.9 | 16550 | 6.679 | 112.647 | 119.303 | 20.40 | 8.8 |
| shader: runtime TSL NodeMaterial | 436.5 | 6387 | 6.557 | 113.473 | 117.208 | 21.66 | 8.8 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.049 | 7.796 | 9.687 | 2.19 | 2.65 | -- | 1.67 | 8.00 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.052 | 7.856 | 9.700 | 2.13 | 2.66 | -- | 2.06 | 7.85 |
| clusters | 0 | 0/35157 | 0 | -- | 0.064 | 2.757 | 4.326 | 0.12 | 0.22 | 0.10 | 1.32 | 1.86 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.067 | 2.959 | 4.431 | 0.12 | 0.18 | 0.17 | 1.22 | 1.58 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.037 | 0.036 | 1.03x | 0.054 |
| 62500 | 0.064 | 0.064 | 0.99x | 0.093 |
| 140625 | 0.147 | 0.145 | 1.02x | 0.069 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.24 | 2.94 | 312.9 | -- | -- | 1.34 | 2.00 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.23 | 2.72 | 331.7 | -- | -- | 1.52 | 1.51 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.22 | 2.77 | 315.2 | -- | -- | 1.92 | 1.49 | 0 | 0 |
| 3: Analytic Local Fog | 0.23 | 3.00 | 299.9 | -- | -- | 2.48 | 1.56 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.25 | 5.55 | 180.0 | 2.31 | -- | 5.15 | 4.88 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.27 | 3.01 | 299.8 | -- | 0.62 | 1.84 | 2.27 | 6 | 230400 |
| 6: All 5 Combined | 0.28 | 3.14 | 292.8 | 0.32 | 0.41 | 1.93 | 2.39 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 4.027 | 2.224 | 1.81x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.504 | 27.508 | 1.55x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.083 | 0.045 | 1.87x |
| Froxel `phi1(-u)` Integration (80x45x64) | 2.402 | 1.601 | 1.50x |
