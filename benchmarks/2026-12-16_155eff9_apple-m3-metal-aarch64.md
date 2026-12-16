# Vela Benchmark Results (2026-12-16 · `155eff9`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `155eff9` (`155eff97208146b655253c40e9379783c72c6c5ff736a556d99475b46a3f2816`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.572 | 19.516 | 20.838 | -- | -- | -- | -- | -- | -- | 16.64 | -- | 16.61 | 51.5 |
| 1: CSM Uncached | 3.189 | 32.921 | 35.289 | 10.61 | -- | -- | -- | -- | -- | 21.08 | -- | 32.37 | 30.2 |
| 1+2: CSM + Shadow Cache | 0.760 | 29.079 | 30.879 | 3.08 | -- | -- | -- | -- | -- | 24.15 | -- | 27.70 | 34.3 |
| 1-3: + HDR + Prepass Split | 0.677 | 10.214 | 11.088 | 6.25 | 4.63 | -- | -- | -- | -- | 1.37 | 1.48 | 14.07 | 99.3 |
| 1-5: + GTAO/Bent + Contact | 0.664 | 11.660 | 12.772 | 6.59 | 4.94 | -- | 1.25 | 0.73 | -- | 5.32 | 6.06 | 22.76 | 86.1 |
| 1-6: + F+ Lights | 0.671 | 11.616 | 12.700 | 6.56 | 4.96 | -- | 1.25 | 0.73 | -- | 5.18 | 5.70 | 23.34 | 86.1 |
| Sunset: + Haze + Shafts | 0.670 | 13.195 | 14.176 | 6.55 | 4.73 | -- | 2.21 | 0.88 | 1.37 | 6.66 | 6.63 | 27.38 | 75.5 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.608 | 15.007 | 16.277 | 7.86 | 7.28 | -- | 1.78 | 7.21 | 28.11 | 66.5 | -- |
| ab: no retained table | 7629840 | 1.888 | 14.260 | 15.300 | -- | 6.81 | -- | 1.35 | 6.83 | 18.85 | 70.0 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.811 | 15.183 | 16.137 | 8.18 | 7.21 | -- | 1.74 | 7.21 | 27.79 | 66.2 | -- |
| ab: clusters | 102832 | 0.652 | 14.904 | 15.888 | 8.27 | 6.80 | 0.23 | 1.73 | 7.31 | 27.78 | 67.4 | -- |
| ab: clusters + occlusion | 102832 | 0.680 | 13.265 | 14.180 | 6.64 | 4.88 | 0.42 | 1.45 | 4.43 | 23.36 | 75.2 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.185 ms | 0.082 ms | 2.27x |
| `simd::cull_boxes_slabs` (4x) | 0.568 ms | 0.166 ms | 3.41x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.529 ms | 0.019 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.390 ms | 0.409 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.53 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 434.2 | 3.26x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1414.0 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1354.0 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 27200.2 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.436 | 106.450 | 108.562 | 21.11 | 9.4 |
| shader: runtime GLSL #450 | 1414.0 | 16550 | 1.476 | 106.088 | 109.323 | 21.83 | 9.4 |
| shader: runtime TSL NodeMaterial | 434.2 | 6387 | 1.426 | 105.848 | 109.060 | 21.16 | 9.4 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **2086 ms** (7902 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.048 | 7.844 | 9.804 | 2.13 | 2.67 | -- | 2.17 | 8.26 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.049 | 7.905 | 9.682 | 2.13 | 2.66 | -- | 0.54 | 7.78 |
| clusters | 0 | 0/35157 | 0 | -- | 0.064 | 2.528 | 3.932 | 0.11 | 0.22 | 0.09 | 1.81 | 2.06 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.062 | 2.451 | 4.053 | 0.11 | 0.17 | 0.16 | 1.44 | 1.84 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.037 | 0.037 | 1.02x | 0.033 |
| 62500 | 0.065 | 0.062 | 1.05x | 0.061 |
| 140625 | 0.142 | 0.140 | 1.02x | 0.051 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.21 | 2.66 | 339.5 | -- | -- | 1.45 | 2.00 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 2.52 | 359.4 | -- | -- | 1.45 | 1.58 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 2.79 | 352.1 | -- | -- | 1.60 | 1.64 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 2.79 | 326.8 | -- | -- | 1.79 | 1.60 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.22 | 4.68 | 201.3 | 2.04 | -- | 3.35 | 5.00 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.21 | 2.77 | 315.0 | -- | 0.74 | 2.00 | 2.25 | 6 | 230400 |
| 6: All 5 Combined | 0.22 | 2.92 | 306.2 | 0.07 | 0.74 | 1.75 | 2.34 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.840 | 1.091 | 2.60x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.207 | 27.127 | 1.56x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.084 | 0.045 | 1.87x |
| Froxel `phi1(-u)` Integration (80x45x64) | 2.592 | 1.606 | 1.61x |
