# Vela Benchmark Results (2026-12-16 · `be1964d`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `be1964d` (`be1964d9fd4ba986469fb32eabbfed82cf76a40d3108b89ab8da6176da1665a6`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.612 | 19.248 | 20.694 | -- | -- | -- | -- | -- | -- | 16.45 | -- | 16.27 | 51.8 |
| 1: CSM Uncached | 3.201 | 32.921 | 34.898 | 11.32 | -- | -- | -- | -- | -- | 20.71 | -- | 32.11 | 30.2 |
| 1+2: CSM + Shadow Cache | 0.783 | 29.286 | 30.782 | 3.08 | -- | -- | -- | -- | -- | 23.64 | -- | 27.30 | 34.3 |
| 1-3: + HDR + Prepass Split | 0.698 | 10.235 | 10.865 | 6.24 | 4.64 | -- | -- | -- | -- | 1.36 | 1.41 | 13.52 | 99.7 |
| 1-5: + GTAO/Bent + Contact | 0.676 | 11.550 | 12.441 | 6.57 | 4.77 | -- | 1.26 | 0.71 | -- | 5.17 | 5.08 | 22.10 | 86.6 |
| 1-6: + F+ Lights | 0.677 | 11.636 | 12.514 | 6.78 | 4.80 | -- | 1.48 | 0.75 | -- | 5.27 | 5.48 | 23.49 | 85.4 |
| Sunset: + Haze + Shafts | 0.679 | 13.852 | 15.254 | 7.10 | 5.41 | -- | 2.61 | 0.86 | 1.63 | 7.20 | 7.14 | 29.59 | 71.5 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.732 | 24.457 | 31.806 | 14.59 | 12.39 | -- | 2.65 | 12.23 | 48.75 | 41.3 | -- |
| ab: no retained table | 7629840 | 2.076 | 16.994 | 20.308 | -- | 8.27 | -- | 1.80 | 7.68 | 21.52 | 57.8 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.948 | 19.909 | 29.527 | 12.78 | 9.13 | -- | 2.14 | 9.35 | 43.80 | 47.8 | -- |
| ab: clusters | 102832 | 0.778 | 21.978 | 27.292 | 15.45 | 10.51 | 0.34 | 2.56 | 11.32 | 46.98 | 44.5 | -- |
| ab: clusters + occlusion | 102832 | 0.886 | 18.159 | 23.881 | 8.29 | 6.88 | 0.53 | 2.41 | 6.58 | 29.63 | 52.4 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.324 ms | 0.110 ms | 2.94x |
| `simd::cull_boxes_slabs` (4x) | 0.879 ms | 0.212 ms | 4.14x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.647 ms | 0.032 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.595 ms | 0.619 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.36 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 633.5 | 3.03x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1917.1 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1915.8 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 32663.5 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.488 | 131.552 | 147.734 | 25.84 | 7.7 |
| shader: runtime GLSL #450 | 1917.1 | 16550 | 1.460 | 134.087 | 138.929 | 27.59 | 7.4 |
| shader: runtime TSL NodeMaterial | 633.5 | 6387 | 1.593 | 136.417 | 171.685 | 28.11 | 7.0 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **3367 ms** (7902 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.050 | 8.247 | 10.074 | 2.34 | 2.94 | -- | 2.17 | 8.18 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.058 | 11.080 | 17.231 | 3.63 | 4.09 | -- | 3.14 | 11.81 |
| clusters | 0 | 0/35157 | 0 | -- | 0.080 | 5.065 | 9.745 | 0.38 | 0.43 | 0.19 | 4.00 | 4.88 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.081 | 4.548 | 7.956 | 0.24 | 0.32 | 0.29 | 3.28 | 3.74 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.046 | 0.045 | 1.02x | 0.039 |
| 62500 | 0.079 | 0.085 | 0.93x | 0.077 |
| 140625 | 0.200 | 0.180 | 1.11x | 0.064 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.21 | 2.47 | 359.2 | -- | -- | 1.74 | 1.61 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 2.62 | 332.3 | -- | -- | 1.73 | 1.71 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 2.75 | 310.8 | -- | -- | 1.95 | 1.63 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 3.03 | 299.9 | -- | -- | 1.81 | 1.85 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.22 | 5.94 | 165.5 | 2.67 | -- | 4.18 | 6.87 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.22 | 3.30 | 272.9 | -- | 0.85 | 2.50 | 2.90 | 6 | 230400 |
| 6: All 5 Combined | 0.24 | 3.66 | 248.3 | 0.08 | 0.84 | 2.52 | 3.39 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.850 | 1.095 | 2.60x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 44.104 | 28.875 | 1.53x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.092 | 0.050 | 1.85x |
| Froxel `phi1(-u)` Integration (80x45x64) | 2.376 | 1.609 | 1.48x |
