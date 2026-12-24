# Vela Benchmark Results (2026-12-24 · `4cbb206`)

| Field | Value |
| --- | --- |
| Date | `2026-12-24` |
| Commit | `4cbb206` (`4cbb2063f089b8210b4e25483c3426a0f6f7e07304a8a0d64323071fd17a3469`) |
| GPU / Backend | Apple M1 (Metal) |
| CPU / OS | Apple M1 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 3.673 | 27.180 | 27.596 | -- | -- | -- | -- | -- | -- | 20.81 | -- | 20.89 | 36.3 |
| 1: CSM Uncached | 14.396 | 51.254 | 53.225 | 4.08 | -- | -- | -- | -- | -- | 31.18 | -- | 33.24 | 19.3 |
| 1+2: CSM + Shadow Cache | 4.569 | 41.973 | 42.629 | 0.33 | -- | -- | -- | -- | -- | 33.83 | -- | 34.13 | 23.6 |
| 1-3: + HDR + Prepass Split | 3.821 | 17.341 | 18.559 | 0.39 | 6.14 | -- | -- | -- | -- | 2.27 | 2.94 | 9.64 | 56.4 |
| 1-5: + GTAO/Bent + Contact | 3.812 | 18.584 | 19.191 | 0.37 | 5.76 | -- | 1.35 | 0.19 | -- | 7.30 | 7.97 | 10.90 | 52.7 |
| 1-6: All enabled stages | 3.833 | 18.618 | 19.790 | 0.37 | 5.76 | -- | 1.35 | 0.19 | -- | 7.32 | 7.98 | 10.90 | 52.6 |
| Sunset: + Haze + Shafts | 4.946 | 24.398 | 26.296 | 0.36 | 5.77 | -- | 2.46 | 0.30 | 2.69 | 11.12 | 11.80 | 14.74 | 41.1 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 143792 | 4.570 | 24.139 | 25.541 | 0.33 | 6.80 | -- | 1.53 | 12.33 | 15.73 | 41.1 | -- |
| ab: no retained table | 7792480 | 8.914 | 27.507 | 29.415 | 0.37 | 6.89 | -- | 1.52 | 12.23 | 15.65 | 36.0 | -- |
| ab: 512 mesh edits/frame | 302128 | 6.876 | 26.414 | 27.269 | 0.33 | 6.81 | -- | 1.52 | 12.20 | 15.63 | 37.7 | -- |
| ab: clusters | 143792 | 4.698 | 24.056 | 24.309 | 0.34 | 6.38 | 0.10 | 2.34 | 11.93 | 15.20 | 40.8 | -- |
| ab: clusters + occlusion | 143792 | 5.104 | 24.561 | 25.443 | 0.36 | 5.80 | 0.31 | 2.25 | 7.78 | 14.69 | 40.6 | 4239/15703 |

### Garden CPU & SIMD Micro-benchmarks (97406 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.195 ms | 0.089 ms | 2.20x |
| `simd::cull_boxes_slabs` (4x) | 0.995 ms | 0.185 ms | 5.38x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.866 ms | 0.032 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.713 ms | 0.750 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 5.76 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 1207.1 | 2.77x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 3339.4 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 3219.0 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 53531.8 | Naga IR + binding/layout check |

| Pipeline (97406 meshes, 12825 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19619 | 10.021 | 96.760 | 97.147 | 6.87 | 10.3 |
| shader: runtime GLSL #450 | 3339.4 | 16550 | 9.996 | 96.875 | 97.407 | 6.67 | 10.3 |
| shader: runtime TSL NodeMaterial | 1207.1 | 7820 | 9.984 | 97.262 | 97.656 | 7.13 | 10.2 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 42.34 dB**, mean channel diff **0.8551 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1900 ms** (8154 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.655 | 18.288 | 22.149 | 3.09 | 6.09 | -- | 8.64 | 15.21 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.708 | 18.625 | 22.179 | 3.05 | 6.03 | -- | 8.65 | 15.43 |
| clusters | 4500000 | 0/35157 | 0 | -- | 0.864 | 11.788 | 13.309 | 0.16 | 1.49 | 0.18 | 7.39 | 8.12 |
| clusters + occlusion | 4500000 | 0/35157 | 0 | 608/2544 (e1708 l35) | 0.858 | 12.202 | 13.225 | 0.17 | 1.33 | 0.26 | 6.05 | 7.79 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.248 | 0.177 | 1.40x | 0.054 |
| 62500 | 0.168 | 0.126 | 1.33x | 0.062 |
| 140625 | 0.221 | 0.188 | 1.18x | 0.076 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 2.28 | 10.96 | 92.6 | -- | -- | 6.14 | 7.65 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 2.63 | 12.52 | 80.7 | -- | -- | 7.35 | 8.82 | 0 | 0 |
| 2: DualHeight + Mie23 | 2.45 | 12.73 | 78.4 | -- | -- | 7.69 | 9.17 | 0 | 0 |
| 3: Analytic Local Fog | 2.55 | 13.19 | 75.2 | -- | -- | 8.07 | 9.55 | 6 | 0 |
| 4: CSM God-Rays + JBU | 2.61 | 17.27 | 57.8 | 3.94 | -- | 12.09 | 13.57 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 2.75 | 13.01 | 76.9 | -- | 0.46 | 7.67 | 9.15 | 6 | 230400 |
| 6: All 5 Combined | 2.92 | 13.42 | 74.0 | 0.12 | 0.46 | 7.89 | 9.37 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 7.664 | 2.288 | 3.35x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 59.557 | 33.568 | 1.77x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.113 | 0.065 | 1.75x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.627 | 0.460 | 3.53x |
