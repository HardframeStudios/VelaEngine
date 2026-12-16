# Vela Benchmark Results (2026-12-16 · `415c8e0`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `415c8e0` (`415c8e092d7b6dda0e6882efadce246fc4aa1ed5044bb87e06622025a3d95224`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.910 | 33.141 | 40.175 | -- | -- | -- | -- | -- | -- | 27.50 | -- | 26.81 | 31.1 |
| 1: CSM Uncached | 4.344 | 72.892 | 81.509 | 37.07 | -- | -- | -- | -- | -- | 45.13 | -- | 83.23 | 13.6 |
| 1+2: CSM + Shadow Cache | 1.192 | 72.794 | 78.470 | 10.99 | -- | -- | -- | -- | -- | 61.87 | -- | 73.85 | 13.7 |
| 1-3: + HDR + Prepass Split | 1.207 | 28.094 | 33.943 | 20.93 | 11.13 | -- | -- | -- | -- | 6.09 | 7.75 | 43.21 | 35.4 |
| 1-5: + GTAO/Bent + Contact | 1.229 | 29.456 | 48.293 | 18.19 | 10.37 | -- | 3.01 | 1.33 | -- | 13.26 | 12.75 | 56.95 | 33.0 |
| 1-6: + F+ Lights | 1.280 | 24.461 | 49.189 | 16.36 | 8.52 | 0.06 | 2.97 | 1.46 | -- | 10.39 | 7.15 | 44.04 | 34.3 |
| Sunset: + Haze + Shafts | 1.266 | 27.499 | 44.596 | 15.80 | 8.31 | 0.05 | 4.39 | 1.10 | 3.11 | 9.46 | 10.20 | 50.07 | 32.2 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 1.080 | 31.122 | 33.884 | 18.55 | 12.43 | -- | 2.95 | 14.10 | 58.89 | 32.8 | -- |
| ab: no retained table | 7629840 | 2.555 | 33.054 | 42.432 | 18.66 | 12.71 | -- | 2.85 | 14.77 | 60.93 | 29.7 | -- |
| ab: 512 mesh edits/frame | 263664 | 1.273 | 29.390 | 40.275 | 18.66 | 11.33 | -- | 2.74 | 13.64 | 59.51 | 32.8 | -- |
| ab: clusters | 102832 | 1.161 | 29.618 | 38.652 | 19.10 | 11.02 | 0.40 | 2.83 | 13.93 | 62.30 | 32.8 | -- |
| ab: clusters + occlusion | 102832 | 1.234 | 32.159 | 37.192 | 18.76 | 9.51 | 1.21 | 3.62 | 9.53 | 52.17 | 33.0 | 18644/33749 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.358 ms | 0.172 ms | 2.07x |
| `simd::cull_boxes_slabs` (4x) | 0.685 ms | 0.198 ms | 3.46x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.282 ms | 0.022 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.845 ms | 0.844 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.08 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 521.7 | 3.27x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1707.5 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1627.1 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 31350.6 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 2.155 | 122.886 | 134.413 | 24.20 | 8.1 |
| shader: runtime GLSL #450 | 1707.5 | 16550 | 9.178 | 126.357 | 137.111 | 24.38 | 7.8 |
| shader: runtime TSL NodeMaterial | 521.7 | 6387 | 9.214 | 126.617 | 129.113 | 22.31 | 7.9 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.051 | 8.163 | 10.173 | 2.28 | 2.83 | -- | 2.16 | 8.22 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.057 | 10.598 | 16.112 | 3.55 | 3.97 | -- | 2.99 | 11.85 |
| clusters | 0 | 0/35157 | 0 | -- | 0.081 | 5.943 | 9.021 | 0.42 | 0.47 | 0.25 | 3.42 | 5.24 |
| clusters + occlusion | 0 | 0/35157 | 0 | 333/1965 (e1462 l26) | 0.081 | 4.404 | 7.089 | 0.20 | 0.25 | 0.26 | 2.71 | 2.73 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.044 | 0.041 | 1.06x | 0.062 |
| 62500 | 0.078 | 0.082 | 0.94x | 0.118 |
| 140625 | 0.163 | 0.204 | 0.80x | 0.084 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.27 | 3.92 | 238.7 | -- | -- | 2.40 | 2.48 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.24 | 3.95 | 234.9 | -- | -- | 2.69 | 2.08 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.28 | 4.74 | 199.4 | -- | -- | 3.25 | 2.81 | 0 | 0 |
| 3: Analytic Local Fog | 0.24 | 4.64 | 202.7 | -- | -- | 3.28 | 2.51 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.31 | 8.96 | 109.7 | 3.71 | -- | 6.72 | 10.94 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.36 | 5.59 | 172.0 | -- | 1.00 | 4.14 | 4.00 | 6 | 230400 |
| 6: All 5 Combined | 0.39 | 5.83 | 160.1 | 0.48 | 0.68 | 4.37 | 3.90 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 5.056 | 2.435 | 2.08x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 47.859 | 32.344 | 1.48x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.099 | 0.055 | 1.81x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.643 | 1.925 | 0.85x |
