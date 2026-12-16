# Vela Benchmark Results (2026-12-16 · `3ab28eb`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `3ab28eb` (`3ab28eb8cc6d329260979390884c89df84cc7d712df220b4a18b6b52b0633bd9`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Lit | Ton | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 2.716 | 23.393 | 25.416 | -- | -- | -- | -- | -- | 17.83 | -- | 18.16 | 42.6 |
| 1: CSM Uncached (4x2K) | 4.140 | 47.310 | 50.640 | 27.19 | -- | -- | -- | -- | 21.18 | -- | 48.91 | 20.0 |
| 1+2: CSM + Shadow Cache | 3.778 | 43.283 | 49.586 | 15.66 | -- | -- | -- | -- | 26.71 | -- | 42.35 | 22.1 |
| 1-3: + HDR + Prepass Split | 1.748 | 22.427 | 25.758 | 15.33 | 8.25 | -- | -- | -- | 1.52 | -- | 25.56 | 44.2 |
| 1-5: + GTAO/Bent + Contact | 1.733 | 21.203 | 22.672 | 14.74 | 7.30 | -- | 1.71 | 0.53 | 2.79 | -- | 27.07 | 47.0 |
| 1-6: FULL + F+ Lights | 1.842 | 21.881 | 23.554 | 14.85 | 7.91 | 1.17 | 1.60 | 0.25 | 3.00 | -- | 28.39 | 45.4 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 641776 | 2.643 | 25.706 | 29.109 | 19.20 | 12.77 | -- | 5.26 | 37.80 | 38.1 | -- |
| ab: no retained table | 7623280 | 3.177 | 26.292 | 29.386 | 18.77 | 12.68 | -- | 5.05 | 37.92 | 37.4 | -- |
| ab: 512 mesh edits/frame | 758288 | 2.055 | 24.873 | 26.539 | 18.57 | 12.45 | -- | 4.71 | 37.55 | 39.6 | -- |
| ab: clusters | 641776 | 1.824 | 24.342 | 26.158 | 14.50 | 10.96 | 0.40 | 7.41 | 31.37 | 40.7 | -- |
| ab: clusters + occlusion | 641776 | 1.724 | 21.800 | 24.111 | 15.66 | 7.97 | 0.68 | 2.32 | 28.05 | 45.2 | 21860/38592 |

### Garden CPU & SIMD Micro-benchmarks (95291 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.265 ms | 0.142 ms | 1.86x |
| `simd::cull_boxes_slabs` (4x) | 0.574 ms | 0.169 ms | 3.40x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.285 ms | 0.091 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.896 ms | 0.898 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.50 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 433.4 | 2.41x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1046.1 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 928.3 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 24687.6 | Naga IR + binding/layout check |

| Pipeline (95291 meshes, 28749 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 14865 | 2.660 | 73.002 | 87.357 | 19.83 | 12.9 |
| shader: runtime GLSL #450 | 1046.1 | 16547 | 2.534 | 73.277 | 75.975 | 16.99 | 13.6 |
| shader: runtime TSL NodeMaterial | 433.4 | 6377 | 2.095 | 70.490 | 71.170 | 17.81 | 14.1 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.068 | 6.095 | 9.016 | 2.00 | 2.56 | -- | 1.92 | 5.93 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.062 | 6.057 | 8.576 | 1.91 | 2.49 | -- | 2.00 | 5.61 |
| clusters | 0 | 0/41686 | 0 | -- | 0.084 | 2.826 | 4.744 | 0.29 | 0.20 | 0.11 | 1.32 | 1.87 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.087 | 3.168 | 4.652 | 0.31 | 0.16 | 0.20 | 1.28 | 1.75 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.045 | 0.043 | 1.05x | 0.063 |
| 62500 | 0.064 | 0.063 | 1.00x | 0.093 |
| 140625 | 0.143 | 0.142 | 1.01x | 0.070 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.22 | 2.98 | 312.0 | -- | -- | 1.80 | 2.15 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.21 | 2.74 | 338.1 | -- | -- | 1.47 | 2.03 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.21 | 2.70 | 333.1 | -- | -- | 1.82 | 2.07 | 0 | 0 |
| 3: Analytic Local Fog | 0.23 | 2.83 | 319.5 | -- | -- | 1.95 | 2.03 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.26 | 3.84 | 239.4 | 0.46 | -- | 3.05 | 2.72 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.27 | 2.99 | 299.4 | -- | 0.18 | 2.42 | 2.14 | 6 | 230400 |
| 6: All 5 Combined | 0.29 | 3.91 | 230.6 | 0.55 | 0.37 | 2.81 | 3.11 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 4.003 | 1.795 | 2.23x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 20.578 | 11.657 | 1.77x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.083 | 0.044 | 1.90x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.343 | 1.555 | 0.86x |
