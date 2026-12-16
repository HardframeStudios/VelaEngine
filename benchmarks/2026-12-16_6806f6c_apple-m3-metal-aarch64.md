# Vela Benchmark Results (2026-12-16 · `6806f6c`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `6806f6c` (`6806f6c6e239c67c2bb0c7626d70c564ec1fcec0d99304227b12a1a32856b552`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.572 | 19.421 | 20.359 | -- | -- | -- | -- | -- | -- | 16.65 | -- | 16.49 | 51.6 |
| 1: CSM Uncached | 3.147 | 33.289 | 35.165 | 10.63 | -- | -- | -- | -- | -- | 21.01 | -- | 32.56 | 30.0 |
| 1+2: CSM + Shadow Cache | 0.772 | 29.190 | 30.808 | 3.07 | -- | -- | -- | -- | -- | 24.37 | -- | 28.02 | 34.2 |
| 1-3: + HDR + Prepass Split | 0.683 | 10.224 | 10.997 | 6.35 | 4.64 | -- | -- | -- | -- | 1.39 | 1.49 | 14.50 | 99.4 |
| 1-5: + GTAO/Bent + Contact | 0.675 | 11.741 | 12.718 | 6.50 | 5.25 | -- | 1.25 | 0.71 | -- | 5.38 | 5.85 | 23.14 | 85.5 |
| 1-6: + F+ Lights | 0.673 | 11.803 | 12.695 | 6.52 | 5.23 | -- | 1.25 | 0.73 | -- | 5.33 | 5.96 | 23.23 | 84.9 |
| Sunset: + Haze + Shafts | 0.666 | 13.232 | 14.295 | 6.71 | 4.72 | -- | 2.14 | 0.91 | 1.37 | 6.71 | 6.75 | 27.80 | 75.1 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.653 | 15.326 | 16.600 | 8.10 | 7.39 | -- | 1.75 | 7.19 | 30.25 | 65.0 | -- |
| ab: no retained table | 7629840 | 2.875 | 16.205 | 17.331 | -- | 7.31 | -- | 1.54 | 6.64 | 18.76 | 61.7 | -- |
| ab: 512 mesh edits/frame | 263664 | 0.807 | 15.200 | 16.184 | 8.30 | 7.01 | -- | 1.70 | 7.19 | 28.35 | 66.2 | -- |
| ab: clusters | 102832 | 0.659 | 15.016 | 16.201 | 8.38 | 6.90 | 0.23 | 1.71 | 7.32 | 28.73 | 66.9 | -- |
| ab: clusters + occlusion | 102832 | 0.667 | 13.375 | 14.230 | 6.62 | 4.88 | 0.42 | 1.57 | 4.43 | 23.79 | 74.7 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.179 ms | 0.085 ms | 2.10x |
| `simd::cull_boxes_slabs` (4x) | 0.566 ms | 0.169 ms | 3.35x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.527 ms | 0.019 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.388 ms | 0.461 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.80 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 486.1 | 2.97x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1445.1 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1364.2 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 27300.0 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.444 | 106.917 | 108.820 | 21.85 | 9.4 |
| shader: runtime GLSL #450 | 1445.1 | 16550 | 1.439 | 106.541 | 109.520 | 21.95 | 9.4 |
| shader: runtime TSL NodeMaterial | 486.1 | 6387 | 1.453 | 106.142 | 108.690 | 21.04 | 9.4 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.050 | 7.846 | 9.743 | 2.17 | 2.68 | -- | 1.64 | 7.96 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.049 | 7.897 | 9.757 | 2.12 | 2.68 | -- | 1.88 | 7.70 |
| clusters | 0 | 0/35157 | 0 | -- | 0.062 | 2.550 | 4.013 | 0.11 | 0.22 | 0.09 | 1.51 | 2.08 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.063 | 2.522 | 4.000 | 0.11 | 0.17 | 0.16 | 1.27 | 1.84 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.036 | 0.037 | 0.98x | 0.033 |
| 62500 | 0.064 | 0.064 | 1.00x | 0.061 |
| 140625 | 0.143 | 0.139 | 1.02x | 0.053 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.22 | 2.42 | 366.2 | -- | -- | 1.45 | 1.65 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 2.56 | 360.7 | -- | -- | 1.45 | 1.58 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 2.75 | 353.0 | -- | -- | 1.58 | 1.61 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 2.74 | 325.1 | -- | -- | 1.93 | 1.61 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.21 | 4.97 | 199.6 | 2.13 | -- | 3.73 | 5.27 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.21 | 2.90 | 309.0 | -- | 0.76 | 2.17 | 2.41 | 6 | 230400 |
| 6: All 5 Combined | 0.22 | 2.99 | 302.3 | 0.07 | 0.77 | 1.82 | 2.57 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.859 | 1.092 | 2.62x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.967 | 27.326 | 1.57x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.084 | 0.044 | 1.90x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.706 | 1.592 | 1.07x |
