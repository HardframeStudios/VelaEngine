# Vela Benchmark Results (2026-12-16 · `f531f85`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `f531f85` (`f531f85d4f3ef1c0f8c916cdb5fe0a47f72a9766710dd7d137f051228ba53764`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.781 | 16.074 | 17.367 | -- | -- | -- | -- | -- | -- | 13.00 | -- | 0.25 | 61.4 |
| 1: CSM Uncached | 3.611 | 30.879 | 32.673 | 17.56 | -- | -- | -- | -- | -- | 14.89 | -- | 29.84 | 31.9 |
| 1+2: CSM + Shadow Cache | 1.161 | 22.531 | 24.340 | 5.86 | -- | -- | -- | -- | -- | 15.93 | -- | 6.75 | 43.3 |
| 1-3: + HDR + Prepass Split | 1.072 | 11.465 | 12.539 | 8.38 | 4.78 | -- | -- | -- | -- | 1.02 | 1.06 | 14.91 | 85.4 |
| 1-5: + GTAO/Bent + Contact | 1.082 | 13.221 | 13.873 | 8.63 | 4.81 | -- | 1.49 | 0.71 | -- | 4.33 | 3.87 | 23.47 | 76.1 |
| 1-6: + F+ Lights | 1.141 | 13.332 | 14.658 | 8.59 | 4.82 | 0.31 | 1.50 | 0.74 | -- | 4.28 | 1.79 | 23.46 | 71.9 |
| Sunset: + Haze + Shafts | 1.115 | 14.678 | 15.331 | 8.41 | 4.79 | 0.31 | 2.35 | 0.77 | 1.72 | 3.15 | 3.02 | 25.31 | 68.2 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 1.031 | 15.664 | 16.840 | 9.82 | 6.54 | -- | 1.65 | 5.86 | 28.81 | 63.1 | -- |
| ab: no retained table | 7629840 | 2.464 | 16.784 | 19.320 | 10.02 | 6.51 | -- | 1.32 | 5.17 | 26.81 | 46.2 | -- |
| ab: 512 mesh edits/frame | 263664 | 1.194 | 16.352 | 18.214 | 9.85 | 6.55 | -- | 1.65 | 5.84 | 28.59 | 60.7 | -- |
| ab: clusters | 102832 | 1.110 | 15.595 | 17.394 | 10.21 | 6.17 | 0.23 | 1.74 | 5.90 | 28.75 | 62.9 | -- |
| ab: clusters + occlusion | 102832 | 1.151 | 14.885 | 16.048 | 8.53 | 5.16 | 0.43 | 1.49 | 3.30 | 23.50 | 66.2 | 18340/33914 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.266 ms | 0.143 ms | 1.86x |
| `simd::cull_boxes_slabs` (4x) | 0.580 ms | 0.167 ms | 3.48x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.307 ms | 0.017 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.658 ms | 0.661 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.52 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 436.5 | 2.84x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1239.7 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 927.7 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 24419.0 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 14878 | 5.848 | 123.186 | 126.528 | 21.80 | 8.1 |
| shader: runtime GLSL #450 | 1239.7 | 16556 | 8.089 | 108.873 | 116.053 | 19.40 | 9.1 |
| shader: runtime TSL NodeMaterial | 436.5 | 6387 | 7.772 | 109.335 | 112.819 | 19.65 | 9.1 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 41686 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.051 | 5.986 | 7.901 | 1.88 | 2.44 | -- | 2.02 | 5.71 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.051 | 5.967 | 8.555 | 1.89 | 2.47 | -- | 1.98 | 5.79 |
| clusters | 0 | 0/41686 | 0 | -- | 0.078 | 2.930 | 4.458 | 0.28 | 0.19 | 0.11 | 1.58 | 1.95 |
| clusters + occlusion | 0 | 0/41686 | 0 | 279/1800 (e1389 l22) | 0.082 | 3.120 | 4.622 | 0.28 | 0.17 | 0.20 | 1.13 | 1.72 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 41686 | 0.043 | 0.042 | 1.02x | 0.064 |
| 62500 | 0.063 | 0.062 | 1.02x | 0.094 |
| 140625 | 0.142 | 0.145 | 0.98x | 0.068 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.23 | 2.76 | 338.6 | -- | -- | 1.47 | 2.04 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.22 | 2.75 | 313.1 | -- | -- | 1.50 | 2.07 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.21 | 2.77 | 323.6 | -- | -- | 1.62 | 2.06 | 0 | 0 |
| 3: Analytic Local Fog | 0.23 | 2.86 | 306.6 | -- | -- | 1.68 | 2.02 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.26 | 3.78 | 243.7 | 0.73 | -- | 2.54 | 3.15 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.27 | 3.07 | 293.5 | -- | 0.30 | 1.77 | 2.40 | 6 | 230400 |
| 6: All 5 Combined | 0.28 | 4.04 | 239.8 | 0.72 | 0.56 | 2.62 | 3.40 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 4.014 | 1.839 | 2.18x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 21.031 | 11.966 | 1.76x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.083 | 0.045 | 1.85x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.432 | 1.595 | 0.90x |
