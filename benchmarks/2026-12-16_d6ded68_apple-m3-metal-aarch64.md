# Vela Benchmark Results (2026-12-16 · `d6ded68`)

| Field | Value |
| --- | --- |
| Date | `2026-12-16` |
| Commit | `d6ded68` (`d6ded685fb1dd51c0ee9280848fe98965feff3a94160c54230f4e0cc3e4d31e1`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.634 | 20.039 | 21.716 | -- | -- | -- | -- | -- | -- | 17.09 | -- | 16.98 | 49.7 |
| 1: CSM Uncached | 3.373 | 42.220 | 76.959 | 13.50 | -- | -- | -- | -- | -- | 28.26 | -- | 41.40 | 20.9 |
| 1+2: CSM + Shadow Cache | 0.856 | 40.431 | 45.077 | 3.98 | -- | -- | -- | -- | -- | 33.87 | -- | 38.64 | 24.6 |
| 1-3: + HDR + Prepass Split | 0.788 | 13.151 | 18.453 | 9.61 | 7.16 | -- | -- | -- | -- | 1.87 | 2.24 | 20.46 | 71.1 |
| 1-5: + GTAO/Bent + Contact | 0.850 | 15.538 | 22.378 | 10.21 | 7.08 | -- | 2.04 | 1.08 | -- | 6.91 | 6.54 | 32.95 | 60.7 |
| 1-6: + F+ Lights | 0.936 | 16.692 | 20.085 | 10.08 | 7.12 | -- | 2.17 | 1.10 | -- | 6.92 | 8.25 | 32.27 | 60.2 |
| Sunset: + Haze + Shafts | 1.016 | 23.364 | 30.433 | 13.26 | 8.66 | -- | 4.30 | 1.48 | 2.60 | 12.54 | 12.14 | 51.50 | 43.5 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.744 | 20.813 | 24.453 | 13.37 | 10.25 | -- | 2.17 | 10.48 | 42.27 | 47.5 | -- |
| ab: no retained table | 7629840 | 2.484 | 18.450 | 24.098 | -- | 8.58 | -- | 1.82 | 8.83 | 24.69 | 53.1 | -- |
| ab: 512 mesh edits/frame | 263664 | 1.055 | 18.905 | 23.537 | 12.62 | 8.62 | -- | 2.06 | 9.13 | 38.56 | 51.3 | -- |
| ab: clusters | 102832 | 0.910 | 25.165 | 30.162 | 16.20 | 11.95 | 0.40 | 2.64 | 12.67 | 52.72 | 39.5 | -- |
| ab: clusters + occlusion | 102832 | 0.854 | 17.603 | 24.904 | 8.42 | 7.37 | 0.56 | 2.22 | 6.13 | 30.36 | 52.4 | 18730/33693 |

### Garden CPU & SIMD Micro-benchmarks (95373 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.384 ms | 0.206 ms | 1.86x |
| `simd::cull_boxes_slabs` (4x) | 0.815 ms | 0.235 ms | 3.47x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.679 ms | 0.030 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.664 ms | 0.685 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 4.18 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 621.1 | 3.08x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 1912.0 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 1824.2 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 31297.3 | Naga IR + binding/layout check |

| Pipeline (95373 meshes, 24272 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19524 | 1.527 | 114.094 | 130.492 | 24.37 | 8.5 |
| shader: runtime GLSL #450 | 1912.0 | 16550 | 1.574 | 125.906 | 136.052 | 25.90 | 7.9 |
| shader: runtime TSL NodeMaterial | 621.1 | 6387 | 1.553 | 123.906 | 128.726 | 23.99 | 8.1 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 100.00 dB**, mean channel diff **0.0000 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.054 | 7.996 | 10.286 | 2.33 | 2.87 | -- | 1.76 | 8.08 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.097 | 12.558 | 18.990 | 4.20 | 5.00 | -- | 3.25 | 13.70 |
| clusters | 0 | 0/35157 | 0 | -- | 0.171 | 4.315 | 5.943 | 0.17 | 0.27 | 0.12 | 2.41 | 2.75 |
| clusters + occlusion | 0 | 0/35157 | 0 | 373/1904 (e1405 l28) | 0.104 | 4.035 | 5.851 | 0.17 | 0.24 | 0.23 | 1.63 | 2.79 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.053 | 0.053 | 1.00x | 0.077 |
| 62500 | 0.074 | 0.075 | 0.98x | 0.145 |
| 140625 | 0.216 | 0.196 | 1.10x | 0.076 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.23 | 2.90 | 323.1 | -- | -- | 1.95 | 1.84 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.20 | 2.72 | 337.6 | -- | -- | 1.55 | 1.77 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 2.76 | 328.7 | -- | -- | 1.59 | 1.64 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 2.95 | 307.4 | -- | -- | 1.72 | 1.84 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.23 | 4.67 | 200.7 | 2.08 | -- | 3.38 | 5.32 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.22 | 2.91 | 302.9 | -- | 0.71 | 2.40 | 2.52 | 6 | 230400 |
| 6: All 5 Combined | 0.22 | 2.99 | 300.3 | 0.07 | 0.71 | 1.73 | 2.94 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.871 | 1.093 | 2.63x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 42.195 | 27.271 | 1.55x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.083 | 0.044 | 1.88x |
| Froxel `phi1(-u)` Integration (80x45x64) | 2.470 | 1.583 | 1.56x |
