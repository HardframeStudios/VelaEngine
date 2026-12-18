# Vela Benchmark Results (2026-12-18 · `8dd03bb`)

| Field | Value |
| --- | --- |
| Date | `2026-12-18` |
| Commit | `8dd03bb` (`8dd03bb889ff9852a42efdf6e464cb7c983b58aa7e28f14d15e5520d627ac8a5`) |
| GPU / Backend | NVIDIA GeForce RTX 4060 Ti (Vulkan) |
| CPU / OS | Intel(R) Core(TM) i9-14900K (32 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1600x900` headless offscreen |

## Elytra — planetary swarm (1600x900)

131072 beetles, 4098 navigation cells, 180 frames, up to 32 CPU workers. One fixed tick per frame. Wall samples include GPU completion.

| Workload | Mean | p95 |
| --- | ---: | ---: |
| Simulation | 1.006 ms | 1.320 ms |
| Full frame | 2.887 ms | 4.951 ms |

130.31 million agent updates/s (simulation only). 9759 pickups, 8178 deliveries, 2840630 pursuit decisions and 15 route-field rebuilds.
## Optics — spectral orrery

149 lenses, 32283 photons. Mean frame time (ms): 0.664 without optics, 1.209 with optics. Photon generation (µs): 1866.07 scalar, 472.97 four lanes, 318.76 widest lanes.


## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.503 | 10.571 | 12.281 | -- | -- | -- | -- | -- | -- | 7.41 | -- | 7.46 | 96.8 |
| 1: CSM Uncached | 2.434 | 19.909 | 23.288 | 5.59 | -- | -- | -- | -- | -- | 11.51 | -- | 16.13 | 50.4 |
| 1+2: CSM + Shadow Cache | 0.570 | 17.166 | 18.534 | 0.53 | -- | -- | -- | -- | -- | 12.88 | -- | 13.44 | 61.4 |
| 1-3: + HDR + Prepass Split | 0.608 | 8.878 | 9.340 | 0.54 | 3.27 | -- | -- | -- | -- | 0.38 | 0.03 | 4.32 | 123.7 |
| 1-5: + GTAO/Bent + Contact | 0.928 | 9.068 | 11.156 | 0.54 | 3.27 | -- | 0.19 | 0.04 | -- | 0.39 | 0.04 | 4.57 | 115.3 |
| 1-6: All enabled stages | 0.894 | 9.141 | 11.456 | 0.54 | 3.28 | 0.01 | 0.19 | 0.04 | -- | 0.39 | 0.04 | 4.59 | 113.9 |
| Sunset: + Haze + Shafts | 0.860 | 9.347 | 11.668 | 0.54 | 3.28 | 0.01 | 0.19 | 0.04 | 0.16 | 0.45 | 0.03 | 4.82 | 109.9 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 143792 | 0.850 | 9.597 | 11.199 | 0.54 | 3.68 | -- | 0.16 | 0.44 | 7.30 | 109.0 | -- |
| ab: no retained table | 7670800 | 2.386 | 9.874 | 11.706 | -- | 3.69 | -- | 0.13 | 0.35 | 4.45 | 101.7 | -- |
| ab: 512 mesh edits/frame | 309312 | 1.073 | 9.621 | 11.886 | 0.54 | 3.68 | -- | 0.16 | 0.44 | 7.32 | 105.3 | -- |
| ab: clusters | 143792 | 0.722 | 9.709 | 11.471 | 0.54 | 3.75 | 0.05 | 0.16 | 0.44 | 7.42 | 110.9 | -- |
| ab: clusters + occlusion | 143792 | 0.873 | 9.357 | 10.712 | 0.54 | 3.28 | 0.12 | 0.33 | 0.45 | 4.93 | 112.4 | 18825/33837 |

### Garden CPU & SIMD Micro-benchmarks (95885 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.172 ms | 0.046 ms | 3.76x |
| `simd::cull_boxes_slabs` (4x) | 0.630 ms | 0.088 ms | 7.18x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.493 ms | 0.022 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.468 ms | 0.498 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.82 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 631.6 | 4.01x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2533.9 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2645.5 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 33783.1 | Naga IR + binding/layout check |

| Pipeline (95885 meshes, 24405 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19597 | 1.622 | 28.005 | 32.810 | 4.07 | 34.6 |
| shader: runtime GLSL #450 | 2533.9 | 16550 | 2.433 | 30.206 | 41.953 | 4.01 | 31.6 |
| shader: runtime TSL NodeMaterial | 631.6 | 7820 | 2.317 | 29.749 | 32.848 | 4.13 | 33.9 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 39.39 dB**, mean channel diff **1.5426 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1185 ms** (8153 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.115 | 6.217 | 8.999 | 0.53 | 0.72 | -- | 0.19 | 1.64 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.035 | 6.151 | 8.570 | 0.53 | 0.72 | -- | 0.19 | 1.63 |
| clusters | 0 | 0/35157 | 0 | -- | 0.049 | 2.913 | 3.072 | 0.04 | 0.14 | 0.04 | 0.18 | 0.61 |
| clusters + occlusion | 0 | 0/35157 | 0 | 608/2544 (e1709 l35) | 0.060 | 2.988 | 3.247 | 0.04 | 0.13 | 0.09 | 0.18 | 0.65 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.023 | 0.028 | 0.80x | 0.009 |
| 62500 | 0.063 | 0.062 | 1.01x | 0.021 |
| 140625 | 0.121 | 0.131 | 0.92x | 0.035 |
