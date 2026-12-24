# Vela Benchmark Results (2026-12-25 · `8425ddf`)

| Field | Value |
| --- | --- |
| Date | `2026-12-25` |
| Commit | `8425ddf` (`8425ddfb5525ff9da04b7187c4e6e13c378ecf72f750495ad513c6c81e7d94d7`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | Per workload (headless offscreen) |

## Shader gallery (60 frames, GPU timestamp except sync wall rows)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 0.9706 | 2.0023 |
| Textured atmosphere | 0.6920 | 0.7544 |
| Runtime GLSL #version 450 | 0.7189 | 0.7927 |
| Runtime TSL NodeMaterial | 0.7776 | 0.8670 |

## Animation (12 joints, 4753 vertices, 960x540)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 307.25 |
| Quarter rate + palette | 87.85 |
| Culled clock | 7.39 |

GPU skinning + render (wall, 120 frames): 0.307 ms/frame

## Animation + lit TAA (12 joints, 4753 vertices, 960x540)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 314.23 |
| Quarter rate + palette | 88.49 |
| Culled clock | 7.27 |

GPU skinning + render (wall, 120 frames): 0.889 ms/frame

## Pelagia — DRIFT (1600x900)

180 frames, 13000 live particles at end. One fixed tick per frame, including GPU completion for full frames.

| Workload | Mean (ms) | p95 (ms) |
| --- | ---: | ---: |
| Radial free surface | 0.3683 | 0.6350 |
| Coupled simulation | 0.4771 | 0.8037 |
| Full frame | 2.7755 | 4.4705 |

0 detonations, 0 missile misses, 0 ejected parcels, 0 peak liquid parcels.

0 core hits, 0 bulk water parcels, 0.000 J/kg primary expansion.

24578 surface nodes, 0 hits, 0 misses, 0 liquid parcels merged. Full frame includes surface reconstruction.

## Worms — containment (1600x900)

600 worms, 8400 beads, 180 frames. One fixed tick per frame; full frame waits for GPU completion. 129199 candidate pairs/tick (mean).

| Workload | Mean | p95 |
| --- | ---: | ---: |
| Simulation | 1.896 ms | 2.088 ms |
| Full frame | 3.980 ms | 4.807 ms |

## Elytra — planetary swarm (1600x900)

131072 beetles, 4098 navigation cells, 180 frames, up to 8 CPU workers. One fixed tick per frame. Wall samples include GPU completion.

| Workload | Mean | p95 |
| --- | ---: | ---: |
| Simulation | 1.955 ms | 2.296 ms |
| Full frame | 4.503 ms | 5.019 ms |

67.04 million agent updates/s (simulation only). 9880 pickups, 8159 deliveries, 2842882 pursuit decisions and 15 route-field rebuilds.

## UI studio (1200x760)

70 nodes, 21 controls, 1216 quads in the final draw. Build, input and HUD encoding including landscape (last 120 frames): 16.88 us mean, 18.25 us p95. End to end: 0.348 ms/frame over 180 frames.

## Gameplay (1100x640)

A* route (78 expanded): 2188.90 ns. Nearest of 4099 targets: 664.37 ns SIMD, 4496.49 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 4.82 from rest, 8.89 moving. UI tap including input and layout: 24.43 for 2 buttons / 1 action, 110.50 for 16 buttons / 16 actions.

Extraction of 100000 objects (median): 129.2 us turning the camera, 130.0 us when one also dies and one is born.

UI label measurement (median ns): 7.18 short, 12.29 256-byte, 18.92 multiline.

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 2.757 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 2.95 |
| SIMD box packet | 1.81 |
| Linear overlap | 6694.38 |
| BVH overlap | 41.91 |
| Nearest ray | 125.62 |
| Capsule sweep | 70.88 |
| Grounded character tick | 123.70 |
| Box slide, linear | 6081.83 |
## Optics — spectral orrery

149 lenses, 32283 photons. Mean frame time (ms): 1.383 without optics, 3.055 with optics. Photon generation (µs): 1175.06 scalar, 846.46 four lanes, 570.50 widest lanes.


## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.341 | 7.959 | 8.401 | -- | -- | -- | -- | -- | -- | 6.74 | -- | 0.06 | 124.5 |
| 1: CSM Uncached | 2.135 | 12.889 | 13.395 | 2.60 | -- | -- | -- | -- | -- | 8.05 | -- | 2.07 | 77.2 |
| 1+2: CSM + Shadow Cache | 0.428 | 10.030 | 10.705 | 0.21 | -- | -- | -- | -- | -- | 7.36 | -- | 0.23 | 98.3 |
| 1-3: + HDR + Prepass Split | 0.447 | 5.469 | 5.902 | 0.21 | 3.17 | -- | -- | -- | -- | 0.46 | 0.78 | 4.05 | 179.5 |
| 1-5: + GTAO/Bent + Contact | 0.462 | 6.405 | 6.788 | 0.22 | 3.19 | -- | 0.77 | 0.58 | -- | 2.71 | -- | 4.84 | 153.5 |
| 1-6: All enabled stages | 0.457 | 6.376 | 6.810 | 0.22 | 3.19 | -- | 0.77 | 0.58 | -- | 2.70 | 3.81 | 4.83 | 154.3 |
| Sunset: + Haze + Shafts | 0.474 | 8.042 | 8.427 | 0.22 | 3.18 | -- | 0.79 | 0.56 | 0.99 | 4.24 | -- | 6.36 | 123.0 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.436 | 8.177 | 8.600 | 0.21 | 3.65 | -- | 1.05 | 4.47 | 6.76 | 120.9 | -- |
| ab: no retained table | 7751520 | 1.762 | 9.771 | 10.272 | 1.71 | 3.69 | -- | 0.94 | 4.39 | 6.66 | 101.3 | -- |
| ab: 512 mesh edits/frame | 250624 | 0.547 | 8.281 | 8.722 | 0.22 | 3.64 | -- | 1.07 | 4.43 | 6.68 | 119.2 | -- |
| ab: clusters | 102832 | 0.447 | 8.008 | 8.332 | 0.21 | 3.35 | 0.06 | 1.03 | 4.36 | 6.47 | 123.6 | -- |
| ab: clusters + occlusion | 102832 | 0.474 | 8.082 | 8.588 | 0.22 | 3.19 | 0.19 | 1.02 | 2.83 | 6.41 | 122.1 | 4239/15699 |

### Garden CPU & SIMD Micro-benchmarks (96894 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.166 ms | 0.071 ms | 2.34x |
| `simd::cull_boxes_slabs` (4x) | 0.577 ms | 0.168 ms | 3.43x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.557 ms | 0.019 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.441 ms | 0.457 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.54 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 875.1 | 2.61x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2284.8 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2392.3 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 29213.3 | Naga IR + binding/layout check |

| Pipeline (96894 meshes, 12825 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19619 | 5.505 | 80.977 | 82.488 | 8.98 | 12.3 |
| shader: runtime GLSL #450 | 2284.8 | 16550 | 5.422 | 80.707 | 82.517 | 8.51 | 12.4 |
| shader: runtime TSL NodeMaterial | 875.1 | 7820 | 5.687 | 81.989 | 83.692 | 9.12 | 12.1 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 42.34 dB**, mean channel diff **0.8551 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1485 ms** (7916 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.044 | 7.559 | 8.976 | 1.88 | 2.88 | -- | 2.94 | 5.98 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.047 | 7.604 | 9.136 | 1.88 | 2.92 | -- | 3.03 | 6.02 |
| clusters | 4500000 | 0/35157 | 0 | -- | 0.058 | 3.492 | 3.972 | 0.11 | 0.41 | 0.11 | 2.60 | 1.77 |
| clusters + occlusion | 4500000 | 0/35157 | 0 | 613/2547 (e1717 l34) | 0.058 | 3.335 | 3.823 | 0.10 | 0.32 | 0.17 | 1.89 | 1.60 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.036 | 0.035 | 1.02x | 0.017 |
| 62500 | 0.063 | 0.062 | 1.01x | 0.026 |
| 140625 | 0.142 | 0.139 | 1.02x | 0.047 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.21 | 3.38 | 274.5 | -- | -- | 2.75 | 1.88 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.19 | 3.29 | 293.0 | -- | -- | 2.41 | 1.44 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.19 | 3.41 | 284.0 | -- | -- | 2.26 | 1.44 | 0 | 0 |
| 3: Analytic Local Fog | 0.20 | 3.54 | 275.0 | -- | -- | 2.37 | 1.45 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.20 | 5.17 | 189.3 | 2.57 | -- | 3.92 | 3.13 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.21 | 3.52 | 277.5 | -- | 1.15 | 2.50 | 1.72 | 6 | 230400 |
| 6: All 5 Combined | 0.23 | 3.62 | 270.3 | 0.06 | 1.14 | 2.47 | 1.77 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.863 | 1.094 | 2.62x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 41.157 | 26.023 | 1.58x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.083 | 0.044 | 1.89x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.731 | 0.371 | 4.66x |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 60

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.24 | 3.51 | 0.00 | 0.00 |
| Clean | 0.42 | 4.20 | 0.17 | 0.69 |
| Bodycam | 0.42 | 4.34 | 0.18 | 0.83 |
| Rain | 0.44 | 4.67 | 0.20 | 1.16 |
| Underwater | 0.43 | 4.51 | 0.19 | 0.99 |
| Spatial | 0.27 | 3.52 | 0.02 | 0.01 |
| TAA | 0.28 | 3.80 | 0.04 | 0.28 |
