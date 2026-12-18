# Vela Benchmark Results (2026-12-17 · `fa7e51a`)

| Field | Value |
| --- | --- |
| Date | `2026-12-17` |
| Commit | `fa7e51a` (`fa7e51a519aecbb52432d6108180ef88a28b0590cb0bbc68575d9f52fdadf55b`) |
| GPU / Backend | AMD Radeon Graphics (RADV RENOIR) (Vulkan) |
| CPU / OS | AMD Ryzen 7 5800U with Radeon Graphics (16 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | Per workload (headless offscreen) |

## Shader gallery (12 frames, GPU timestamp except sync wall rows)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 0.8681 | 0.8733 |
| Textured atmosphere | 0.8904 | 0.9110 |
| Standard PBR maps | 1.3753 | 1.4170 |
| Runtime GLSL #version 450 | 0.9153 | 0.9516 |
| Runtime TSL NodeMaterial | 0.9861 | 1.0052 |
| Lit PBR (sum of GPU stages) | 6.5950 | 6.7468 |
| Lit PBR frame (sync wall) | 7.9922 | 8.5148 |

## Animation (12 joints, 4753 vertices, 960x540)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 461.24 |
| Quarter rate + palette | 206.10 |
| Culled clock | 8.50 |

GPU skinning + render (wall, 120 frames): 0.283 ms/frame

## Elytra — planetary swarm (1600x900)

131072 beetles, 4098 navigation cells, 24 frames, up to 16 CPU workers. One fixed tick per frame. Wall samples include GPU completion.

| Workload | Mean | p95 |
| --- | ---: | ---: |
| Simulation | 5.296 ms | 6.801 ms |
| Full frame | 9.501 ms | 11.096 ms |

24.75 million agent updates/s (simulation only). 1982 pickups, 1756 deliveries, 588388 pursuit decisions and 2 route-field rebuilds.

## Gameplay

A* route (78 expanded): 6457.88 ns. Nearest of 4099 targets: 1079.62 ns SIMD, 5269.94 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 17.42 from rest, 28.39 moving. UI tap including input and layout: 63.06 for 2 buttons / 1 action, 178.66 for 16 buttons / 16 actions.

## Luna — Soviet lunar EVA (1440x810)

20 frames, 768 GPU particles: 12.928 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 20.25 |
| SIMD box packet | 5.50 |
| Linear overlap | 56164.60 |
| BVH overlap | 105.59 |
| Nearest ray | 187.16 |
| Capsule sweep | 160.10 |
| Grounded character tick | 239.12 |
## Optics — spectral orrery

149 lenses, 32060 photons. Mean frame time (ms): 4.639 without optics, 8.677 with optics. Photon generation (µs): 2917.34 scalar, 820.11 four lanes, 341.27 widest lanes.


### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 143792 | 2.573 | 44.548 | 105.599 | 12.16 | 14.72 | 1.12 | 2.38 | 5.48 | 39.53 | 18.5 | 18804/33836 |

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **2762 ms** (8153 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| custom | 0 | 0/35157 | 0 | 517/2221 (e1637 l41) | 0.094 | 9.539 | 10.169 | 0.48 | 2.93 | 0.61 | 1.79 | 8.19 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 1.07 | 8.57 | 119.5 | -- | -- | 1.88 | 6.69 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 1.02 | 9.09 | 112.5 | -- | -- | 2.19 | 7.13 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.69 | 8.98 | 110.7 | -- | -- | 2.39 | 7.24 | 0 | 0 |
| 3: Analytic Local Fog | 0.64 | 8.88 | 113.0 | -- | -- | 2.65 | 7.33 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.63 | 12.98 | 77.3 | 4.23 | -- | 2.27 | 11.20 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.94 | 10.30 | 96.9 | -- | 1.12 | 2.17 | 8.52 | 6 | 230400 |
| 6: All 5 Combined | 0.54 | 9.77 | 102.5 | 0.19 | 1.09 | 2.19 | 8.19 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 6.238 | 1.468 | 4.25x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 99.390 | 55.246 | 1.80x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.127 | 0.069 | 1.85x |
| Froxel `phi1(-u)` Integration (80x45x64) | 3.578 | 1.056 | 3.39x |
