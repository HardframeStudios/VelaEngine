# Vela Benchmark Results (2026-12-25 · `bf33a36`)

| Field | Value |
| --- | --- |
| Date | `2026-12-25` |
| Commit | `bf33a36` (`bf33a3696804167ecc6de690e18cb173572f191d834542b8550c8b6bb1d2595a`) |
| GPU / Backend | AMD Radeon Graphics (RADV RENOIR) (Vulkan) |
| CPU / OS | AMD Ryzen 7 5800U with Radeon Graphics (16 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | Per workload (headless offscreen) |

## Shader gallery (60 frames, GPU timestamp except sync wall rows)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 0.8474 | 0.8784 |
| Textured atmosphere | 0.8554 | 0.8694 |
| Standard PBR maps | 1.5194 | 1.5690 |
| Runtime GLSL #version 450 | 0.8432 | 0.8552 |
| Runtime TSL NodeMaterial | 0.9886 | 0.9954 |
| Lit PBR (sum of GPU stages) | 7.6544 | 7.7678 |
| Lit PBR frame (sync wall) | 8.5637 | 8.9338 |

ORM packing (512x512, p50): iterator 187.86 us, `pack_orm` 19.00 us.

IBL bake (64 px, 128 samples, p50): 10.517 ms.

## Animation (12 joints, 4753 vertices, 960x540)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 433.14 |
| Quarter rate + palette | 124.62 |
| Culled clock | 8.44 |

GPU skinning + render (wall, 120 frames): 0.263 ms/frame

## Animation + lit TAA (12 joints, 4753 vertices, 960x540)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 578.14 |
| Quarter rate + palette | 162.75 |
| Culled clock | 12.39 |

GPU skinning + render (wall, 120 frames): 1.275 ms/frame

## Pelagia — DRIFT (1600x900)

180 frames, 13000 live particles at end. One fixed tick per frame, including GPU completion for full frames.

| Workload | Mean (ms) | p95 (ms) |
| --- | ---: | ---: |
| Radial free surface | 0.9209 | 1.1334 |
| Coupled simulation | 1.3692 | 1.7524 |
| Full frame | 5.2151 | 6.1816 |

0 detonations, 0 missile misses, 0 ejected parcels, 0 peak liquid parcels.

0 core hits, 0 bulk water parcels, 0.000 J/kg primary expansion.

24578 surface nodes, 0 hits, 0 misses, 0 liquid parcels merged. Full frame includes surface reconstruction.

## Worms — containment (1600x900)

600 worms, 8400 beads, 180 frames. One fixed tick per frame; full frame waits for GPU completion. 129408 candidate pairs/tick (mean).

| Workload | Mean | p95 |
| --- | ---: | ---: |
| Simulation | 3.574 ms | 4.162 ms |
| Full frame | 10.304 ms | 11.193 ms |

## Elytra — planetary swarm (1600x900)

131072 beetles, 4098 navigation cells, 180 frames, up to 16 CPU workers. One fixed tick per frame. Wall samples include GPU completion.

| Workload | Mean | p95 |
| --- | ---: | ---: |
| Simulation | 5.130 ms | 6.446 ms |
| Full frame | 9.145 ms | 10.452 ms |

25.55 million agent updates/s (simulation only). 9759 pickups, 8178 deliveries, 2840630 pursuit decisions and 15 route-field rebuilds.

## UI studio (1200x760)

70 nodes, 21 controls, 1216 quads in the final draw. Build, input and HUD encoding including landscape (last 120 frames): 74.47 us mean, 90.98 us p95. End to end: 0.374 ms/frame over 180 frames.

## Gameplay (1100x640)

A* route (78 expanded): 9824.81 ns. Nearest of 4099 targets: 1646.95 ns SIMD, 9130.99 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 25.97 from rest, 40.56 moving. UI tap including input and layout: 81.08 for 2 buttons / 1 action, 204.66 for 16 buttons / 16 actions.

Extraction of 100000 objects (median): 263.0 us turning the camera, 260.2 us when one also dies and one is born.

UI label measurement (median ns): 13.19 short, 19.87 256-byte, 30.21 multiline.

Median ns: cell of a point in an offset grid 6.99 SIMD, 14.52 scalar. Motion input to direction 35.41. Trigger sensor update 50.23.

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 10.100 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 11.16 |
| SIMD box packet | 3.42 |
| Linear overlap | 44855.03 |
| BVH overlap | 76.41 |
| Nearest ray | 130.36 |
| Capsule sweep | 125.60 |
| Grounded character tick | 204.21 |
| Box slide, linear | 7186.82 |
## Optics — spectral orrery

149 lenses, 32283 photons. Mean frame time (ms): 4.392 without optics, 10.178 with optics. Photon generation (µs): 1988.92 scalar, 672.55 four lanes, 298.29 widest lanes.


## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.393 | 19.834 | 20.406 | -- | -- | -- | -- | -- | -- | 16.76 | -- | 16.96 | 49.7 |
| 1: CSM Uncached | 5.665 | 37.087 | 38.132 | 7.29 | -- | -- | -- | -- | -- | 22.14 | -- | 29.57 | 26.7 |
| 1+2: CSM + Shadow Cache | 1.915 | 28.841 | 29.377 | 1.08 | -- | -- | -- | -- | -- | 24.38 | -- | 25.39 | 34.2 |
| 1-3: + HDR + Prepass Split | 1.726 | 16.473 | 17.713 | 1.08 | 8.70 | -- | -- | -- | -- | 1.87 | 0.50 | 13.27 | 58.8 |
| 1-5: + GTAO/Bent + Contact | 1.733 | 18.485 | 19.481 | 1.08 | 8.68 | -- | 1.32 | 0.49 | -- | 1.96 | 0.50 | 15.15 | 53.1 |
| 1-6: All enabled stages | 1.719 | 18.379 | 19.265 | 1.08 | 8.67 | -- | 1.32 | 0.49 | -- | 1.95 | 0.49 | 15.15 | 53.3 |
| Sunset: + Haze + Shafts | 1.953 | 22.570 | 23.205 | 1.08 | 8.72 | -- | 1.32 | 0.49 | 1.94 | 3.45 | 0.51 | 18.65 | 43.7 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 143792 | 1.828 | 23.047 | 23.783 | 1.08 | 10.13 | -- | 1.96 | 3.43 | 19.52 | 42.9 | -- |
| ab: no retained table | 7792480 | 6.618 | 28.620 | 29.776 | 1.08 | 10.10 | -- | 1.97 | 3.44 | 19.53 | 34.5 | -- |
| ab: 512 mesh edits/frame | 302128 | 2.306 | 23.778 | 24.528 | 1.08 | 10.12 | -- | 1.96 | 3.44 | 19.60 | 41.5 | -- |
| ab: clusters | 143792 | 1.872 | 22.974 | 23.532 | 1.08 | 9.72 | 0.14 | 1.97 | 3.42 | 19.20 | 42.9 | -- |
| ab: clusters + occlusion | 143792 | 1.915 | 22.638 | 23.510 | 1.08 | 8.78 | 0.52 | 1.93 | 3.45 | 18.64 | 43.5 | 4240/15703 |

### Garden CPU & SIMD Micro-benchmarks (97406 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.578 ms | 0.085 ms | 6.80x |
| `simd::cull_boxes_slabs` (4x) | 1.287 ms | 0.184 ms | 6.99x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 2.762 ms | 0.113 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.233 ms | 1.391 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 6.64 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 2400.5 | 2.36x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 5657.0 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 5287.4 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 78475.6 | Naga IR + binding/layout check |

| Pipeline (97406 meshes, 12825 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19674 | 3.809 | 107.183 | 107.792 | 9.03 | 9.3 |
| shader: runtime GLSL #450 | 5657.0 | 16550 | 3.599 | 106.394 | 107.051 | 8.25 | 9.4 |
| shader: runtime TSL NodeMaterial | 2400.5 | 7820 | 3.691 | 107.886 | 108.916 | 9.55 | 9.2 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 42.34 dB**, mean channel diff **0.8546 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **2688 ms** (8153 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.162 | 20.283 | 26.090 | 5.33 | 8.70 | -- | 2.50 | 18.54 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.181 | 20.315 | 25.848 | 5.34 | 8.66 | -- | 2.49 | 18.51 |
| clusters | 4500000 | 0/35157 | 0 | -- | 0.090 | 9.232 | 10.979 | 0.41 | 2.84 | 0.41 | 2.48 | 8.10 |
| clusters + occlusion | 4500000 | 0/35157 | 0 | 608/2544 (e1709 l35) | 0.085 | 9.195 | 10.387 | 0.40 | 2.52 | 0.62 | 2.48 | 8.02 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.095 | 0.030 | 3.19x | 0.029 |
| 62500 | 0.073 | 0.045 | 1.62x | 0.043 |
| 140625 | 0.154 | 0.102 | 1.51x | 0.059 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.72 | 8.65 | 114.0 | -- | -- | 2.46 | 7.51 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.47 | 8.81 | 113.2 | -- | -- | 2.96 | 7.87 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.49 | 9.24 | 107.4 | -- | -- | 3.33 | 8.23 | 0 | 0 |
| 3: Analytic Local Fog | 0.50 | 9.55 | 104.3 | -- | -- | 3.67 | 8.54 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.92 | 14.22 | 70.6 | 4.25 | -- | 3.06 | 12.34 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.71 | 10.15 | 96.9 | -- | 0.99 | 2.88 | 8.79 | 6 | 230400 |
| 6: All 5 Combined | 0.58 | 10.09 | 96.8 | 0.17 | 0.99 | 2.90 | 8.97 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 4.765 | 1.664 | 2.86x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 87.420 | 47.530 | 1.84x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.111 | 0.064 | 1.74x |
| Froxel `phi1(-u)` Integration (80x45x64) | 3.728 | 0.734 | 5.08x |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 60

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.67 | 9.61 | 0.00 | 0.00 |
| Clean | 0.97 | 12.00 | 0.30 | 2.38 |
| Bodycam | 1.30 | 13.54 | 0.63 | 3.92 |
| Rain | 1.10 | 13.35 | 0.43 | 3.74 |
| Underwater | 0.98 | 12.97 | 0.32 | 3.35 |
| Spatial | 1.00 | 10.74 | 0.33 | 1.13 |
| TAA | 1.12 | 12.02 | 0.45 | 2.40 |
| TAA + vectors | 1.07 | 12.11 | 0.41 | 2.49 |
| TAA + SSR | 1.16 | 13.20 | 0.49 | 3.58 |

## Baked light (1280x720)

480 frames each. Bake: 278.7 ms.

| GPU median (ms) | Prepass | Lighting | Total |
| --- | ---: | ---: | ---: |
| Live | 0.857 | 1.681 | 4.412 |
| Baked | 1.051 | 2.046 | 4.960 |

## Surface shader (1280x720)

480 frames each. Shader compilation: 101.6 ms.

| GPU median (ms) | Prepass | Lighting | Total |
| --- | ---: | ---: | ---: |
| Plain material | 1.279 | 2.280 | 5.890 |
| Surface function | 1.283 | 2.369 | 6.038 |
