# Vela Benchmark Results (2026-12-28 · `afb8554`)

| Field | Value |
| --- | --- |
| Date | `2026-12-28` |
| Commit | `afb8554` (`afb855487c9b62fd1a412851a878009aca72d91690ea65f7c2b0a04b25fcfe4d`) |
| GPU / Backend | AMD Radeon Graphics (RADV RENOIR) (Vulkan) |
| CPU / OS | AMD Ryzen 7 5800U with Radeon Graphics (16 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | Per workload (headless offscreen) |

## Shader gallery (60 frames, GPU timestamp except sync wall rows)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 0.8504 | 0.8824 |
| Textured atmosphere | 0.8742 | 0.8954 |
| Standard PBR maps | 1.5755 | 1.6329 |
| Runtime GLSL #version 450 | 0.9474 | 0.9656 |
| Runtime TSL NodeMaterial | 0.9863 | 0.9965 |
| Lit PBR (sum of GPU stages) | 9.1746 | 9.4149 |
| Lit PBR frame (sync wall) | 10.5142 | 11.5744 |

CPU packing (262144 vertices, p50): scalar interleaved 4.2207 ms, packed streams 3.1861 ms.

ORM packing (512x512, p50): iterator 182.19 us, `pack_orm` 19.71 us.

IBL bake (64 px, 128 samples, p50): 10.298 ms.

## Animation (12 joints, 4753 vertices, 960x540)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 447.55 |
| Quarter rate + palette | 140.50 |
| Culled clock | 8.57 |

GPU skinning + render (wall, 120 frames): 0.265 ms/frame

## Animation + lit TAA (12 joints, 4753 vertices, 960x540)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 531.11 |
| Quarter rate + palette | 152.87 |
| Culled clock | 9.86 |

GPU skinning + render (wall, 120 frames): 1.291 ms/frame

## Pelagia — DRIFT (1600x900)

180 frames, 13000 live particles at end. One fixed tick per frame, including GPU completion for full frames.

| Workload | Mean (ms) | p95 (ms) |
| --- | ---: | ---: |
| Radial free surface | 0.9411 | 1.2155 |
| Coupled simulation | 1.3980 | 1.8300 |
| Full frame | 5.2988 | 6.1914 |

0 detonations, 0 missile misses, 0 ejected parcels, 0 peak liquid parcels.

0 core hits, 0 bulk water parcels, 0.000 J/kg primary expansion.

24578 surface nodes, 0 hits, 0 misses, 0 liquid parcels merged. Full frame includes surface reconstruction.

## Worms — containment (1600x900)

600 worms, 8400 beads, 180 frames. One fixed tick per frame; full frame waits for GPU completion. 129408 candidate pairs/tick (mean).

| Workload | Mean | p95 |
| --- | ---: | ---: |
| Simulation | 3.507 ms | 4.071 ms |
| Full frame | 10.102 ms | 10.988 ms |

## Elytra — planetary swarm (1600x900)

131072 beetles, 4098 navigation cells, 180 frames, up to 16 CPU workers. One fixed tick per frame. Wall samples include GPU completion.

| Workload | Mean | p95 |
| --- | ---: | ---: |
| Simulation | 4.759 ms | 6.003 ms |
| Full frame | 8.790 ms | 10.062 ms |

27.54 million agent updates/s (simulation only). 9759 pickups, 8178 deliveries, 2840630 pursuit decisions and 15 route-field rebuilds.

## UI studio (1200x760)

70 nodes, 21 controls, 1216 quads in the final draw. Build, input and HUD encoding including landscape (last 120 frames): 59.59 us mean, 74.09 us p95. End to end: 0.333 ms/frame over 180 frames.

## Gameplay (1100x640)

A* route (78 expanded): 5903.92 ns. Nearest of 4099 targets: 889.15 ns SIMD, 5643.13 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 17.02 from rest, 25.31 moving. UI tap including input and layout: 59.33 for 2 buttons / 1 action, 181.56 for 16 buttons / 16 actions.

Extraction of 100000 objects (median): 544.7 us turning the camera, 536.5 us when one also dies and one is born.

UI label measurement (median ns): 11.97 short, 19.27 256-byte, 27.62 multiline.

Median ns: cell of a point in an offset grid 6.69 SIMD, 14.57 scalar. Motion input to direction 35.13. Trigger sensor update 47.85.

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 10.474 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 13.23 |
| SIMD box packet | 3.62 |
| Linear overlap | 43100.90 |
| BVH overlap | 77.06 |
| Nearest ray | 126.87 |
| Capsule sweep | 121.50 |
| Grounded character tick | 194.44 |
| Box slide, linear | 6674.70 |
## Optics — spectral orrery

149 lenses, 32283 photons. Mean frame time (ms): 4.638 without optics, 10.495 with optics. Photon generation (µs): 1990.37 scalar, 662.95 four lanes, 291.54 widest lanes.


## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.508 | 27.389 | 27.767 | -- | -- | -- | -- | -- | -- | 24.21 | -- | 24.36 | 35.9 |
| 1: CSM Uncached | 5.464 | 44.335 | 45.273 | 5.21 | -- | -- | -- | -- | -- | 31.73 | -- | 37.08 | 22.3 |
| 1+2: CSM + Shadow Cache | 1.916 | 38.627 | 39.077 | 0.75 | -- | -- | -- | -- | -- | 34.18 | -- | 35.02 | 25.6 |
| 1-3: + HDR + Prepass Split | 1.731 | 16.848 | 17.613 | 0.74 | 8.42 | -- | -- | -- | -- | 2.60 | 0.50 | 13.44 | 58.2 |
| 1-5: + GTAO/Bent + Contact | 1.731 | 19.141 | 19.933 | 0.74 | 8.47 | -- | 1.32 | 0.49 | -- | 2.83 | 0.50 | 15.54 | 51.4 |
| 1-6: All enabled stages | 1.852 | 19.372 | 19.853 | 0.75 | 8.47 | -- | 1.32 | 0.49 | -- | 2.84 | 0.50 | 15.58 | 51.1 |
| Sunset: + Haze + Shafts | 1.883 | 23.620 | 24.325 | 0.75 | 8.42 | -- | 1.32 | 0.49 | 1.93 | 5.03 | 0.52 | 19.66 | 41.8 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 143792 | 1.905 | 24.291 | 24.732 | 0.75 | 9.69 | -- | 1.97 | 5.10 | 20.53 | 40.7 | -- |
| ab: no retained table | 7792480 | 6.691 | 29.774 | 30.749 | 0.75 | 9.70 | -- | 1.96 | 5.09 | 20.57 | 33.3 | -- |
| ab: 512 mesh edits/frame | 302128 | 2.352 | 24.886 | 25.367 | 0.74 | 9.83 | -- | 1.97 | 5.12 | 20.59 | 39.7 | -- |
| ab: clusters | 143792 | 1.917 | 23.872 | 24.596 | 0.74 | 9.17 | 0.14 | 1.97 | 5.06 | 20.07 | 41.3 | -- |
| ab: clusters + occlusion | 143792 | 1.905 | 23.746 | 24.584 | 0.75 | 8.48 | 0.52 | 1.97 | 5.04 | 19.82 | 41.2 | 4241/15703 |

### Garden CPU & SIMD Micro-benchmarks (97406 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.661 ms | 0.095 ms | 6.97x |
| `simd::cull_boxes_slabs` (4x) | 1.299 ms | 0.177 ms | 7.36x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 2.509 ms | 0.112 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.196 ms | 1.301 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 7.55 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 1287.2 | 4.25x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 5470.8 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 5291.2 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 91890.8 | Naga IR + binding/layout check |

| Pipeline (97406 meshes, 12825 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 20215 | 3.657 | 107.484 | 108.190 | 9.19 | 9.3 |
| shader: runtime GLSL #450 | 5470.8 | 16550 | 3.685 | 106.500 | 107.087 | 8.29 | 9.4 |
| shader: runtime TSL NodeMaterial | 1287.2 | 7820 | 3.635 | 108.267 | 108.970 | 9.64 | 9.2 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 42.34 dB**, mean channel diff **0.8546 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **2724 ms** (8118 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.188 | 22.102 | 28.122 | 5.32 | 8.75 | -- | 3.90 | 20.20 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.189 | 22.149 | 27.990 | 5.34 | 8.74 | -- | 3.90 | 20.19 |
| clusters | 4500000 | 0/35157 | 0 | -- | 0.142 | 11.268 | 12.697 | 0.41 | 2.84 | 0.42 | 3.94 | 9.73 |
| clusters + occlusion | 4500000 | 0/35157 | 0 | 604/2455 (e1678 l35) | 0.168 | 11.445 | 13.057 | 0.41 | 2.46 | 0.62 | 3.93 | 9.58 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.044 | 0.025 | 1.80x | 0.040 |
| 62500 | 0.083 | 0.069 | 1.20x | 0.052 |
| 140625 | 0.308 | 0.109 | 2.81x | 0.094 |

## Terrain Clusters (No Shadows / Main View) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **2734 ms** (8118 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.178 | 17.204 | 18.062 | 0.27 | 8.82 | -- | 4.21 | 15.49 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.174 | 17.336 | 18.156 | 0.27 | 8.81 | -- | 4.24 | 15.55 |
| clusters | 4500000 | 0/35157 | 0 | -- | 0.131 | 11.202 | 12.686 | 0.26 | 2.81 | 0.42 | 4.13 | 9.63 |
| clusters + occlusion | 4500000 | 0/35157 | 0 | 604/2455 (e1678 l35) | 0.214 | 11.496 | 12.300 | 0.27 | 2.52 | 0.64 | 3.97 | 9.46 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.047 | 0.033 | 1.43x | 0.043 |
| 62500 | 0.085 | 0.064 | 1.33x | 0.058 |
| 140625 | 0.308 | 0.130 | 2.38x | 0.102 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.79 | 11.00 | 91.1 | -- | -- | 4.11 | 9.52 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.76 | 11.80 | 83.6 | -- | -- | 5.08 | 10.42 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.60 | 11.99 | 83.6 | -- | -- | 5.16 | 10.45 | 0 | 0 |
| 3: Analytic Local Fog | 0.89 | 12.98 | 77.7 | -- | -- | 6.09 | 11.43 | 6 | 0 |
| 4: CSM God-Rays + JBU | 1.09 | 17.25 | 58.2 | 4.22 | -- | 5.45 | 15.11 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 1.02 | 13.70 | 73.6 | -- | 1.09 | 5.26 | 11.73 | 6 | 230400 |
| 6: All 5 Combined | 1.14 | 14.29 | 69.9 | 0.18 | 1.09 | 5.34 | 12.08 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 5.033 | 1.362 | 3.70x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 86.459 | 17.204 | 5.03x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.128 | 0.069 | 1.84x |
| Froxel `phi1(-u)` Integration (80x45x64) | 3.621 | 0.335 | 10.81x |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 60

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.82 | 12.25 | 0.00 | 0.00 |
| Clean | 1.44 | 15.46 | 0.61 | 3.21 |
| Bodycam | 1.43 | 16.25 | 0.61 | 4.00 |
| Rain | 1.40 | 16.61 | 0.58 | 4.36 |
| Underwater | 1.44 | 16.53 | 0.62 | 4.29 |
| Spatial | 1.14 | 12.94 | 0.32 | 0.69 |
| TAA | 1.17 | 14.38 | 0.35 | 2.13 |
| TAA + vectors | 1.22 | 14.42 | 0.40 | 2.17 |
| TAAU 67% | 0.64 | 7.96 | -0.18 | -4.29 |
| Dynamic 2.5ms | 0.67 | 6.49 | -0.16 | -5.76 |
| TAA + SSR | 1.26 | 16.27 | 0.44 | 4.02 |

## Baked light (1280x720)

480 frames each. Bake: 281.6 ms.

| GPU median (ms) | Prepass | Lighting | Total |
| --- | ---: | ---: | ---: |
| Live | 0.859 | 2.630 | 5.321 |
| Baked | 1.059 | 3.208 | 6.114 |

## Surface shader (1280x720)

480 frames each. Shader compilation: 121.1 ms.

| GPU median (ms) | Prepass | Lighting | Total |
| --- | ---: | ---: | ---: |
| Plain material | 1.293 | 3.700 | 7.152 |
| Surface function | 1.313 | 4.043 | 7.524 |

## `gameplay`

| Field | Value |
| --- | ---: |
| `gameplay.frames` | `90` |
| `gameplay.wall_ms` | `0.20481575555555556` |

## `garden`

| Field | Value |
| --- | ---: |
| `garden.ab_features[0].cluster_ranges` | `0` |
| `garden.ab_features[0].clusters_total` | `0` |
| `garden.ab_features[0].clusters_visible` | `0` |
| `garden.ab_features[0].cpu_ms_p95` | `2.194` |
| `garden.ab_features[0].fading_meshes` | `1909` |
| `garden.ab_features[0].features.camera_move` | `false` |
| `garden.ab_features[0].features.clustered_shadows` | `true` |
| `garden.ab_features[0].features.clusters` | `false` |
| `garden.ab_features[0].features.edge_aa` | `true` |
| `garden.ab_features[0].features.edit_meshes` | `0` |
| `garden.ab_features[0].features.frozen` | `false` |
| `garden.ab_features[0].features.occlusion` | `false` |
| `garden.ab_features[0].features.receiver_culling` | `true` |
| `garden.ab_features[0].features.retained_table` | `true` |
| `garden.ab_features[0].frames` | `90` |
| `garden.ab_features[0].geometry.evicted_groups` | `0` |
| `garden.ab_features[0].geometry.gpu_ms_p50` | `9.694` |
| `garden.ab_features[0].geometry.gpu_ms_p95` | `10.031` |
| `garden.ab_features[0].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[0].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[0].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[0].geometry.streamed_bytes` | `0` |
| `garden.ab_features[0].gpu_ms_p50.contact` | `0.486` |
| `garden.ab_features[0].gpu_ms_p50.gtao` | `1.328` |
| `garden.ab_features[0].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[0].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[0].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[0].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[0].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[0].gpu_ms_p50.tonemap` | `0.512` |
| `garden.ab_features[0].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[0].movable_shadow_instances` | `339` |
| `garden.ab_features[0].movable_updates[0]` | `90` |
| `garden.ab_features[0].movable_updates[1]` | `90` |
| `garden.ab_features[0].movable_updates[2]` | `45` |
| `garden.ab_features[0].movable_updates[3]` | `45` |
| `garden.ab_features[0].occlusion_stats.candidates` | `0` |
| `garden.ab_features[0].occlusion_stats.early_drawn` | `0` |
| `garden.ab_features[0].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[0].occlusion_stats.skipped` | `0` |
| `garden.ab_features[0].shadow_ms_mean` | `0.704` |
| `garden.ab_features[0].shadow_ms_p95` | `0.949` |
| `garden.ab_features[0].stages_mask` | `767` |
| `garden.ab_features[0].static_rebuilds[0]` | `0` |
| `garden.ab_features[0].static_rebuilds[1]` | `0` |
| `garden.ab_features[0].static_rebuilds[2]` | `0` |
| `garden.ab_features[0].static_rebuilds[3]` | `0` |
| `garden.ab_features[0].total_meshes` | `97406` |
| `garden.ab_features[0].triangles` | `2384432` |
| `garden.ab_features[0].updated_movable_layers` | `3` |
| `garden.ab_features[0].visible_meshes` | `12825` |
| `garden.ab_features[0].warmup` | `30` |
| `garden.ab_features[1].cluster_ranges` | `0` |
| `garden.ab_features[1].clusters_total` | `0` |
| `garden.ab_features[1].clusters_visible` | `0` |
| `garden.ab_features[1].cpu_ms_p95` | `7.68` |
| `garden.ab_features[1].fading_meshes` | `1909` |
| `garden.ab_features[1].features.camera_move` | `false` |
| `garden.ab_features[1].features.clustered_shadows` | `true` |
| `garden.ab_features[1].features.clusters` | `false` |
| `garden.ab_features[1].features.edge_aa` | `true` |
| `garden.ab_features[1].features.edit_meshes` | `0` |
| `garden.ab_features[1].features.frozen` | `false` |
| `garden.ab_features[1].features.occlusion` | `false` |
| `garden.ab_features[1].features.receiver_culling` | `true` |
| `garden.ab_features[1].features.retained_table` | `false` |
| `garden.ab_features[1].frames` | `90` |
| `garden.ab_features[1].geometry.evicted_groups` | `0` |
| `garden.ab_features[1].geometry.gpu_ms_p50` | `9.697` |
| `garden.ab_features[1].geometry.gpu_ms_p95` | `10.175` |
| `garden.ab_features[1].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[1].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[1].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[1].geometry.streamed_bytes` | `0` |
| `garden.ab_features[1].gpu_ms_p50.contact` | `0.487` |
| `garden.ab_features[1].gpu_ms_p50.gtao` | `1.325` |
| `garden.ab_features[1].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[1].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[1].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[1].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[1].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[1].gpu_ms_p50.tonemap` | `0.515` |
| `garden.ab_features[1].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[1].movable_shadow_instances` | `339` |
| `garden.ab_features[1].movable_updates[0]` | `90` |
| `garden.ab_features[1].movable_updates[1]` | `90` |
| `garden.ab_features[1].movable_updates[2]` | `45` |
| `garden.ab_features[1].movable_updates[3]` | `45` |
| `garden.ab_features[1].occlusion_stats.candidates` | `0` |
| `garden.ab_features[1].occlusion_stats.early_drawn` | `0` |
| `garden.ab_features[1].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[1].occlusion_stats.skipped` | `0` |
| `garden.ab_features[1].shadow_ms_mean` | `0.695` |
| `garden.ab_features[1].shadow_ms_p95` | `0.913` |
| `garden.ab_features[1].stages_mask` | `767` |
| `garden.ab_features[1].static_rebuilds[0]` | `0` |
| `garden.ab_features[1].static_rebuilds[1]` | `0` |
| `garden.ab_features[1].static_rebuilds[2]` | `0` |
| `garden.ab_features[1].static_rebuilds[3]` | `0` |
| `garden.ab_features[1].total_meshes` | `97406` |
| `garden.ab_features[1].triangles` | `2384432` |
| `garden.ab_features[1].updated_movable_layers` | `3` |
| `garden.ab_features[1].visible_meshes` | `12825` |
| `garden.ab_features[1].warmup` | `30` |
| `garden.ab_features[2].cluster_ranges` | `0` |
| `garden.ab_features[2].clusters_total` | `0` |
| `garden.ab_features[2].clusters_visible` | `0` |
| `garden.ab_features[2].cpu_ms_p95` | `2.699` |
| `garden.ab_features[2].fading_meshes` | `1909` |
| `garden.ab_features[2].features.camera_move` | `false` |
| `garden.ab_features[2].features.clustered_shadows` | `true` |
| `garden.ab_features[2].features.clusters` | `false` |
| `garden.ab_features[2].features.edge_aa` | `true` |
| `garden.ab_features[2].features.edit_meshes` | `512` |
| `garden.ab_features[2].features.frozen` | `false` |
| `garden.ab_features[2].features.occlusion` | `false` |
| `garden.ab_features[2].features.receiver_culling` | `true` |
| `garden.ab_features[2].features.retained_table` | `true` |
| `garden.ab_features[2].frames` | `90` |
| `garden.ab_features[2].geometry.evicted_groups` | `0` |
| `garden.ab_features[2].geometry.gpu_ms_p50` | `9.83` |
| `garden.ab_features[2].geometry.gpu_ms_p95` | `10.12` |
| `garden.ab_features[2].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[2].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[2].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[2].geometry.streamed_bytes` | `0` |
| `garden.ab_features[2].gpu_ms_p50.contact` | `0.487` |
| `garden.ab_features[2].gpu_ms_p50.gtao` | `1.325` |
| `garden.ab_features[2].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[2].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[2].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[2].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[2].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[2].gpu_ms_p50.tonemap` | `0.514` |
| `garden.ab_features[2].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[2].movable_shadow_instances` | `347` |
| `garden.ab_features[2].movable_updates[0]` | `90` |
| `garden.ab_features[2].movable_updates[1]` | `90` |
| `garden.ab_features[2].movable_updates[2]` | `45` |
| `garden.ab_features[2].movable_updates[3]` | `45` |
| `garden.ab_features[2].occlusion_stats.candidates` | `0` |
| `garden.ab_features[2].occlusion_stats.early_drawn` | `0` |
| `garden.ab_features[2].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[2].occlusion_stats.skipped` | `0` |
| `garden.ab_features[2].shadow_ms_mean` | `0.679` |
| `garden.ab_features[2].shadow_ms_p95` | `0.83` |
| `garden.ab_features[2].stages_mask` | `767` |
| `garden.ab_features[2].static_rebuilds[0]` | `0` |
| `garden.ab_features[2].static_rebuilds[1]` | `0` |
| `garden.ab_features[2].static_rebuilds[2]` | `0` |
| `garden.ab_features[2].static_rebuilds[3]` | `0` |
| `garden.ab_features[2].total_meshes` | `97406` |
| `garden.ab_features[2].triangles` | `2384432` |
| `garden.ab_features[2].updated_movable_layers` | `3` |
| `garden.ab_features[2].visible_meshes` | `12825` |
| `garden.ab_features[2].warmup` | `30` |
| `garden.ab_features[3].cluster_ranges` | `0` |
| `garden.ab_features[3].clusters_total` | `4751` |
| `garden.ab_features[3].clusters_visible` | `0` |
| `garden.ab_features[3].cpu_ms_p95` | `2.253` |
| `garden.ab_features[3].fading_meshes` | `1909` |
| `garden.ab_features[3].features.camera_move` | `false` |
| `garden.ab_features[3].features.clustered_shadows` | `true` |
| `garden.ab_features[3].features.clusters` | `true` |
| `garden.ab_features[3].features.edge_aa` | `true` |
| `garden.ab_features[3].features.edit_meshes` | `0` |
| `garden.ab_features[3].features.frozen` | `false` |
| `garden.ab_features[3].features.occlusion` | `false` |
| `garden.ab_features[3].features.receiver_culling` | `true` |
| `garden.ab_features[3].features.retained_table` | `true` |
| `garden.ab_features[3].frames` | `90` |
| `garden.ab_features[3].geometry.evicted_groups` | `0` |
| `garden.ab_features[3].geometry.gpu_ms_p50` | `9.321` |
| `garden.ab_features[3].geometry.gpu_ms_p95` | `9.888` |
| `garden.ab_features[3].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[3].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[3].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[3].geometry.streamed_bytes` | `0` |
| `garden.ab_features[3].gpu_ms_p50.contact` | `0.488` |
| `garden.ab_features[3].gpu_ms_p50.gtao` | `1.326` |
| `garden.ab_features[3].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[3].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[3].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[3].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[3].gpu_ms_p50.tonemap` | `0.512` |
| `garden.ab_features[3].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[3].movable_shadow_instances` | `339` |
| `garden.ab_features[3].movable_updates[0]` | `90` |
| `garden.ab_features[3].movable_updates[1]` | `90` |
| `garden.ab_features[3].movable_updates[2]` | `45` |
| `garden.ab_features[3].movable_updates[3]` | `45` |
| `garden.ab_features[3].occlusion_stats.candidates` | `0` |
| `garden.ab_features[3].occlusion_stats.early_drawn` | `0` |
| `garden.ab_features[3].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[3].occlusion_stats.skipped` | `0` |
| `garden.ab_features[3].shadow_ms_mean` | `0.689` |
| `garden.ab_features[3].shadow_ms_p95` | `0.904` |
| `garden.ab_features[3].stages_mask` | `767` |
| `garden.ab_features[3].static_rebuilds[0]` | `0` |
| `garden.ab_features[3].static_rebuilds[1]` | `0` |
| `garden.ab_features[3].static_rebuilds[2]` | `0` |
| `garden.ab_features[3].static_rebuilds[3]` | `0` |
| `garden.ab_features[3].total_meshes` | `97406` |
| `garden.ab_features[3].triangles` | `2384432` |
| `garden.ab_features[3].updated_movable_layers` | `3` |
| `garden.ab_features[3].visible_meshes` | `12825` |
| `garden.ab_features[3].warmup` | `30` |
| `garden.ab_features[4].cluster_ranges` | `0` |
| `garden.ab_features[4].clusters_total` | `4751` |
| `garden.ab_features[4].clusters_visible` | `0` |
| `garden.ab_features[4].cpu_ms_p95` | `2.331` |
| `garden.ab_features[4].fading_meshes` | `1909` |
| `garden.ab_features[4].features.camera_move` | `false` |
| `garden.ab_features[4].features.clustered_shadows` | `true` |
| `garden.ab_features[4].features.clusters` | `true` |
| `garden.ab_features[4].features.edge_aa` | `true` |
| `garden.ab_features[4].features.edit_meshes` | `0` |
| `garden.ab_features[4].features.frozen` | `false` |
| `garden.ab_features[4].features.occlusion` | `true` |
| `garden.ab_features[4].features.receiver_culling` | `true` |
| `garden.ab_features[4].features.retained_table` | `true` |
| `garden.ab_features[4].frames` | `90` |
| `garden.ab_features[4].geometry.evicted_groups` | `0` |
| `garden.ab_features[4].geometry.gpu_ms_p50` | `9.033` |
| `garden.ab_features[4].geometry.gpu_ms_p95` | `9.724` |
| `garden.ab_features[4].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[4].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[4].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[4].geometry.streamed_bytes` | `0` |
| `garden.ab_features[4].gpu_ms_p50.contact` | `0.486` |
| `garden.ab_features[4].gpu_ms_p50.gtao` | `1.331` |
| `garden.ab_features[4].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[4].gpu_ms_p50.tonemap` | `0.512` |
| `garden.ab_features[4].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[4].movable_shadow_instances` | `339` |
| `garden.ab_features[4].movable_updates[0]` | `90` |
| `garden.ab_features[4].movable_updates[1]` | `90` |
| `garden.ab_features[4].movable_updates[2]` | `45` |
| `garden.ab_features[4].movable_updates[3]` | `45` |
| `garden.ab_features[4].occlusion_stats.early_drawn` | `11462` |
| `garden.ab_features[4].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[4].shadow_ms_mean` | `0.709` |
| `garden.ab_features[4].shadow_ms_p95` | `0.889` |
| `garden.ab_features[4].stages_mask` | `767` |
| `garden.ab_features[4].static_rebuilds[0]` | `0` |
| `garden.ab_features[4].static_rebuilds[1]` | `0` |
| `garden.ab_features[4].static_rebuilds[2]` | `0` |
| `garden.ab_features[4].static_rebuilds[3]` | `0` |
| `garden.ab_features[4].total_meshes` | `97406` |
| `garden.ab_features[4].triangles` | `2384432` |
| `garden.ab_features[4].updated_movable_layers` | `3` |
| `garden.ab_features[4].visible_meshes` | `12825` |
| `garden.ab_features[4].warmup` | `30` |
| `garden.stages[0].cluster_ranges` | `0` |
| `garden.stages[0].clusters_total` | `4751` |
| `garden.stages[0].clusters_visible` | `0` |
| `garden.stages[0].cpu_ms_p95` | `1.871` |
| `garden.stages[0].fading_meshes` | `1909` |
| `garden.stages[0].features.camera_move` | `false` |
| `garden.stages[0].features.clustered_shadows` | `true` |
| `garden.stages[0].features.clusters` | `true` |
| `garden.stages[0].features.edge_aa` | `false` |
| `garden.stages[0].features.edit_meshes` | `0` |
| `garden.stages[0].features.frozen` | `false` |
| `garden.stages[0].features.occlusion` | `true` |
| `garden.stages[0].features.receiver_culling` | `true` |
| `garden.stages[0].features.retained_table` | `true` |
| `garden.stages[0].frames` | `90` |
| `garden.stages[0].geometry.evicted_groups` | `0` |
| `garden.stages[0].geometry.gpu_ms_p50` | `null` |
| `garden.stages[0].geometry.gpu_ms_p95` | `null` |
| `garden.stages[0].geometry.peak_resident_bytes` | `1073360` |
| `garden.stages[0].geometry.stream_budget_kb` | `4096` |
| `garden.stages[0].geometry.stream_cap_mb` | `96` |
| `garden.stages[0].geometry.streamed_bytes` | `0` |
| `garden.stages[0].gpu_ms_p50.occlusion_early` | `0.15` |
| `garden.stages[0].gpu_ms_p50.occlusion_late` | `null` |
| `garden.stages[0].gpu_ms_p50.prepass_late` | `null` |
| `garden.stages[0].gpu_ms_p50.pyramid` | `null` |
| `garden.stages[0].lod_fade` | `0.10000000149011612` |
| `garden.stages[0].movable_shadow_instances` | `0` |
| `garden.stages[0].movable_updates[0]` | `0` |
| `garden.stages[0].movable_updates[1]` | `0` |
| `garden.stages[0].movable_updates[2]` | `0` |
| `garden.stages[0].movable_updates[3]` | `0` |
| `garden.stages[0].occlusion_stats.candidates` | `0` |
| `garden.stages[0].occlusion_stats.early_drawn` | `0` |
| `garden.stages[0].occlusion_stats.late_drawn` | `0` |
| `garden.stages[0].occlusion_stats.skipped` | `0` |
| `garden.stages[0].shadow_ms_mean` | `null` |
| `garden.stages[0].shadow_ms_p95` | `null` |
| `garden.stages[0].stages_mask` | `0` |
| `garden.stages[0].static_rebuilds[0]` | `0` |
| `garden.stages[0].static_rebuilds[1]` | `0` |
| `garden.stages[0].static_rebuilds[2]` | `0` |
| `garden.stages[0].static_rebuilds[3]` | `0` |
| `garden.stages[0].total_meshes` | `97406` |
| `garden.stages[0].triangles` | `2384432` |
| `garden.stages[0].updated_movable_layers` | `0` |
| `garden.stages[0].uploaded_bytes` | `143792` |
| `garden.stages[0].visible_meshes` | `12825` |
| `garden.stages[0].warmup` | `30` |
| `garden.stages[1].cluster_ranges` | `0` |
| `garden.stages[1].clusters_total` | `4751` |
| `garden.stages[1].clusters_visible` | `0` |
| `garden.stages[1].cpu_ms_p95` | `5.992` |
| `garden.stages[1].fading_meshes` | `1909` |
| `garden.stages[1].features.camera_move` | `false` |
| `garden.stages[1].features.clustered_shadows` | `true` |
| `garden.stages[1].features.clusters` | `true` |
| `garden.stages[1].features.edge_aa` | `false` |
| `garden.stages[1].features.edit_meshes` | `0` |
| `garden.stages[1].features.frozen` | `false` |
| `garden.stages[1].features.occlusion` | `true` |
| `garden.stages[1].features.receiver_culling` | `true` |
| `garden.stages[1].features.retained_table` | `true` |
| `garden.stages[1].frames` | `90` |
| `garden.stages[1].geometry.evicted_groups` | `0` |
| `garden.stages[1].geometry.gpu_ms_p50` | `null` |
| `garden.stages[1].geometry.gpu_ms_p95` | `null` |
| `garden.stages[1].geometry.peak_resident_bytes` | `1073360` |
| `garden.stages[1].geometry.stream_budget_kb` | `4096` |
| `garden.stages[1].geometry.stream_cap_mb` | `96` |
| `garden.stages[1].geometry.streamed_bytes` | `0` |
| `garden.stages[1].gpu_ms_p50.occlusion_early` | `0.138` |
| `garden.stages[1].gpu_ms_p50.occlusion_late` | `null` |
| `garden.stages[1].gpu_ms_p50.prepass_late` | `null` |
| `garden.stages[1].gpu_ms_p50.pyramid` | `null` |
| `garden.stages[1].lod_fade` | `0.10000000149011612` |
| `garden.stages[1].movable_shadow_instances` | `26882` |
| `garden.stages[1].movable_updates[0]` | `90` |
| `garden.stages[1].movable_updates[1]` | `90` |
| `garden.stages[1].movable_updates[2]` | `90` |
| `garden.stages[1].movable_updates[3]` | `90` |
| `garden.stages[1].occlusion_stats.candidates` | `0` |
| `garden.stages[1].occlusion_stats.early_drawn` | `0` |
| `garden.stages[1].occlusion_stats.late_drawn` | `0` |
| `garden.stages[1].occlusion_stats.skipped` | `0` |
| `garden.stages[1].shadow_ms_mean` | `5.311` |
| `garden.stages[1].shadow_ms_p95` | `5.769` |
| `garden.stages[1].stages_mask` | `1` |
| `garden.stages[1].static_rebuilds[0]` | `0` |
| `garden.stages[1].static_rebuilds[1]` | `0` |
| `garden.stages[1].static_rebuilds[2]` | `0` |
| `garden.stages[1].static_rebuilds[3]` | `0` |
| `garden.stages[1].total_meshes` | `97406` |
| `garden.stages[1].triangles` | `2384432` |
| `garden.stages[1].updated_movable_layers` | `4` |
| `garden.stages[1].uploaded_bytes` | `143792` |
| `garden.stages[1].visible_meshes` | `12825` |
| `garden.stages[1].warmup` | `30` |
| `garden.stages[2].cluster_ranges` | `0` |
| `garden.stages[2].clusters_total` | `4751` |
| `garden.stages[2].clusters_visible` | `0` |
| `garden.stages[2].cpu_ms_p95` | `2.227` |
| `garden.stages[2].fading_meshes` | `1909` |
| `garden.stages[2].features.camera_move` | `false` |
| `garden.stages[2].features.clustered_shadows` | `true` |
| `garden.stages[2].features.clusters` | `true` |
| `garden.stages[2].features.edge_aa` | `false` |
| `garden.stages[2].features.edit_meshes` | `0` |
| `garden.stages[2].features.frozen` | `false` |
| `garden.stages[2].features.occlusion` | `true` |
| `garden.stages[2].features.receiver_culling` | `true` |
| `garden.stages[2].features.retained_table` | `true` |
| `garden.stages[2].frames` | `90` |
| `garden.stages[2].geometry.evicted_groups` | `0` |
| `garden.stages[2].geometry.gpu_ms_p50` | `null` |
| `garden.stages[2].geometry.gpu_ms_p95` | `null` |
| `garden.stages[2].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[2].geometry.stream_budget_kb` | `4096` |
| `garden.stages[2].geometry.stream_cap_mb` | `96` |
| `garden.stages[2].geometry.streamed_bytes` | `0` |
| `garden.stages[2].gpu_ms_p50.occlusion_early` | `0.143` |
| `garden.stages[2].gpu_ms_p50.occlusion_late` | `null` |
| `garden.stages[2].gpu_ms_p50.prepass_late` | `null` |
| `garden.stages[2].gpu_ms_p50.pyramid` | `null` |
| `garden.stages[2].lod_fade` | `0.10000000149011612` |
| `garden.stages[2].movable_shadow_instances` | `339` |
| `garden.stages[2].movable_updates[0]` | `90` |
| `garden.stages[2].movable_updates[1]` | `90` |
| `garden.stages[2].movable_updates[2]` | `45` |
| `garden.stages[2].movable_updates[3]` | `45` |
| `garden.stages[2].occlusion_stats.candidates` | `0` |
| `garden.stages[2].occlusion_stats.early_drawn` | `0` |
| `garden.stages[2].occlusion_stats.late_drawn` | `0` |
| `garden.stages[2].occlusion_stats.skipped` | `0` |
| `garden.stages[2].shadow_ms_mean` | `0.716` |
| `garden.stages[2].shadow_ms_p95` | `0.929` |
| `garden.stages[2].stages_mask` | `3` |
| `garden.stages[2].static_rebuilds[0]` | `0` |
| `garden.stages[2].static_rebuilds[1]` | `0` |
| `garden.stages[2].static_rebuilds[2]` | `0` |
| `garden.stages[2].static_rebuilds[3]` | `0` |
| `garden.stages[2].total_meshes` | `97406` |
| `garden.stages[2].triangles` | `2384432` |
| `garden.stages[2].updated_movable_layers` | `3` |
| `garden.stages[2].uploaded_bytes` | `143792` |
| `garden.stages[2].visible_meshes` | `12825` |
| `garden.stages[2].warmup` | `30` |
| `garden.stages[3].cluster_ranges` | `0` |
| `garden.stages[3].clusters_total` | `4751` |
| `garden.stages[3].clusters_visible` | `0` |
| `garden.stages[3].cpu_ms_p95` | `2.133` |
| `garden.stages[3].fading_meshes` | `1909` |
| `garden.stages[3].features.camera_move` | `false` |
| `garden.stages[3].features.clustered_shadows` | `true` |
| `garden.stages[3].features.clusters` | `true` |
| `garden.stages[3].features.edge_aa` | `true` |
| `garden.stages[3].features.edit_meshes` | `0` |
| `garden.stages[3].features.frozen` | `false` |
| `garden.stages[3].features.occlusion` | `true` |
| `garden.stages[3].features.receiver_culling` | `true` |
| `garden.stages[3].features.retained_table` | `true` |
| `garden.stages[3].frames` | `90` |
| `garden.stages[3].geometry.evicted_groups` | `0` |
| `garden.stages[3].geometry.gpu_ms_p50` | `8.956` |
| `garden.stages[3].geometry.gpu_ms_p95` | `9.301` |
| `garden.stages[3].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[3].geometry.stream_budget_kb` | `4096` |
| `garden.stages[3].geometry.stream_cap_mb` | `96` |
| `garden.stages[3].geometry.streamed_bytes` | `0` |
| `garden.stages[3].gpu_ms_p50.occlusion_early` | `0.215` |
| `garden.stages[3].gpu_ms_p50.occlusion_late` | `0.046` |
| `garden.stages[3].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[3].gpu_ms_p50.pyramid` | `0.259` |
| `garden.stages[3].lod_fade` | `0.10000000149011612` |
| `garden.stages[3].movable_shadow_instances` | `339` |
| `garden.stages[3].movable_updates[0]` | `90` |
| `garden.stages[3].movable_updates[1]` | `90` |
| `garden.stages[3].movable_updates[2]` | `45` |
| `garden.stages[3].movable_updates[3]` | `45` |
| `garden.stages[3].occlusion_stats.candidates` | `15703` |
| `garden.stages[3].occlusion_stats.early_drawn` | `11444` |
| `garden.stages[3].occlusion_stats.late_drawn` | `0` |
| `garden.stages[3].occlusion_stats.skipped` | `4259` |
| `garden.stages[3].shadow_ms_mean` | `0.694` |
| `garden.stages[3].shadow_ms_p95` | `0.907` |
| `garden.stages[3].stages_mask` | `7` |
| `garden.stages[3].static_rebuilds[0]` | `0` |
| `garden.stages[3].static_rebuilds[1]` | `0` |
| `garden.stages[3].static_rebuilds[2]` | `0` |
| `garden.stages[3].static_rebuilds[3]` | `0` |
| `garden.stages[3].total_meshes` | `97406` |
| `garden.stages[3].triangles` | `2384432` |
| `garden.stages[3].updated_movable_layers` | `3` |
| `garden.stages[3].uploaded_bytes` | `143792` |
| `garden.stages[3].visible_meshes` | `12825` |
| `garden.stages[3].warmup` | `30` |
| `garden.stages[4].cluster_ranges` | `0` |
| `garden.stages[4].clusters_total` | `4751` |
| `garden.stages[4].clusters_visible` | `0` |
| `garden.stages[4].cpu_ms_p95` | `2.227` |
| `garden.stages[4].fading_meshes` | `1909` |
| `garden.stages[4].features.camera_move` | `false` |
| `garden.stages[4].features.clustered_shadows` | `true` |
| `garden.stages[4].features.clusters` | `true` |
| `garden.stages[4].features.edge_aa` | `true` |
| `garden.stages[4].features.edit_meshes` | `0` |
| `garden.stages[4].features.frozen` | `false` |
| `garden.stages[4].features.occlusion` | `true` |
| `garden.stages[4].features.receiver_culling` | `true` |
| `garden.stages[4].features.retained_table` | `true` |
| `garden.stages[4].frames` | `90` |
| `garden.stages[4].geometry.evicted_groups` | `0` |
| `garden.stages[4].geometry.gpu_ms_p50` | `9.012` |
| `garden.stages[4].geometry.gpu_ms_p95` | `9.401` |
| `garden.stages[4].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[4].geometry.stream_budget_kb` | `4096` |
| `garden.stages[4].geometry.stream_cap_mb` | `96` |
| `garden.stages[4].geometry.streamed_bytes` | `0` |
| `garden.stages[4].gpu_ms_p50.occlusion_early` | `0.217` |
| `garden.stages[4].gpu_ms_p50.occlusion_late` | `0.046` |
| `garden.stages[4].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[4].gpu_ms_p50.pyramid` | `0.258` |
| `garden.stages[4].lod_fade` | `0.10000000149011612` |
| `garden.stages[4].movable_shadow_instances` | `339` |
| `garden.stages[4].movable_updates[0]` | `90` |
| `garden.stages[4].movable_updates[1]` | `90` |
| `garden.stages[4].movable_updates[2]` | `45` |
| `garden.stages[4].movable_updates[3]` | `45` |
| `garden.stages[4].occlusion_stats.candidates` | `15703` |
| `garden.stages[4].occlusion_stats.early_drawn` | `11463` |
| `garden.stages[4].occlusion_stats.late_drawn` | `0` |
| `garden.stages[4].occlusion_stats.skipped` | `4240` |
| `garden.stages[4].shadow_ms_mean` | `0.696` |
| `garden.stages[4].shadow_ms_p95` | `0.909` |
| `garden.stages[4].stages_mask` | `63` |
| `garden.stages[4].static_rebuilds[0]` | `0` |
| `garden.stages[4].static_rebuilds[1]` | `0` |
| `garden.stages[4].static_rebuilds[2]` | `0` |
| `garden.stages[4].static_rebuilds[3]` | `0` |
| `garden.stages[4].total_meshes` | `97406` |
| `garden.stages[4].triangles` | `2384432` |
| `garden.stages[4].updated_movable_layers` | `3` |
| `garden.stages[4].uploaded_bytes` | `143792` |
| `garden.stages[4].visible_meshes` | `12825` |
| `garden.stages[4].warmup` | `30` |
| `garden.stages[5].cluster_ranges` | `0` |
| `garden.stages[5].clusters_total` | `4751` |
| `garden.stages[5].clusters_visible` | `0` |
| `garden.stages[5].cpu_ms_p95` | `2.225` |
| `garden.stages[5].fading_meshes` | `1909` |
| `garden.stages[5].features.camera_move` | `false` |
| `garden.stages[5].features.clustered_shadows` | `true` |
| `garden.stages[5].features.clusters` | `true` |
| `garden.stages[5].features.edge_aa` | `true` |
| `garden.stages[5].features.edit_meshes` | `0` |
| `garden.stages[5].features.frozen` | `false` |
| `garden.stages[5].features.occlusion` | `true` |
| `garden.stages[5].features.receiver_culling` | `true` |
| `garden.stages[5].features.retained_table` | `true` |
| `garden.stages[5].frames` | `90` |
| `garden.stages[5].geometry.evicted_groups` | `0` |
| `garden.stages[5].geometry.gpu_ms_p50` | `9.026` |
| `garden.stages[5].geometry.gpu_ms_p95` | `9.383` |
| `garden.stages[5].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[5].geometry.stream_budget_kb` | `4096` |
| `garden.stages[5].geometry.stream_cap_mb` | `96` |
| `garden.stages[5].geometry.streamed_bytes` | `0` |
| `garden.stages[5].gpu_ms_p50.occlusion_early` | `0.215` |
| `garden.stages[5].gpu_ms_p50.occlusion_late` | `0.046` |
| `garden.stages[5].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[5].gpu_ms_p50.pyramid` | `0.259` |
| `garden.stages[5].lod_fade` | `0.10000000149011612` |
| `garden.stages[5].movable_shadow_instances` | `339` |
| `garden.stages[5].movable_updates[0]` | `90` |
| `garden.stages[5].movable_updates[1]` | `90` |
| `garden.stages[5].movable_updates[2]` | `45` |
| `garden.stages[5].movable_updates[3]` | `45` |
| `garden.stages[5].occlusion_stats.candidates` | `15703` |
| `garden.stages[5].occlusion_stats.early_drawn` | `11463` |
| `garden.stages[5].occlusion_stats.late_drawn` | `0` |
| `garden.stages[5].occlusion_stats.skipped` | `4240` |
| `garden.stages[5].shadow_ms_mean` | `0.699` |
| `garden.stages[5].shadow_ms_p95` | `0.912` |
| `garden.stages[5].stages_mask` | `127` |
| `garden.stages[5].static_rebuilds[0]` | `0` |
| `garden.stages[5].static_rebuilds[1]` | `0` |
| `garden.stages[5].static_rebuilds[2]` | `0` |
| `garden.stages[5].static_rebuilds[3]` | `0` |
| `garden.stages[5].total_meshes` | `97406` |
| `garden.stages[5].triangles` | `2384432` |
| `garden.stages[5].updated_movable_layers` | `3` |
| `garden.stages[5].uploaded_bytes` | `143792` |
| `garden.stages[5].visible_meshes` | `12825` |
| `garden.stages[5].warmup` | `30` |
| `garden.stages[6].cluster_ranges` | `0` |
| `garden.stages[6].clusters_total` | `4751` |
| `garden.stages[6].clusters_visible` | `0` |
| `garden.stages[6].cpu_ms_p95` | `2.232` |
| `garden.stages[6].fading_meshes` | `1909` |
| `garden.stages[6].features.camera_move` | `false` |
| `garden.stages[6].features.clustered_shadows` | `true` |
| `garden.stages[6].features.clusters` | `true` |
| `garden.stages[6].features.edge_aa` | `true` |
| `garden.stages[6].features.edit_meshes` | `0` |
| `garden.stages[6].features.frozen` | `false` |
| `garden.stages[6].features.occlusion` | `true` |
| `garden.stages[6].features.receiver_culling` | `true` |
| `garden.stages[6].features.retained_table` | `true` |
| `garden.stages[6].frames` | `90` |
| `garden.stages[6].geometry.evicted_groups` | `0` |
| `garden.stages[6].geometry.gpu_ms_p50` | `8.967` |
| `garden.stages[6].geometry.gpu_ms_p95` | `9.346` |
| `garden.stages[6].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[6].geometry.stream_budget_kb` | `4096` |
| `garden.stages[6].geometry.stream_cap_mb` | `96` |
| `garden.stages[6].geometry.streamed_bytes` | `0` |
| `garden.stages[6].gpu_ms_p50.occlusion_early` | `0.215` |
| `garden.stages[6].gpu_ms_p50.occlusion_late` | `0.046` |
| `garden.stages[6].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[6].gpu_ms_p50.pyramid` | `0.257` |
| `garden.stages[6].lod_fade` | `0.10000000149011612` |
| `garden.stages[6].movable_shadow_instances` | `339` |
| `garden.stages[6].movable_updates[0]` | `90` |
| `garden.stages[6].movable_updates[1]` | `90` |
| `garden.stages[6].movable_updates[2]` | `45` |
| `garden.stages[6].movable_updates[3]` | `45` |
| `garden.stages[6].occlusion_stats.candidates` | `15703` |
| `garden.stages[6].occlusion_stats.early_drawn` | `11463` |
| `garden.stages[6].occlusion_stats.late_drawn` | `0` |
| `garden.stages[6].occlusion_stats.skipped` | `4240` |
| `garden.stages[6].shadow_ms_mean` | `0.695` |
| `garden.stages[6].shadow_ms_p95` | `0.871` |
| `garden.stages[6].stages_mask` | `767` |
| `garden.stages[6].static_rebuilds[0]` | `0` |
| `garden.stages[6].static_rebuilds[1]` | `0` |
| `garden.stages[6].static_rebuilds[2]` | `0` |
| `garden.stages[6].static_rebuilds[3]` | `0` |
| `garden.stages[6].total_meshes` | `97406` |
| `garden.stages[6].triangles` | `2384432` |
| `garden.stages[6].updated_movable_layers` | `3` |
| `garden.stages[6].uploaded_bytes` | `143792` |
| `garden.stages[6].visible_meshes` | `12825` |
| `garden.stages[6].warmup` | `30` |

## `metadata`

| Field | Value |
| --- | ---: |
| `metadata.hardware.device_type` | `"IntegratedGpu"` |
| `metadata.hardware.driver` | `"radv (Mesa 26.2.4-1ubuntu1~26.04.1)"` |
| `metadata.hardware.resolution[0]` | `1280` |
| `metadata.hardware.resolution[1]` | `720` |
| `metadata.hardware.slug` | `"amd-radeon-graphics-radv-renoir-vulkan-x86-64"` |

## `optics`

| Field | Value |
| --- | ---: |
| `optics.frames` | `120` |
| `optics.particles` | `96000` |
| `optics.sky` | `"Schwarzschild binary"` |

## `pelagia`

| Field | Value |
| --- | ---: |
| `pelagia.asteroid.injected` | `0` |
| `pelagia.asteroid.parcels` | `0` |
| `pelagia.asteroid.retired` | `0` |
| `pelagia.asteroid.volume` | `395.0102233886719` |
| `pelagia.barrage.in_flight` | `0` |
| `pelagia.dispersal.age` | `0.0` |
| `pelagia.dispersal.penetrating` | `0` |
| `pelagia.dispersal.volume_error_m3` | `0.0` |
| `pelagia.frame_ms.max` | `6.898048` |
| `pelagia.simulation_ms.max` | `2.543999` |
| `pelagia.warmup` | `12` |
| `pelagia.waves_ms.max` | `1.639356` |

## `post`

| Field | Value |
| --- | ---: |
| `post.controlled.resolution[0]` | `1280` |
| `post.controlled.resolution[1]` | `720` |
| `post.rows[0].final_scene_extent[0]` | `1280` |
| `post.rows[0].final_scene_extent[1]` | `720` |
| `post.rows[0].last_resolution_feedback_ms` | `null` |
| `post.rows[1].final_scene_extent[0]` | `1280` |
| `post.rows[1].final_scene_extent[1]` | `720` |
| `post.rows[1].last_resolution_feedback_ms` | `null` |
| `post.rows[2].final_scene_extent[0]` | `1280` |
| `post.rows[2].final_scene_extent[1]` | `720` |
| `post.rows[2].last_resolution_feedback_ms` | `null` |
| `post.rows[3].final_scene_extent[0]` | `1280` |
| `post.rows[3].final_scene_extent[1]` | `720` |
| `post.rows[3].last_resolution_feedback_ms` | `null` |
| `post.rows[4].final_scene_extent[0]` | `1280` |
| `post.rows[4].final_scene_extent[1]` | `720` |
| `post.rows[4].last_resolution_feedback_ms` | `null` |
| `post.rows[5].final_scene_extent[0]` | `1280` |
| `post.rows[5].final_scene_extent[1]` | `720` |
| `post.rows[5].last_resolution_feedback_ms` | `null` |
| `post.rows[6].final_scene_extent[0]` | `1280` |
| `post.rows[6].final_scene_extent[1]` | `720` |
| `post.rows[6].last_resolution_feedback_ms` | `null` |
| `post.rows[7].final_scene_extent[0]` | `1280` |
| `post.rows[7].final_scene_extent[1]` | `720` |
| `post.rows[7].last_resolution_feedback_ms` | `null` |
| `post.rows[8].final_scene_extent[0]` | `853` |
| `post.rows[8].final_scene_extent[1]` | `480` |
| `post.rows[8].last_resolution_feedback_ms` | `null` |
| `post.rows[9].final_scene_extent[0]` | `640` |
| `post.rows[9].final_scene_extent[1]` | `360` |
| `post.rows[9].last_resolution_feedback_ms` | `5.4` |
| `post.rows[10].final_scene_extent[0]` | `1280` |
| `post.rows[10].final_scene_extent[1]` | `720` |
| `post.rows[10].last_resolution_feedback_ms` | `null` |

## `swarm`

| Field | Value |
| --- | ---: |
| `swarm.follow` | `false` |
| `swarm.hud` | `true` |
| `swarm.individual.activity` | `"FIND POLLEN"` |
| `swarm.individual.choices` | `6` |
| `swarm.individual.energy` | `0.33780258893966675` |
| `swarm.individual.id` | `0` |
| `swarm.individual.missions` | `0` |
| `swarm.individual.name` | `"DUNE"` |
| `swarm.individual.size` | `0.8003162741661072` |
| `swarm.individual.species` | `0` |
| `swarm.lifetime_choices` | `782106` |
| `swarm.lifetime_missions` | `110244` |
| `swarm.population.dune` | `52409` |
| `swarm.population.glass` | `32747` |
| `swarm.population.spark` | `18643` |
| `swarm.population.stag` | `11065` |
| `swarm.population.tiger` | `15154` |
| `swarm.population.titan` | `1054` |
| `swarm.visible` | `2399` |
| `swarm.warmup` | `12` |
| `swarm.zoom` | `1.0` |

## `terrain_no_shadows`

| Field | Value |
| --- | ---: |
| `terrain_no_shadows.cluster_micro[0].simd_level` | `"AVX2 x8"` |
| `terrain_no_shadows.cluster_micro[1].simd_level` | `"AVX2 x8"` |
| `terrain_no_shadows.cluster_micro[2].simd_level` | `"AVX2 x8"` |
| `terrain_no_shadows.cluster_triangles` | `128` |
| `terrain_no_shadows.modes[0].cpu_ms_p95` | `0.258` |
| `terrain_no_shadows.modes[0].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[0].features.clusters` | `false` |
| `terrain_no_shadows.modes[0].features.occlusion` | `false` |
| `terrain_no_shadows.modes[0].features.retained_table` | `true` |
| `terrain_no_shadows.modes[0].features.shadows` | `false` |
| `terrain_no_shadows.modes[0].frames` | `120` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.contact` | `0.572` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.gtao` | `1.568` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.prepass_late` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.pyramid` | `null` |
| `terrain_no_shadows.modes[0].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[0].occlusion_stats.candidates` | `0` |
| `terrain_no_shadows.modes[0].occlusion_stats.early_drawn` | `0` |
| `terrain_no_shadows.modes[0].occlusion_stats.late_drawn` | `0` |
| `terrain_no_shadows.modes[0].occlusion_stats.skipped` | `0` |
| `terrain_no_shadows.modes[0].wall_fps` | `57.9` |
| `terrain_no_shadows.modes[0].warmup` | `30` |
| `terrain_no_shadows.modes[1].cpu_ms_p95` | `0.256` |
| `terrain_no_shadows.modes[1].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[1].features.clusters` | `false` |
| `terrain_no_shadows.modes[1].features.occlusion` | `false` |
| `terrain_no_shadows.modes[1].features.retained_table` | `false` |
| `terrain_no_shadows.modes[1].features.shadows` | `false` |
| `terrain_no_shadows.modes[1].frames` | `120` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.contact` | `0.57` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.gtao` | `1.577` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.prepass_late` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.pyramid` | `null` |
| `terrain_no_shadows.modes[1].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[1].occlusion_stats.candidates` | `0` |
| `terrain_no_shadows.modes[1].occlusion_stats.early_drawn` | `0` |
| `terrain_no_shadows.modes[1].occlusion_stats.late_drawn` | `0` |
| `terrain_no_shadows.modes[1].occlusion_stats.skipped` | `0` |
| `terrain_no_shadows.modes[1].wall_fps` | `58.0` |
| `terrain_no_shadows.modes[1].warmup` | `30` |
| `terrain_no_shadows.modes[2].cpu_ms_p95` | `0.275` |
| `terrain_no_shadows.modes[2].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[2].features.clusters` | `true` |
| `terrain_no_shadows.modes[2].features.occlusion` | `false` |
| `terrain_no_shadows.modes[2].features.retained_table` | `true` |
| `terrain_no_shadows.modes[2].features.shadows` | `false` |
| `terrain_no_shadows.modes[2].frames` | `120` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.contact` | `0.568` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.gtao` | `1.43` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.prepass_late` | `null` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.pyramid` | `null` |
| `terrain_no_shadows.modes[2].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[2].occlusion_stats.candidates` | `0` |
| `terrain_no_shadows.modes[2].occlusion_stats.early_drawn` | `0` |
| `terrain_no_shadows.modes[2].occlusion_stats.late_drawn` | `0` |
| `terrain_no_shadows.modes[2].occlusion_stats.skipped` | `0` |
| `terrain_no_shadows.modes[2].wall_fps` | `88.9` |
| `terrain_no_shadows.modes[2].warmup` | `30` |
| `terrain_no_shadows.modes[3].cpu_ms_p95` | `0.297` |
| `terrain_no_shadows.modes[3].features.clustered_shadows` | `true` |
| `terrain_no_shadows.modes[3].features.clusters` | `true` |
| `terrain_no_shadows.modes[3].features.occlusion` | `true` |
| `terrain_no_shadows.modes[3].features.retained_table` | `true` |
| `terrain_no_shadows.modes[3].features.shadows` | `false` |
| `terrain_no_shadows.modes[3].frames` | `120` |
| `terrain_no_shadows.modes[3].gpu_ms_p50.contact` | `0.569` |
| `terrain_no_shadows.modes[3].gpu_ms_p50.gtao` | `1.469` |
| `terrain_no_shadows.modes[3].gpu_ms_p50.tonemap` | `null` |
| `terrain_no_shadows.modes[3].wall_fps` | `86.7` |
| `terrain_no_shadows.modes[3].warmup` | `30` |
| `terrain_no_shadows.shadows` | `false` |

## `terrain_shadows`

| Field | Value |
| --- | ---: |
| `terrain_shadows.cluster_micro[0].simd_level` | `"AVX2 x8"` |
| `terrain_shadows.cluster_micro[1].simd_level` | `"AVX2 x8"` |
| `terrain_shadows.cluster_micro[2].simd_level` | `"AVX2 x8"` |
| `terrain_shadows.cluster_triangles` | `128` |
| `terrain_shadows.modes[0].cpu_ms_p95` | `0.27` |
| `terrain_shadows.modes[0].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[0].features.clusters` | `false` |
| `terrain_shadows.modes[0].features.occlusion` | `false` |
| `terrain_shadows.modes[0].features.retained_table` | `true` |
| `terrain_shadows.modes[0].features.shadows` | `true` |
| `terrain_shadows.modes[0].frames` | `120` |
| `terrain_shadows.modes[0].gpu_ms_p50.contact` | `0.566` |
| `terrain_shadows.modes[0].gpu_ms_p50.gtao` | `1.572` |
| `terrain_shadows.modes[0].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_shadows.modes[0].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_shadows.modes[0].gpu_ms_p50.prepass_late` | `null` |
| `terrain_shadows.modes[0].gpu_ms_p50.pyramid` | `null` |
| `terrain_shadows.modes[0].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[0].occlusion_stats.candidates` | `0` |
| `terrain_shadows.modes[0].occlusion_stats.early_drawn` | `0` |
| `terrain_shadows.modes[0].occlusion_stats.late_drawn` | `0` |
| `terrain_shadows.modes[0].occlusion_stats.skipped` | `0` |
| `terrain_shadows.modes[0].wall_fps` | `43.5` |
| `terrain_shadows.modes[0].warmup` | `30` |
| `terrain_shadows.modes[1].cpu_ms_p95` | `0.285` |
| `terrain_shadows.modes[1].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[1].features.clusters` | `false` |
| `terrain_shadows.modes[1].features.occlusion` | `false` |
| `terrain_shadows.modes[1].features.retained_table` | `false` |
| `terrain_shadows.modes[1].features.shadows` | `true` |
| `terrain_shadows.modes[1].frames` | `120` |
| `terrain_shadows.modes[1].gpu_ms_p50.contact` | `0.572` |
| `terrain_shadows.modes[1].gpu_ms_p50.gtao` | `1.567` |
| `terrain_shadows.modes[1].gpu_ms_p50.occlusion_early` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.prepass_late` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.pyramid` | `null` |
| `terrain_shadows.modes[1].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[1].occlusion_stats.candidates` | `0` |
| `terrain_shadows.modes[1].occlusion_stats.early_drawn` | `0` |
| `terrain_shadows.modes[1].occlusion_stats.late_drawn` | `0` |
| `terrain_shadows.modes[1].occlusion_stats.skipped` | `0` |
| `terrain_shadows.modes[1].wall_fps` | `43.5` |
| `terrain_shadows.modes[1].warmup` | `30` |
| `terrain_shadows.modes[2].cpu_ms_p95` | `0.286` |
| `terrain_shadows.modes[2].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[2].features.clusters` | `true` |
| `terrain_shadows.modes[2].features.occlusion` | `false` |
| `terrain_shadows.modes[2].features.retained_table` | `true` |
| `terrain_shadows.modes[2].features.shadows` | `true` |
| `terrain_shadows.modes[2].frames` | `120` |
| `terrain_shadows.modes[2].gpu_ms_p50.contact` | `0.557` |
| `terrain_shadows.modes[2].gpu_ms_p50.gtao` | `1.464` |
| `terrain_shadows.modes[2].gpu_ms_p50.occlusion_late` | `null` |
| `terrain_shadows.modes[2].gpu_ms_p50.prepass_late` | `null` |
| `terrain_shadows.modes[2].gpu_ms_p50.pyramid` | `null` |
| `terrain_shadows.modes[2].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[2].occlusion_stats.candidates` | `0` |
| `terrain_shadows.modes[2].occlusion_stats.early_drawn` | `0` |
| `terrain_shadows.modes[2].occlusion_stats.late_drawn` | `0` |
| `terrain_shadows.modes[2].occlusion_stats.skipped` | `0` |
| `terrain_shadows.modes[2].wall_fps` | `87.5` |
| `terrain_shadows.modes[2].warmup` | `30` |
| `terrain_shadows.modes[3].cpu_ms_p95` | `0.332` |
| `terrain_shadows.modes[3].features.clustered_shadows` | `true` |
| `terrain_shadows.modes[3].features.clusters` | `true` |
| `terrain_shadows.modes[3].features.occlusion` | `true` |
| `terrain_shadows.modes[3].features.retained_table` | `true` |
| `terrain_shadows.modes[3].features.shadows` | `true` |
| `terrain_shadows.modes[3].frames` | `120` |
| `terrain_shadows.modes[3].gpu_ms_p50.contact` | `0.562` |
| `terrain_shadows.modes[3].gpu_ms_p50.gtao` | `1.446` |
| `terrain_shadows.modes[3].gpu_ms_p50.tonemap` | `null` |
| `terrain_shadows.modes[3].wall_fps` | `86.4` |
| `terrain_shadows.modes[3].warmup` | `30` |
| `terrain_shadows.shadows` | `true` |

## `volumetrics`

| Field | Value |
| --- | ---: |
| `volumetrics.gpu_presets[0].stages_mask` | `127` |
| `volumetrics.gpu_presets[1].stages_mask` | `255` |
| `volumetrics.gpu_presets[2].stages_mask` | `255` |
| `volumetrics.gpu_presets[3].stages_mask` | `511` |
| `volumetrics.gpu_presets[4].stages_mask` | `767` |
| `volumetrics.gpu_presets[5].stages_mask` | `1535` |
| `volumetrics.gpu_presets[6].stages_mask` | `2047` |

## `worms`

| Field | Value |
| --- | ---: |
| `worms.center[0]` | `-2.314058780670166` |
| `worms.center[1]` | `0.7439203262329102` |
| `worms.center[2]` | `-0.6266396045684814` |
| `worms.first_draw_ms` | `16.206355` |
| `worms.hud` | `true` |
| `worms.target[0]` | `-3.450000047683716` |
| `worms.target[1]` | `1.0499999523162842` |
| `worms.target[2]` | `-0.6499999761581421` |
| `worms.warmup` | `12` |
