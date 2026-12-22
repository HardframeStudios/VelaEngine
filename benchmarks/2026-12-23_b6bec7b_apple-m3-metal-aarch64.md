# Vela Benchmark Results (2026-12-23 · `b6bec7b`)

| Field | Value |
| --- | --- |
| Date | `2026-12-23` |
| Commit | `b6bec7b` (`b6bec7b778def4a2e442f425c17fb08969a32658c5e0020768f23c9524af5a34`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | Per workload (headless offscreen) |

## Shader gallery (60 frames, GPU timestamp)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 1.0603 | 1.4806 |
| Textured atmosphere | 0.7350 | 0.8457 |
| Runtime GLSL #version 450 | 0.7239 | 0.7995 |
| Runtime TSL NodeMaterial | 0.7783 | 0.8286 |

## Animation (12 joints, 4753 vertices, 960x540)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 321.70 |
| Quarter rate + palette | 91.85 |
| Culled clock | 7.02 |

GPU skinning + render (wall, 120 frames): 0.330 ms/frame

## Animation + lit TAA (12 joints, 4753 vertices, 960x540)

| CPU workload | ns / update |
| --- | ---: |
| Full pose + palette | 315.68 |
| Quarter rate + palette | 89.71 |
| Culled clock | 7.05 |

GPU skinning + render (wall, 120 frames): 0.927 ms/frame

## Pelagia — DRIFT (1600x900)

180 frames, 13000 live particles at end. One fixed tick per frame, including GPU completion for full frames.

| Workload | Mean (ms) | p95 (ms) |
| --- | ---: | ---: |
| Radial free surface | 0.3346 | 0.4259 |
| Coupled simulation | 0.4347 | 0.5406 |
| Full frame | 2.5555 | 3.3528 |

0 detonations, 0 missile misses, 0 ejected parcels, 0 peak liquid parcels.

0 core hits, 0 bulk water parcels, 0.000 J/kg primary expansion.

24578 surface nodes, 0 hits, 0 misses, 0 liquid parcels merged. Full frame includes surface reconstruction.

## Worms — containment (1600x900)

600 worms, 8400 beads, 180 frames. One fixed tick per frame; full frame waits for GPU completion. 129199 candidate pairs/tick (mean).

| Workload | Mean | p95 |
| --- | ---: | ---: |
| Simulation | 1.942 ms | 2.302 ms |
| Full frame | 5.885 ms | 8.274 ms |

## Elytra — planetary swarm (1600x900)

131072 beetles, 4098 navigation cells, 180 frames, up to 8 CPU workers. One fixed tick per frame. Wall samples include GPU completion.

| Workload | Mean | p95 |
| --- | ---: | ---: |
| Simulation | 1.999 ms | 2.345 ms |
| Full frame | 4.606 ms | 5.249 ms |

65.56 million agent updates/s (simulation only). 9880 pickups, 8159 deliveries, 2842882 pursuit decisions and 15 route-field rebuilds.

## UI studio (1200x760)

70 nodes, 20 controls, 1216 quads in the final draw. Build, input and HUD encoding including landscape (last 120 frames): 17.45 us mean, 19.75 us p95. End to end: 0.403 ms/frame over 180 frames.

## Gameplay (1100x640)

A* route (78 expanded): 2238.34 ns. Nearest of 4099 targets: 669.66 ns SIMD, 4458.38 ns scalar.

Median ns/tick (7 × 200,000 ticks): steering 4.85 from rest, 8.73 moving. UI tap including input and layout: 24.92 for 2 buttons / 1 action, 112.55 for 16 buttons / 16 actions.

UI label measurement (median ns): 7.34 short, 12.71 256-byte, 19.17 multiline.

## Luna — Soviet lunar EVA (1440x810)

120 frames, 768 GPU particles: 2.773 ms/frame. Spatial queries against 4096 boxes.

| Workload | ns / query |
| --- | ---: |
| Scalar box packet | 3.19 |
| SIMD box packet | 1.82 |
| Linear overlap | 7363.57 |
| BVH overlap | 55.33 |
| Nearest ray | 125.50 |
| Capsule sweep | 72.03 |
| Grounded character tick | 121.10 |
## Optics — spectral orrery

149 lenses, 32283 photons. Mean frame time (ms): 1.412 without optics, 3.339 with optics. Photon generation (µs): 1178.48 scalar, 847.01 four lanes, 847.01 widest lanes.


## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 0.350 | 8.038 | 12.234 | -- | -- | -- | -- | -- | -- | 6.82 | -- | 0.06 | 115.6 |
| 1: CSM Uncached | 2.098 | 12.673 | 13.411 | 2.61 | -- | -- | -- | -- | -- | 8.40 | -- | 2.07 | 78.0 |
| 1+2: CSM + Shadow Cache | 0.420 | 9.921 | 10.663 | 0.21 | -- | -- | -- | -- | -- | 8.55 | -- | 0.21 | 99.1 |
| 1-3: + HDR + Prepass Split | 0.435 | 5.394 | 6.025 | 0.21 | 3.16 | -- | -- | -- | -- | 0.46 | -- | 4.03 | 179.9 |
| 1-5: + GTAO/Bent + Contact | 0.476 | 6.454 | 7.080 | 0.22 | 3.18 | -- | 0.79 | 0.55 | -- | 2.71 | 3.42 | 4.84 | 151.2 |
| 1-6: All enabled stages | 0.451 | 6.376 | 6.880 | 0.22 | 3.17 | -- | 0.79 | 0.55 | -- | 2.70 | -- | 4.83 | 154.1 |
| Sunset: + Haze + Shafts | 0.457 | 7.925 | 8.451 | 0.23 | 3.17 | -- | 0.79 | 0.53 | 1.05 | 4.22 | 4.46 | 6.36 | 123.8 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 102832 | 0.518 | 9.043 | 10.980 | 0.22 | 3.64 | -- | 1.07 | 4.42 | 6.67 | 108.0 | -- |
| ab: no retained table | 7751520 | 1.829 | 10.258 | 12.214 | 1.69 | 3.68 | -- | 0.95 | 4.49 | 6.83 | 94.4 | -- |
| ab: 512 mesh edits/frame | 250624 | 0.544 | 8.485 | 9.052 | 0.22 | 3.63 | -- | 1.24 | 4.42 | 6.66 | 117.1 | -- |
| ab: clusters | 102832 | 0.440 | 8.211 | 8.539 | 0.22 | 3.35 | 0.06 | 1.03 | 4.37 | 6.60 | 122.2 | -- |
| ab: clusters + occlusion | 102832 | 0.457 | 7.989 | 8.547 | 0.22 | 3.18 | 0.19 | 1.03 | 2.83 | 6.42 | 122.6 | 4239/15699 |

### Garden CPU & SIMD Micro-benchmarks (96894 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.175 ms | 0.072 ms | 2.45x |
| `simd::cull_boxes_slabs` (4x) | 0.583 ms | 0.181 ms | 3.23x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 0.557 ms | 0.020 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.440 ms | 0.450 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 3.54 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 492.1 | 4.21x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 2071.4 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 2205.0 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 29289.8 | Naga IR + binding/layout check |

| Pipeline (96894 meshes, 12825 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 19619 | 5.218 | 80.296 | 81.693 | 9.11 | 12.6 |
| shader: runtime GLSL #450 | 2071.4 | 16550 | 5.384 | 80.593 | 82.106 | 9.09 | 12.4 |
| shader: runtime TSL NodeMaterial | 492.1 | 7820 | 5.616 | 81.075 | 82.331 | 8.70 | 12.3 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 42.34 dB**, mean channel diff **0.8551 / 255**.

## Terrain Clusters (With Shadows) (4500000 tris, 35157 clusters)

Cluster build, DAG included: **1494 ms** (7916 groups).

| Mode | In Frustum | Clusters | Ranges | Skipped (GPU) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Lit | GPU p50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| whole | 4500000 | 0/0 | 0 | -- | 0.042 | 7.537 | 8.780 | 1.88 | 2.85 | -- | 2.86 | 5.86 |
| whole (no retained) | 4500000 | 0/0 | 0 | -- | 0.045 | 7.427 | 8.757 | 1.87 | 2.83 | -- | 2.99 | 5.68 |
| clusters | 4500000 | 0/35157 | 0 | -- | 0.056 | 3.419 | 3.930 | 0.10 | 0.41 | 0.11 | 2.46 | 1.74 |
| clusters + occlusion | 4500000 | 0/35157 | 0 | 613/2547 (e1717 l34) | 0.056 | 3.283 | 3.688 | 0.10 | 0.32 | 0.17 | 2.01 | 1.58 |

### Cluster CPU & SIMD Micro-benchmarks

| Clusters | Xform Scalar (ms) | Xform SIMD (ms) | Speedup | `ClusterCull::run` (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 35157 | 0.037 | 0.036 | 1.02x | 0.017 |
| 62500 | 0.062 | 0.062 | 1.01x | 0.026 |
| 140625 | 0.140 | 0.138 | 1.01x | 0.045 |

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.21 | 3.04 | 292.0 | -- | -- | 2.05 | 1.49 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.18 | 3.30 | 294.4 | -- | -- | 2.15 | 1.45 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.18 | 3.41 | 285.4 | -- | -- | 2.26 | 1.44 | 0 | 0 |
| 3: Analytic Local Fog | 0.19 | 3.53 | 275.1 | -- | -- | 2.54 | 1.44 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.20 | 5.12 | 191.5 | 2.58 | -- | 4.05 | 3.13 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.21 | 3.50 | 279.5 | -- | 1.15 | 2.52 | 1.71 | 6 | 230400 |
| 6: All 5 Combined | 0.21 | 3.58 | 274.7 | 0.06 | 1.14 | 2.84 | 1.77 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`ARM64 NEON`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 2.836 | 1.094 | 2.59x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 41.035 | 25.954 | 1.58x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.083 | 0.044 | 1.88x |
| Froxel `phi1(-u)` Integration (80x45x64) | 1.306 | 0.365 | 3.58x |

## Post-Processing (Controlled A/B)

Scene: volumetrics canyon | Lighting: 6: All 5 Combined | Camera: deterministic gentle pan/yaw toward sun, hero orb, and lanterns | Warmup: 16 | Frames: 60

| Post | Submitted CPU p50 (ms) | Frame Wall p50 (ms) | CPU vs Off (ms) | Frame vs Off (ms) |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.24 | 3.51 | 0.00 | 0.00 |
| Clean | 0.41 | 4.15 | 0.17 | 0.64 |
| Bodycam | 0.41 | 4.30 | 0.17 | 0.80 |
| Rain | 0.41 | 4.58 | 0.18 | 1.07 |
| Underwater | 0.42 | 4.41 | 0.18 | 0.90 |
| Spatial | 0.25 | 3.48 | 0.02 | -0.03 |
| TAA | 0.27 | 3.75 | 0.03 | 0.24 |
