# Vela Benchmark Results (2026-12-28 · `114bf7e`)

| Field | Value |
| --- | --- |
| Date | `2026-12-28` |
| Commit | `114bf7e` (`114bf7e09eec29960e180564ed96e645706e9324bcc1a9257165557839394336`) |
| GPU / Backend | AMD Radeon Graphics (RADV RENOIR) (Vulkan) |
| CPU / OS | AMD Ryzen 7 5800U with Radeon Graphics (16 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 2.023 | 25.107 | 25.684 | -- | -- | -- | -- | -- | -- | 21.46 | -- | 21.62 | 39.3 |
| 1: CSM Uncached | 6.850 | 43.903 | 44.494 | 5.49 | -- | -- | -- | -- | -- | 29.28 | -- | 34.88 | 22.6 |
| 1+2: CSM + Shadow Cache | 2.283 | 36.673 | 36.922 | 0.75 | -- | -- | -- | -- | -- | 31.76 | -- | 32.58 | 27.0 |
| 1-3: + HDR + Prepass Split | 2.001 | 17.517 | 18.267 | 0.74 | 8.55 | -- | -- | -- | -- | 2.63 | 0.50 | 13.52 | 56.0 |
| 1-5: + GTAO/Bent + Contact | 1.937 | 19.703 | 20.294 | 0.75 | 8.44 | -- | 1.28 | 0.49 | -- | 2.68 | 0.50 | 15.46 | 50.2 |
| 1-6: All enabled stages | 1.983 | 19.530 | 20.153 | 0.74 | 8.50 | -- | 1.27 | 0.49 | -- | 2.70 | 0.50 | 15.34 | 50.5 |
| Sunset: + Haze + Shafts | 2.211 | 24.013 | 24.559 | 0.75 | 8.50 | -- | 1.28 | 0.49 | 1.91 | 5.01 | 0.51 | 19.49 | 41.1 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 143792 | 2.091 | 24.371 | 24.760 | 0.75 | 9.60 | -- | 1.94 | 5.00 | 20.26 | 40.6 | -- |
| ab: no retained table | 7792480 | 6.710 | 29.371 | 30.488 | 0.75 | 9.52 | -- | 1.94 | 5.01 | 20.14 | 33.7 | -- |
| ab: 512 mesh edits/frame | 302128 | 2.601 | 24.612 | 25.771 | 0.74 | 9.67 | -- | 1.93 | 5.00 | 20.30 | 39.8 | -- |
| ab: clusters | 143792 | 2.090 | 24.189 | 24.732 | 0.74 | 9.14 | 0.14 | 1.93 | 5.04 | 19.90 | 40.8 | -- |
| ab: clusters + occlusion | 143792 | 2.261 | 24.119 | 24.837 | 0.75 | 8.51 | 0.49 | 1.90 | 4.97 | 19.61 | 40.9 | 4259/15703 |

### Garden CPU & SIMD Micro-benchmarks (97406 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.724 ms | 0.091 ms | 7.96x |
| `simd::cull_boxes_slabs` (4x) | 1.875 ms | 0.221 ms | 8.49x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 2.565 ms | 0.105 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.762 ms | 1.748 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 6.82 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 1729.7 | 3.85x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 6665.2 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 6118.6 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 96579.5 | Naga IR + binding/layout check |

| Pipeline (97406 meshes, 12825 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 20215 | 4.485 | 108.446 | 109.007 | 9.13 | 9.2 |
| shader: runtime GLSL #450 | 6665.2 | 16550 | 4.457 | 107.797 | 108.631 | 8.30 | 9.2 |
| shader: runtime TSL NodeMaterial | 1729.7 | 7820 | 4.537 | 109.133 | 110.303 | 9.60 | 9.1 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 42.34 dB**, mean channel diff **0.8546 / 255**.

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.72 | 10.46 | 94.9 | -- | -- | 4.05 | 9.31 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.69 | 11.59 | 86.3 | -- | -- | 5.21 | 10.37 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.69 | 12.06 | 81.7 | -- | -- | 5.71 | 10.89 | 0 | 0 |
| 3: Analytic Local Fog | 1.05 | 13.73 | 74.3 | -- | -- | 6.45 | 11.70 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.99 | 15.70 | 64.0 | 3.07 | -- | 5.50 | 13.82 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.62 | 12.75 | 78.1 | -- | 1.03 | 5.44 | 11.58 | 6 | 230400 |
| 6: All 5 Combined | 1.23 | 14.05 | 71.6 | 0.18 | 1.03 | 5.29 | 11.79 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 5.663 | 1.230 | 4.61x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 92.043 | 17.400 | 5.29x |
| Height Fog + Per-Ray Inputs (64 camera tiles, 16x16) | 1.683 | 0.330 | 5.11x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.133 | 0.067 | 1.99x |
| LFV 4K Tile Cull (240x135 tiles, 256 vols) | 2.835 | 1.438 | 1.97x |
| Froxel `phi1(-u)` Integration (80x45x64) | 4.204 | 0.351 | 11.98x |

## `garden`

| Field | Value |
| --- | ---: |
| `garden.ab_features[0].cluster_ranges` | `0` |
| `garden.ab_features[0].clusters_total` | `0` |
| `garden.ab_features[0].clusters_visible` | `0` |
| `garden.ab_features[0].cpu_ms_p95` | `2.359` |
| `garden.ab_features[0].fading_meshes` | `1908` |
| `garden.ab_features[0].features.camera_move` | `false` |
| `garden.ab_features[0].features.clustered_shadows` | `true` |
| `garden.ab_features[0].features.clusters` | `false` |
| `garden.ab_features[0].features.edge_aa` | `true` |
| `garden.ab_features[0].features.edit_meshes` | `0` |
| `garden.ab_features[0].features.frozen` | `false` |
| `garden.ab_features[0].features.occlusion` | `false` |
| `garden.ab_features[0].features.receiver_culling` | `true` |
| `garden.ab_features[0].features.retained_table` | `true` |
| `garden.ab_features[0].frames` | `48` |
| `garden.ab_features[0].geometry.batch_build_us_p50` | `null` |
| `garden.ab_features[0].geometry.evicted_groups` | `0` |
| `garden.ab_features[0].geometry.gpu_ms_p50` | `9.599` |
| `garden.ab_features[0].geometry.gpu_ms_p95` | `9.978` |
| `garden.ab_features[0].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[0].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[0].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[0].geometry.streamed_bytes` | `0` |
| `garden.ab_features[0].gpu_ms_p50.contact` | `0.487` |
| `garden.ab_features[0].gpu_ms_p50.gtao` | `1.274` |
| `garden.ab_features[0].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[0].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[0].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[0].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[0].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[0].gpu_ms_p50.tonemap` | `0.516` |
| `garden.ab_features[0].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[0].movable_shadow_instances` | `339` |
| `garden.ab_features[0].movable_updates[0]` | `48` |
| `garden.ab_features[0].movable_updates[1]` | `48` |
| `garden.ab_features[0].movable_updates[2]` | `24` |
| `garden.ab_features[0].movable_updates[3]` | `24` |
| `garden.ab_features[0].occlusion_stats.candidates` | `0` |
| `garden.ab_features[0].occlusion_stats.early_drawn` | `0` |
| `garden.ab_features[0].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[0].occlusion_stats.skipped` | `0` |
| `garden.ab_features[0].shadow_ms_mean` | `0.685` |
| `garden.ab_features[0].shadow_ms_p95` | `0.864` |
| `garden.ab_features[0].stages_mask` | `767` |
| `garden.ab_features[0].static_rebuilds[0]` | `0` |
| `garden.ab_features[0].static_rebuilds[1]` | `0` |
| `garden.ab_features[0].static_rebuilds[2]` | `0` |
| `garden.ab_features[0].static_rebuilds[3]` | `0` |
| `garden.ab_features[0].total_meshes` | `97406` |
| `garden.ab_features[0].triangles` | `2381092` |
| `garden.ab_features[0].updated_movable_layers` | `3` |
| `garden.ab_features[0].visible_meshes` | `12825` |
| `garden.ab_features[0].warmup` | `30` |
| `garden.ab_features[1].cluster_ranges` | `0` |
| `garden.ab_features[1].clusters_total` | `0` |
| `garden.ab_features[1].clusters_visible` | `0` |
| `garden.ab_features[1].cpu_ms_p95` | `7.636` |
| `garden.ab_features[1].fading_meshes` | `1908` |
| `garden.ab_features[1].features.camera_move` | `false` |
| `garden.ab_features[1].features.clustered_shadows` | `true` |
| `garden.ab_features[1].features.clusters` | `false` |
| `garden.ab_features[1].features.edge_aa` | `true` |
| `garden.ab_features[1].features.edit_meshes` | `0` |
| `garden.ab_features[1].features.frozen` | `false` |
| `garden.ab_features[1].features.occlusion` | `false` |
| `garden.ab_features[1].features.receiver_culling` | `true` |
| `garden.ab_features[1].features.retained_table` | `false` |
| `garden.ab_features[1].frames` | `48` |
| `garden.ab_features[1].geometry.batch_build_us_p50` | `null` |
| `garden.ab_features[1].geometry.evicted_groups` | `0` |
| `garden.ab_features[1].geometry.gpu_ms_p50` | `9.519` |
| `garden.ab_features[1].geometry.gpu_ms_p95` | `9.937` |
| `garden.ab_features[1].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[1].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[1].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[1].geometry.streamed_bytes` | `0` |
| `garden.ab_features[1].gpu_ms_p50.contact` | `0.486` |
| `garden.ab_features[1].gpu_ms_p50.gtao` | `1.273` |
| `garden.ab_features[1].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[1].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[1].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[1].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[1].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[1].gpu_ms_p50.tonemap` | `0.515` |
| `garden.ab_features[1].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[1].movable_shadow_instances` | `339` |
| `garden.ab_features[1].movable_updates[0]` | `48` |
| `garden.ab_features[1].movable_updates[1]` | `48` |
| `garden.ab_features[1].movable_updates[2]` | `24` |
| `garden.ab_features[1].movable_updates[3]` | `24` |
| `garden.ab_features[1].occlusion_stats.candidates` | `0` |
| `garden.ab_features[1].occlusion_stats.early_drawn` | `0` |
| `garden.ab_features[1].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[1].occlusion_stats.skipped` | `0` |
| `garden.ab_features[1].shadow_ms_mean` | `0.672` |
| `garden.ab_features[1].shadow_ms_p95` | `0.872` |
| `garden.ab_features[1].stages_mask` | `767` |
| `garden.ab_features[1].static_rebuilds[0]` | `0` |
| `garden.ab_features[1].static_rebuilds[1]` | `0` |
| `garden.ab_features[1].static_rebuilds[2]` | `0` |
| `garden.ab_features[1].static_rebuilds[3]` | `0` |
| `garden.ab_features[1].total_meshes` | `97406` |
| `garden.ab_features[1].triangles` | `2381092` |
| `garden.ab_features[1].updated_movable_layers` | `3` |
| `garden.ab_features[1].visible_meshes` | `12825` |
| `garden.ab_features[1].warmup` | `30` |
| `garden.ab_features[2].cluster_ranges` | `0` |
| `garden.ab_features[2].clusters_total` | `0` |
| `garden.ab_features[2].clusters_visible` | `0` |
| `garden.ab_features[2].cpu_ms_p95` | `3.016` |
| `garden.ab_features[2].fading_meshes` | `1908` |
| `garden.ab_features[2].features.camera_move` | `false` |
| `garden.ab_features[2].features.clustered_shadows` | `true` |
| `garden.ab_features[2].features.clusters` | `false` |
| `garden.ab_features[2].features.edge_aa` | `true` |
| `garden.ab_features[2].features.edit_meshes` | `512` |
| `garden.ab_features[2].features.frozen` | `false` |
| `garden.ab_features[2].features.occlusion` | `false` |
| `garden.ab_features[2].features.receiver_culling` | `true` |
| `garden.ab_features[2].features.retained_table` | `true` |
| `garden.ab_features[2].frames` | `48` |
| `garden.ab_features[2].geometry.batch_build_us_p50` | `null` |
| `garden.ab_features[2].geometry.evicted_groups` | `0` |
| `garden.ab_features[2].geometry.gpu_ms_p50` | `9.668` |
| `garden.ab_features[2].geometry.gpu_ms_p95` | `10.098` |
| `garden.ab_features[2].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[2].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[2].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[2].geometry.streamed_bytes` | `0` |
| `garden.ab_features[2].gpu_ms_p50.contact` | `0.487` |
| `garden.ab_features[2].gpu_ms_p50.gtao` | `1.281` |
| `garden.ab_features[2].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[2].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[2].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[2].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[2].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[2].gpu_ms_p50.tonemap` | `0.515` |
| `garden.ab_features[2].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[2].movable_shadow_instances` | `347` |
| `garden.ab_features[2].movable_updates[0]` | `48` |
| `garden.ab_features[2].movable_updates[1]` | `48` |
| `garden.ab_features[2].movable_updates[2]` | `24` |
| `garden.ab_features[2].movable_updates[3]` | `24` |
| `garden.ab_features[2].occlusion_stats.candidates` | `0` |
| `garden.ab_features[2].occlusion_stats.early_drawn` | `0` |
| `garden.ab_features[2].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[2].occlusion_stats.skipped` | `0` |
| `garden.ab_features[2].shadow_ms_mean` | `0.691` |
| `garden.ab_features[2].shadow_ms_p95` | `0.884` |
| `garden.ab_features[2].stages_mask` | `767` |
| `garden.ab_features[2].static_rebuilds[0]` | `0` |
| `garden.ab_features[2].static_rebuilds[1]` | `0` |
| `garden.ab_features[2].static_rebuilds[2]` | `0` |
| `garden.ab_features[2].static_rebuilds[3]` | `0` |
| `garden.ab_features[2].total_meshes` | `97406` |
| `garden.ab_features[2].triangles` | `2381092` |
| `garden.ab_features[2].updated_movable_layers` | `3` |
| `garden.ab_features[2].visible_meshes` | `12825` |
| `garden.ab_features[2].warmup` | `30` |
| `garden.ab_features[3].cluster_ranges` | `0` |
| `garden.ab_features[3].clusters_total` | `4751` |
| `garden.ab_features[3].clusters_visible` | `0` |
| `garden.ab_features[3].cpu_ms_p95` | `2.444` |
| `garden.ab_features[3].fading_meshes` | `1908` |
| `garden.ab_features[3].features.camera_move` | `false` |
| `garden.ab_features[3].features.clustered_shadows` | `true` |
| `garden.ab_features[3].features.clusters` | `true` |
| `garden.ab_features[3].features.edge_aa` | `true` |
| `garden.ab_features[3].features.edit_meshes` | `0` |
| `garden.ab_features[3].features.frozen` | `false` |
| `garden.ab_features[3].features.occlusion` | `false` |
| `garden.ab_features[3].features.receiver_culling` | `true` |
| `garden.ab_features[3].features.retained_table` | `true` |
| `garden.ab_features[3].frames` | `48` |
| `garden.ab_features[3].geometry.batch_build_us_p50` | `null` |
| `garden.ab_features[3].geometry.evicted_groups` | `0` |
| `garden.ab_features[3].geometry.gpu_ms_p50` | `9.293` |
| `garden.ab_features[3].geometry.gpu_ms_p95` | `9.626` |
| `garden.ab_features[3].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[3].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[3].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[3].geometry.streamed_bytes` | `0` |
| `garden.ab_features[3].gpu_ms_p50.contact` | `0.487` |
| `garden.ab_features[3].gpu_ms_p50.gtao` | `1.275` |
| `garden.ab_features[3].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[3].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[3].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[3].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[3].gpu_ms_p50.tonemap` | `0.514` |
| `garden.ab_features[3].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[3].movable_shadow_instances` | `339` |
| `garden.ab_features[3].movable_updates[0]` | `48` |
| `garden.ab_features[3].movable_updates[1]` | `48` |
| `garden.ab_features[3].movable_updates[2]` | `24` |
| `garden.ab_features[3].movable_updates[3]` | `24` |
| `garden.ab_features[3].occlusion_stats.candidates` | `0` |
| `garden.ab_features[3].occlusion_stats.early_drawn` | `0` |
| `garden.ab_features[3].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[3].occlusion_stats.skipped` | `0` |
| `garden.ab_features[3].shadow_ms_mean` | `0.708` |
| `garden.ab_features[3].shadow_ms_p95` | `0.963` |
| `garden.ab_features[3].stages_mask` | `767` |
| `garden.ab_features[3].static_rebuilds[0]` | `0` |
| `garden.ab_features[3].static_rebuilds[1]` | `0` |
| `garden.ab_features[3].static_rebuilds[2]` | `0` |
| `garden.ab_features[3].static_rebuilds[3]` | `0` |
| `garden.ab_features[3].total_meshes` | `97406` |
| `garden.ab_features[3].triangles` | `2381092` |
| `garden.ab_features[3].updated_movable_layers` | `3` |
| `garden.ab_features[3].visible_meshes` | `12825` |
| `garden.ab_features[3].warmup` | `30` |
| `garden.ab_features[4].cluster_ranges` | `0` |
| `garden.ab_features[4].clusters_total` | `4751` |
| `garden.ab_features[4].clusters_visible` | `0` |
| `garden.ab_features[4].cpu_ms_p95` | `2.478` |
| `garden.ab_features[4].fading_meshes` | `1908` |
| `garden.ab_features[4].features.camera_move` | `false` |
| `garden.ab_features[4].features.clustered_shadows` | `true` |
| `garden.ab_features[4].features.clusters` | `true` |
| `garden.ab_features[4].features.edge_aa` | `true` |
| `garden.ab_features[4].features.edit_meshes` | `0` |
| `garden.ab_features[4].features.frozen` | `false` |
| `garden.ab_features[4].features.occlusion` | `true` |
| `garden.ab_features[4].features.receiver_culling` | `true` |
| `garden.ab_features[4].features.retained_table` | `true` |
| `garden.ab_features[4].frames` | `48` |
| `garden.ab_features[4].geometry.batch_build_us_p50` | `6.546` |
| `garden.ab_features[4].geometry.evicted_groups` | `0` |
| `garden.ab_features[4].geometry.gpu_ms_p50` | `9.013` |
| `garden.ab_features[4].geometry.gpu_ms_p95` | `9.453` |
| `garden.ab_features[4].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[4].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[4].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[4].geometry.streamed_bytes` | `0` |
| `garden.ab_features[4].gpu_ms_p50.contact` | `0.487` |
| `garden.ab_features[4].gpu_ms_p50.gtao` | `1.277` |
| `garden.ab_features[4].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[4].gpu_ms_p50.tonemap` | `0.514` |
| `garden.ab_features[4].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[4].movable_shadow_instances` | `339` |
| `garden.ab_features[4].movable_updates[0]` | `48` |
| `garden.ab_features[4].movable_updates[1]` | `48` |
| `garden.ab_features[4].movable_updates[2]` | `24` |
| `garden.ab_features[4].movable_updates[3]` | `24` |
| `garden.ab_features[4].occlusion_stats.early_drawn` | `11444` |
| `garden.ab_features[4].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[4].shadow_ms_mean` | `0.686` |
| `garden.ab_features[4].shadow_ms_p95` | `0.867` |
| `garden.ab_features[4].stages_mask` | `767` |
| `garden.ab_features[4].static_rebuilds[0]` | `0` |
| `garden.ab_features[4].static_rebuilds[1]` | `0` |
| `garden.ab_features[4].static_rebuilds[2]` | `0` |
| `garden.ab_features[4].static_rebuilds[3]` | `0` |
| `garden.ab_features[4].total_meshes` | `97406` |
| `garden.ab_features[4].triangles` | `2381092` |
| `garden.ab_features[4].updated_movable_layers` | `3` |
| `garden.ab_features[4].visible_meshes` | `12825` |
| `garden.ab_features[4].warmup` | `30` |
| `garden.stages[0].cluster_ranges` | `0` |
| `garden.stages[0].clusters_total` | `4751` |
| `garden.stages[0].clusters_visible` | `0` |
| `garden.stages[0].cpu_ms_p95` | `2.599` |
| `garden.stages[0].fading_meshes` | `1908` |
| `garden.stages[0].features.camera_move` | `false` |
| `garden.stages[0].features.clustered_shadows` | `true` |
| `garden.stages[0].features.clusters` | `true` |
| `garden.stages[0].features.edge_aa` | `false` |
| `garden.stages[0].features.edit_meshes` | `0` |
| `garden.stages[0].features.frozen` | `false` |
| `garden.stages[0].features.occlusion` | `true` |
| `garden.stages[0].features.receiver_culling` | `true` |
| `garden.stages[0].features.retained_table` | `true` |
| `garden.stages[0].frames` | `48` |
| `garden.stages[0].geometry.batch_build_us_p50` | `null` |
| `garden.stages[0].geometry.evicted_groups` | `0` |
| `garden.stages[0].geometry.gpu_ms_p50` | `null` |
| `garden.stages[0].geometry.gpu_ms_p95` | `null` |
| `garden.stages[0].geometry.peak_resident_bytes` | `1073360` |
| `garden.stages[0].geometry.stream_budget_kb` | `4096` |
| `garden.stages[0].geometry.stream_cap_mb` | `96` |
| `garden.stages[0].geometry.streamed_bytes` | `0` |
| `garden.stages[0].gpu_ms_p50.occlusion_early` | `0.154` |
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
| `garden.stages[0].triangles` | `2381092` |
| `garden.stages[0].updated_movable_layers` | `0` |
| `garden.stages[0].uploaded_bytes` | `143792` |
| `garden.stages[0].visible_meshes` | `12825` |
| `garden.stages[0].warmup` | `30` |
| `garden.stages[1].cluster_ranges` | `0` |
| `garden.stages[1].clusters_total` | `4751` |
| `garden.stages[1].clusters_visible` | `0` |
| `garden.stages[1].cpu_ms_p95` | `7.285` |
| `garden.stages[1].fading_meshes` | `1908` |
| `garden.stages[1].features.camera_move` | `false` |
| `garden.stages[1].features.clustered_shadows` | `true` |
| `garden.stages[1].features.clusters` | `true` |
| `garden.stages[1].features.edge_aa` | `false` |
| `garden.stages[1].features.edit_meshes` | `0` |
| `garden.stages[1].features.frozen` | `false` |
| `garden.stages[1].features.occlusion` | `true` |
| `garden.stages[1].features.receiver_culling` | `true` |
| `garden.stages[1].features.retained_table` | `true` |
| `garden.stages[1].frames` | `48` |
| `garden.stages[1].geometry.batch_build_us_p50` | `null` |
| `garden.stages[1].geometry.evicted_groups` | `0` |
| `garden.stages[1].geometry.gpu_ms_p50` | `null` |
| `garden.stages[1].geometry.gpu_ms_p95` | `null` |
| `garden.stages[1].geometry.peak_resident_bytes` | `1073360` |
| `garden.stages[1].geometry.stream_budget_kb` | `4096` |
| `garden.stages[1].geometry.stream_cap_mb` | `96` |
| `garden.stages[1].geometry.streamed_bytes` | `0` |
| `garden.stages[1].gpu_ms_p50.occlusion_early` | `0.14` |
| `garden.stages[1].gpu_ms_p50.occlusion_late` | `null` |
| `garden.stages[1].gpu_ms_p50.prepass_late` | `null` |
| `garden.stages[1].gpu_ms_p50.pyramid` | `null` |
| `garden.stages[1].lod_fade` | `0.10000000149011612` |
| `garden.stages[1].movable_shadow_instances` | `26882` |
| `garden.stages[1].movable_updates[0]` | `48` |
| `garden.stages[1].movable_updates[1]` | `48` |
| `garden.stages[1].movable_updates[2]` | `48` |
| `garden.stages[1].movable_updates[3]` | `48` |
| `garden.stages[1].occlusion_stats.candidates` | `0` |
| `garden.stages[1].occlusion_stats.early_drawn` | `0` |
| `garden.stages[1].occlusion_stats.late_drawn` | `0` |
| `garden.stages[1].occlusion_stats.skipped` | `0` |
| `garden.stages[1].shadow_ms_mean` | `5.504` |
| `garden.stages[1].shadow_ms_p95` | `5.942` |
| `garden.stages[1].stages_mask` | `1` |
| `garden.stages[1].static_rebuilds[0]` | `0` |
| `garden.stages[1].static_rebuilds[1]` | `0` |
| `garden.stages[1].static_rebuilds[2]` | `0` |
| `garden.stages[1].static_rebuilds[3]` | `0` |
| `garden.stages[1].total_meshes` | `97406` |
| `garden.stages[1].triangles` | `2381092` |
| `garden.stages[1].updated_movable_layers` | `4` |
| `garden.stages[1].uploaded_bytes` | `143792` |
| `garden.stages[1].visible_meshes` | `12825` |
| `garden.stages[1].warmup` | `30` |
| `garden.stages[2].cluster_ranges` | `0` |
| `garden.stages[2].clusters_total` | `4751` |
| `garden.stages[2].clusters_visible` | `0` |
| `garden.stages[2].cpu_ms_p95` | `2.476` |
| `garden.stages[2].fading_meshes` | `1908` |
| `garden.stages[2].features.camera_move` | `false` |
| `garden.stages[2].features.clustered_shadows` | `true` |
| `garden.stages[2].features.clusters` | `true` |
| `garden.stages[2].features.edge_aa` | `false` |
| `garden.stages[2].features.edit_meshes` | `0` |
| `garden.stages[2].features.frozen` | `false` |
| `garden.stages[2].features.occlusion` | `true` |
| `garden.stages[2].features.receiver_culling` | `true` |
| `garden.stages[2].features.retained_table` | `true` |
| `garden.stages[2].frames` | `48` |
| `garden.stages[2].geometry.batch_build_us_p50` | `null` |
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
| `garden.stages[2].movable_updates[0]` | `48` |
| `garden.stages[2].movable_updates[1]` | `48` |
| `garden.stages[2].movable_updates[2]` | `24` |
| `garden.stages[2].movable_updates[3]` | `24` |
| `garden.stages[2].occlusion_stats.candidates` | `0` |
| `garden.stages[2].occlusion_stats.early_drawn` | `0` |
| `garden.stages[2].occlusion_stats.late_drawn` | `0` |
| `garden.stages[2].occlusion_stats.skipped` | `0` |
| `garden.stages[2].shadow_ms_mean` | `0.689` |
| `garden.stages[2].shadow_ms_p95` | `0.846` |
| `garden.stages[2].stages_mask` | `3` |
| `garden.stages[2].static_rebuilds[0]` | `0` |
| `garden.stages[2].static_rebuilds[1]` | `0` |
| `garden.stages[2].static_rebuilds[2]` | `0` |
| `garden.stages[2].static_rebuilds[3]` | `0` |
| `garden.stages[2].total_meshes` | `97406` |
| `garden.stages[2].triangles` | `2381092` |
| `garden.stages[2].updated_movable_layers` | `3` |
| `garden.stages[2].uploaded_bytes` | `143792` |
| `garden.stages[2].visible_meshes` | `12825` |
| `garden.stages[2].warmup` | `30` |
| `garden.stages[3].cluster_ranges` | `0` |
| `garden.stages[3].clusters_total` | `4751` |
| `garden.stages[3].clusters_visible` | `0` |
| `garden.stages[3].cpu_ms_p95` | `2.325` |
| `garden.stages[3].fading_meshes` | `1908` |
| `garden.stages[3].features.camera_move` | `false` |
| `garden.stages[3].features.clustered_shadows` | `true` |
| `garden.stages[3].features.clusters` | `true` |
| `garden.stages[3].features.edge_aa` | `true` |
| `garden.stages[3].features.edit_meshes` | `0` |
| `garden.stages[3].features.frozen` | `false` |
| `garden.stages[3].features.occlusion` | `true` |
| `garden.stages[3].features.receiver_culling` | `true` |
| `garden.stages[3].features.retained_table` | `true` |
| `garden.stages[3].frames` | `48` |
| `garden.stages[3].geometry.batch_build_us_p50` | `6.497` |
| `garden.stages[3].geometry.evicted_groups` | `0` |
| `garden.stages[3].geometry.gpu_ms_p50` | `9.074` |
| `garden.stages[3].geometry.gpu_ms_p95` | `9.413` |
| `garden.stages[3].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[3].geometry.stream_budget_kb` | `4096` |
| `garden.stages[3].geometry.stream_cap_mb` | `96` |
| `garden.stages[3].geometry.streamed_bytes` | `0` |
| `garden.stages[3].gpu_ms_p50.occlusion_early` | `0.221` |
| `garden.stages[3].gpu_ms_p50.occlusion_late` | `0.046` |
| `garden.stages[3].gpu_ms_p50.prepass_late` | `0.003` |
| `garden.stages[3].gpu_ms_p50.pyramid` | `0.223` |
| `garden.stages[3].lod_fade` | `0.10000000149011612` |
| `garden.stages[3].movable_shadow_instances` | `339` |
| `garden.stages[3].movable_updates[0]` | `48` |
| `garden.stages[3].movable_updates[1]` | `48` |
| `garden.stages[3].movable_updates[2]` | `24` |
| `garden.stages[3].movable_updates[3]` | `24` |
| `garden.stages[3].occlusion_stats.candidates` | `15703` |
| `garden.stages[3].occlusion_stats.early_drawn` | `11442` |
| `garden.stages[3].occlusion_stats.late_drawn` | `0` |
| `garden.stages[3].occlusion_stats.skipped` | `4261` |
| `garden.stages[3].shadow_ms_mean` | `0.695` |
| `garden.stages[3].shadow_ms_p95` | `0.911` |
| `garden.stages[3].stages_mask` | `7` |
| `garden.stages[3].static_rebuilds[0]` | `0` |
| `garden.stages[3].static_rebuilds[1]` | `0` |
| `garden.stages[3].static_rebuilds[2]` | `0` |
| `garden.stages[3].static_rebuilds[3]` | `0` |
| `garden.stages[3].total_meshes` | `97406` |
| `garden.stages[3].triangles` | `2381092` |
| `garden.stages[3].updated_movable_layers` | `3` |
| `garden.stages[3].uploaded_bytes` | `143792` |
| `garden.stages[3].visible_meshes` | `12825` |
| `garden.stages[3].warmup` | `30` |
| `garden.stages[4].cluster_ranges` | `0` |
| `garden.stages[4].clusters_total` | `4751` |
| `garden.stages[4].clusters_visible` | `0` |
| `garden.stages[4].cpu_ms_p95` | `2.413` |
| `garden.stages[4].fading_meshes` | `1908` |
| `garden.stages[4].features.camera_move` | `false` |
| `garden.stages[4].features.clustered_shadows` | `true` |
| `garden.stages[4].features.clusters` | `true` |
| `garden.stages[4].features.edge_aa` | `true` |
| `garden.stages[4].features.edit_meshes` | `0` |
| `garden.stages[4].features.frozen` | `false` |
| `garden.stages[4].features.occlusion` | `true` |
| `garden.stages[4].features.receiver_culling` | `true` |
| `garden.stages[4].features.retained_table` | `true` |
| `garden.stages[4].frames` | `48` |
| `garden.stages[4].geometry.batch_build_us_p50` | `6.572` |
| `garden.stages[4].geometry.evicted_groups` | `0` |
| `garden.stages[4].geometry.gpu_ms_p50` | `8.955` |
| `garden.stages[4].geometry.gpu_ms_p95` | `9.415` |
| `garden.stages[4].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[4].geometry.stream_budget_kb` | `4096` |
| `garden.stages[4].geometry.stream_cap_mb` | `96` |
| `garden.stages[4].geometry.streamed_bytes` | `0` |
| `garden.stages[4].gpu_ms_p50.occlusion_early` | `0.22` |
| `garden.stages[4].gpu_ms_p50.occlusion_late` | `0.046` |
| `garden.stages[4].gpu_ms_p50.prepass_late` | `0.003` |
| `garden.stages[4].gpu_ms_p50.pyramid` | `0.227` |
| `garden.stages[4].lod_fade` | `0.10000000149011612` |
| `garden.stages[4].movable_shadow_instances` | `339` |
| `garden.stages[4].movable_updates[0]` | `48` |
| `garden.stages[4].movable_updates[1]` | `48` |
| `garden.stages[4].movable_updates[2]` | `24` |
| `garden.stages[4].movable_updates[3]` | `24` |
| `garden.stages[4].occlusion_stats.candidates` | `15703` |
| `garden.stages[4].occlusion_stats.early_drawn` | `11444` |
| `garden.stages[4].occlusion_stats.late_drawn` | `0` |
| `garden.stages[4].occlusion_stats.skipped` | `4259` |
| `garden.stages[4].shadow_ms_mean` | `0.727` |
| `garden.stages[4].shadow_ms_p95` | `0.965` |
| `garden.stages[4].stages_mask` | `63` |
| `garden.stages[4].static_rebuilds[0]` | `0` |
| `garden.stages[4].static_rebuilds[1]` | `0` |
| `garden.stages[4].static_rebuilds[2]` | `0` |
| `garden.stages[4].static_rebuilds[3]` | `0` |
| `garden.stages[4].total_meshes` | `97406` |
| `garden.stages[4].triangles` | `2381092` |
| `garden.stages[4].updated_movable_layers` | `3` |
| `garden.stages[4].uploaded_bytes` | `143792` |
| `garden.stages[4].visible_meshes` | `12825` |
| `garden.stages[4].warmup` | `30` |
| `garden.stages[5].cluster_ranges` | `0` |
| `garden.stages[5].clusters_total` | `4751` |
| `garden.stages[5].clusters_visible` | `0` |
| `garden.stages[5].cpu_ms_p95` | `2.547` |
| `garden.stages[5].fading_meshes` | `1908` |
| `garden.stages[5].features.camera_move` | `false` |
| `garden.stages[5].features.clustered_shadows` | `true` |
| `garden.stages[5].features.clusters` | `true` |
| `garden.stages[5].features.edge_aa` | `true` |
| `garden.stages[5].features.edit_meshes` | `0` |
| `garden.stages[5].features.frozen` | `false` |
| `garden.stages[5].features.occlusion` | `true` |
| `garden.stages[5].features.receiver_culling` | `true` |
| `garden.stages[5].features.retained_table` | `true` |
| `garden.stages[5].frames` | `48` |
| `garden.stages[5].geometry.batch_build_us_p50` | `6.542` |
| `garden.stages[5].geometry.evicted_groups` | `0` |
| `garden.stages[5].geometry.gpu_ms_p50` | `9.016` |
| `garden.stages[5].geometry.gpu_ms_p95` | `9.346` |
| `garden.stages[5].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[5].geometry.stream_budget_kb` | `4096` |
| `garden.stages[5].geometry.stream_cap_mb` | `96` |
| `garden.stages[5].geometry.streamed_bytes` | `0` |
| `garden.stages[5].gpu_ms_p50.occlusion_early` | `0.221` |
| `garden.stages[5].gpu_ms_p50.occlusion_late` | `0.045` |
| `garden.stages[5].gpu_ms_p50.prepass_late` | `0.003` |
| `garden.stages[5].gpu_ms_p50.pyramid` | `0.225` |
| `garden.stages[5].lod_fade` | `0.10000000149011612` |
| `garden.stages[5].movable_shadow_instances` | `339` |
| `garden.stages[5].movable_updates[0]` | `48` |
| `garden.stages[5].movable_updates[1]` | `48` |
| `garden.stages[5].movable_updates[2]` | `24` |
| `garden.stages[5].movable_updates[3]` | `24` |
| `garden.stages[5].occlusion_stats.candidates` | `15703` |
| `garden.stages[5].occlusion_stats.early_drawn` | `11444` |
| `garden.stages[5].occlusion_stats.late_drawn` | `0` |
| `garden.stages[5].occlusion_stats.skipped` | `4259` |
| `garden.stages[5].shadow_ms_mean` | `0.719` |
| `garden.stages[5].shadow_ms_p95` | `0.955` |
| `garden.stages[5].stages_mask` | `127` |
| `garden.stages[5].static_rebuilds[0]` | `0` |
| `garden.stages[5].static_rebuilds[1]` | `0` |
| `garden.stages[5].static_rebuilds[2]` | `0` |
| `garden.stages[5].static_rebuilds[3]` | `0` |
| `garden.stages[5].total_meshes` | `97406` |
| `garden.stages[5].triangles` | `2381092` |
| `garden.stages[5].updated_movable_layers` | `3` |
| `garden.stages[5].uploaded_bytes` | `143792` |
| `garden.stages[5].visible_meshes` | `12825` |
| `garden.stages[5].warmup` | `30` |
| `garden.stages[6].cluster_ranges` | `0` |
| `garden.stages[6].clusters_total` | `4751` |
| `garden.stages[6].clusters_visible` | `0` |
| `garden.stages[6].cpu_ms_p95` | `2.451` |
| `garden.stages[6].fading_meshes` | `1908` |
| `garden.stages[6].features.camera_move` | `false` |
| `garden.stages[6].features.clustered_shadows` | `true` |
| `garden.stages[6].features.clusters` | `true` |
| `garden.stages[6].features.edge_aa` | `true` |
| `garden.stages[6].features.edit_meshes` | `0` |
| `garden.stages[6].features.frozen` | `false` |
| `garden.stages[6].features.occlusion` | `true` |
| `garden.stages[6].features.receiver_culling` | `true` |
| `garden.stages[6].features.retained_table` | `true` |
| `garden.stages[6].frames` | `48` |
| `garden.stages[6].geometry.batch_build_us_p50` | `6.534` |
| `garden.stages[6].geometry.evicted_groups` | `0` |
| `garden.stages[6].geometry.gpu_ms_p50` | `9.006` |
| `garden.stages[6].geometry.gpu_ms_p95` | `9.368` |
| `garden.stages[6].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[6].geometry.stream_budget_kb` | `4096` |
| `garden.stages[6].geometry.stream_cap_mb` | `96` |
| `garden.stages[6].geometry.streamed_bytes` | `0` |
| `garden.stages[6].gpu_ms_p50.occlusion_early` | `0.223` |
| `garden.stages[6].gpu_ms_p50.occlusion_late` | `0.046` |
| `garden.stages[6].gpu_ms_p50.prepass_late` | `0.003` |
| `garden.stages[6].gpu_ms_p50.pyramid` | `0.225` |
| `garden.stages[6].lod_fade` | `0.10000000149011612` |
| `garden.stages[6].movable_shadow_instances` | `339` |
| `garden.stages[6].movable_updates[0]` | `48` |
| `garden.stages[6].movable_updates[1]` | `48` |
| `garden.stages[6].movable_updates[2]` | `24` |
| `garden.stages[6].movable_updates[3]` | `24` |
| `garden.stages[6].occlusion_stats.candidates` | `15703` |
| `garden.stages[6].occlusion_stats.early_drawn` | `11444` |
| `garden.stages[6].occlusion_stats.late_drawn` | `0` |
| `garden.stages[6].occlusion_stats.skipped` | `4259` |
| `garden.stages[6].shadow_ms_mean` | `0.692` |
| `garden.stages[6].shadow_ms_p95` | `0.843` |
| `garden.stages[6].stages_mask` | `767` |
| `garden.stages[6].static_rebuilds[0]` | `0` |
| `garden.stages[6].static_rebuilds[1]` | `0` |
| `garden.stages[6].static_rebuilds[2]` | `0` |
| `garden.stages[6].static_rebuilds[3]` | `0` |
| `garden.stages[6].total_meshes` | `97406` |
| `garden.stages[6].triangles` | `2381092` |
| `garden.stages[6].updated_movable_layers` | `3` |
| `garden.stages[6].uploaded_bytes` | `143792` |
| `garden.stages[6].visible_meshes` | `12825` |
| `garden.stages[6].warmup` | `30` |

## `metadata`

| Field | Value |
| --- | ---: |
| `metadata.hardware.device_type` | `"IntegratedGpu"` |
| `metadata.hardware.driver` | `"radv (Mesa 26.2.4-1ubuntu1~26.04.1)"` |
| `metadata.hardware.slug` | `"amd-radeon-graphics-radv-renoir-vulkan-x86-64"` |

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
