# Vela Benchmark Results (2026-12-28 · `43c16f8`)

| Field | Value |
| --- | --- |
| Date | `2026-12-28` |
| Commit | `43c16f8` (`43c16f8e97dbb6b8a78ec3f37cd6346900f6705c013062ead57002768c6957b8`) |
| GPU / Backend | Apple M3 (Metal) |
| CPU / OS | Apple M3 (8 cores, `aarch64-macos`) |
| SIMD Kernel | `NEON x4` |
| Resolution | Per workload (headless offscreen) |

## Shader gallery (60 frames, GPU timestamp except sync wall rows)

| Pipeline | p50 ms | p95 ms |
| --- | ---: | ---: |
| Built-in scene.glsl | 1.2450 | 4.5687 |
| Textured atmosphere | 1.1762 | 3.6862 |
| Standard PBR maps | 1.6267 | 4.4439 |
| Runtime GLSL #version 450 | 1.0814 | 2.7471 |
| Runtime TSL NodeMaterial | 1.2119 | 4.2361 |
| Lit PBR (sum of GPU stages) | 4.1870 | 6.9930 |
| Lit PBR frame (sync wall) | 6.3065 | 9.4321 |

CPU packing (262144 vertices, p50): scalar interleaved 1.8945 ms, packed streams 0.4020 ms.

ORM packing (512x512, p50): iterator 26.75 us, `pack_orm` 27.54 us.

IBL bake (64 px, 128 samples, p50): 9.188 ms.

## UI studio (1200x760)

70 nodes, 21 controls, 1216 quads in the final draw. Build, input and HUD encoding including landscape (last 120 frames): 50.12 us mean, 88.00 us p95. End to end: 0.481 ms/frame over 180 frames.

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 4.622 | 29.848 | 62.908 | -- | -- | -- | -- | -- | -- | 19.44 | -- | 17.21 | 27.5 |
| 1: CSM Uncached | 10.510 | 41.300 | 66.570 | 2.29 | -- | -- | -- | -- | -- | 22.48 | -- | 23.89 | 21.9 |
| 1+2: CSM + Shadow Cache | 3.318 | 27.610 | 49.604 | 0.20 | -- | -- | -- | -- | -- | 23.23 | -- | 0.20 | 32.0 |
| 1-3: + HDR + Prepass Split | 1.306 | 15.953 | 19.524 | 0.41 | 10.06 | -- | -- | -- | -- | 1.45 | 3.21 | 13.01 | 63.8 |
| 1-5: + GTAO/Bent + Contact | 1.208 | 15.471 | 18.923 | 0.39 | 8.61 | -- | 1.49 | 1.26 | -- | 7.50 | 8.09 | 12.45 | 63.8 |
| 1-6: All enabled stages | 1.172 | 15.873 | 18.771 | 0.39 | 8.71 | -- | 1.48 | 1.49 | -- | 7.56 | 10.72 | 12.75 | 62.4 |
| Sunset: + Haze + Shafts | 0.939 | 17.231 | 18.128 | 0.36 | 7.82 | -- | 1.43 | 1.39 | 1.85 | 10.07 | -- | 14.62 | 57.5 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 143792 | 0.909 | 12.114 | 15.693 | 0.21 | 5.76 | -- | 1.32 | 6.84 | 9.80 | 79.3 | -- |
| ab: no retained table | 7792480 | 4.802 | 20.755 | 40.488 | 4.07 | 8.03 | -- | 1.64 | 9.75 | 14.09 | 40.9 | -- |
| ab: 512 mesh edits/frame | 302128 | 1.306 | 17.142 | 18.521 | 0.27 | 8.38 | -- | 1.81 | 9.54 | 14.19 | 59.5 | -- |
| ab: clusters | 143792 | 1.200 | 14.375 | 17.334 | 0.26 | 6.57 | 0.10 | 1.61 | 8.21 | 11.63 | 66.7 | -- |
| ab: clusters + occlusion | 143792 | 1.081 | 16.455 | 18.633 | 0.32 | 6.99 | 0.38 | 1.73 | 5.32 | 13.82 | 59.9 | 4240/15703 |

### Garden CPU & SIMD Micro-benchmarks (97406 meshes, NEON x4)

| Operation | Scalar | Active (NEON x4) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.390 ms | 0.144 ms | 2.70x |
| `simd::cull_boxes_slabs` (4x) | 1.001 ms | 0.292 ms | 3.43x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 1.560 ms | 0.073 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 0.965 ms | 0.996 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 6.11 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 857.0 | 4.64x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 3975.0 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 3917.6 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 55326.4 | Naga IR + binding/layout check |

| Pipeline (97406 meshes, 12825 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 20215 | 2.627 | 83.355 | 124.529 | 9.53 | 11.0 |
| shader: runtime GLSL #450 | 3975.0 | 16550 | 2.829 | 88.341 | 91.548 | 9.74 | 11.3 |
| shader: runtime TSL NodeMaterial | 857.0 | 7820 | 2.791 | 85.988 | 90.895 | 10.02 | 11.5 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 42.34 dB**, mean channel diff **0.8551 / 255**.

## `garden`

| Field | Value |
| --- | ---: |
| `garden.ab_features[0].cluster_ranges` | `0` |
| `garden.ab_features[0].clusters_total` | `0` |
| `garden.ab_features[0].clusters_visible` | `0` |
| `garden.ab_features[0].cpu_ms_p95` | `1.124` |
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
| `garden.ab_features[0].geometry.gpu_ms_p50` | `5.76` |
| `garden.ab_features[0].geometry.gpu_ms_p95` | `7.806` |
| `garden.ab_features[0].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[0].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[0].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[0].geometry.streamed_bytes` | `0` |
| `garden.ab_features[0].gpu_ms_p50.contact` | `0.68` |
| `garden.ab_features[0].gpu_ms_p50.gtao` | `1.282` |
| `garden.ab_features[0].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[0].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[0].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[0].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[0].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[0].gpu_ms_p50.tonemap` | `null` |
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
| `garden.ab_features[0].shadow_ms_mean` | `0.209` |
| `garden.ab_features[0].shadow_ms_p95` | `0.258` |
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
| `garden.ab_features[1].cpu_ms_p95` | `9.696` |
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
| `garden.ab_features[1].geometry.gpu_ms_p50` | `8.033` |
| `garden.ab_features[1].geometry.gpu_ms_p95` | `15.497` |
| `garden.ab_features[1].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[1].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[1].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[1].geometry.streamed_bytes` | `0` |
| `garden.ab_features[1].gpu_ms_p50.contact` | `1.078` |
| `garden.ab_features[1].gpu_ms_p50.gtao` | `1.34` |
| `garden.ab_features[1].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[1].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[1].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[1].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[1].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[1].gpu_ms_p50.tonemap` | `14.869` |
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
| `garden.ab_features[1].shadow_ms_mean` | `3.65` |
| `garden.ab_features[1].shadow_ms_p95` | `6.555` |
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
| `garden.ab_features[2].cpu_ms_p95` | `1.411` |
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
| `garden.ab_features[2].geometry.gpu_ms_p50` | `8.381` |
| `garden.ab_features[2].geometry.gpu_ms_p95` | `9.604` |
| `garden.ab_features[2].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[2].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[2].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[2].geometry.streamed_bytes` | `0` |
| `garden.ab_features[2].gpu_ms_p50.contact` | `0.844` |
| `garden.ab_features[2].gpu_ms_p50.gtao` | `1.619` |
| `garden.ab_features[2].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[2].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[2].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[2].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[2].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[2].gpu_ms_p50.tonemap` | `11.023` |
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
| `garden.ab_features[2].shadow_ms_mean` | `0.283` |
| `garden.ab_features[2].shadow_ms_p95` | `0.346` |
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
| `garden.ab_features[3].cpu_ms_p95` | `1.484` |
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
| `garden.ab_features[3].geometry.gpu_ms_p50` | `6.682` |
| `garden.ab_features[3].geometry.gpu_ms_p95` | `7.794` |
| `garden.ab_features[3].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[3].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[3].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[3].geometry.streamed_bytes` | `0` |
| `garden.ab_features[3].gpu_ms_p50.contact` | `0.777` |
| `garden.ab_features[3].gpu_ms_p50.gtao` | `1.29` |
| `garden.ab_features[3].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[3].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[3].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[3].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[3].gpu_ms_p50.tonemap` | `null` |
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
| `garden.ab_features[3].shadow_ms_mean` | `0.309` |
| `garden.ab_features[3].shadow_ms_p95` | `0.347` |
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
| `garden.ab_features[4].cpu_ms_p95` | `1.163` |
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
| `garden.ab_features[4].geometry.gpu_ms_p50` | `7.38` |
| `garden.ab_features[4].geometry.gpu_ms_p95` | `8.827` |
| `garden.ab_features[4].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[4].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[4].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[4].geometry.streamed_bytes` | `0` |
| `garden.ab_features[4].gpu_ms_p50.contact` | `0.897` |
| `garden.ab_features[4].gpu_ms_p50.gtao` | `1.314` |
| `garden.ab_features[4].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[4].gpu_ms_p50.tonemap` | `6.271` |
| `garden.ab_features[4].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[4].movable_shadow_instances` | `339` |
| `garden.ab_features[4].movable_updates[0]` | `90` |
| `garden.ab_features[4].movable_updates[1]` | `90` |
| `garden.ab_features[4].movable_updates[2]` | `45` |
| `garden.ab_features[4].movable_updates[3]` | `45` |
| `garden.ab_features[4].occlusion_stats.early_drawn` | `11463` |
| `garden.ab_features[4].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[4].shadow_ms_mean` | `0.341` |
| `garden.ab_features[4].shadow_ms_p95` | `0.401` |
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
| `garden.stages[0].cpu_ms_p95` | `11.459` |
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
| `garden.stages[0].gpu_ms_p50.occlusion_early` | `0.095` |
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
| `garden.stages[1].cpu_ms_p95` | `16.347` |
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
| `garden.stages[1].gpu_ms_p50.occlusion_early` | `0.081` |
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
| `garden.stages[1].shadow_ms_mean` | `2.744` |
| `garden.stages[1].shadow_ms_p95` | `4.03` |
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
| `garden.stages[2].cpu_ms_p95` | `6.517` |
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
| `garden.stages[2].gpu_ms_p50.occlusion_early` | `0.082` |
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
| `garden.stages[2].shadow_ms_mean` | `0.209` |
| `garden.stages[2].shadow_ms_p95` | `0.291` |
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
| `garden.stages[3].cpu_ms_p95` | `1.492` |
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
| `garden.stages[3].geometry.gpu_ms_p50` | `10.49` |
| `garden.stages[3].geometry.gpu_ms_p95` | `13.392` |
| `garden.stages[3].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[3].geometry.stream_budget_kb` | `4096` |
| `garden.stages[3].geometry.stream_cap_mb` | `96` |
| `garden.stages[3].geometry.streamed_bytes` | `0` |
| `garden.stages[3].gpu_ms_p50.occlusion_early` | `0.236` |
| `garden.stages[3].gpu_ms_p50.occlusion_late` | `0.078` |
| `garden.stages[3].gpu_ms_p50.prepass_late` | `0.022` |
| `garden.stages[3].gpu_ms_p50.pyramid` | `0.144` |
| `garden.stages[3].lod_fade` | `0.10000000149011612` |
| `garden.stages[3].movable_shadow_instances` | `339` |
| `garden.stages[3].movable_updates[0]` | `90` |
| `garden.stages[3].movable_updates[1]` | `90` |
| `garden.stages[3].movable_updates[2]` | `45` |
| `garden.stages[3].movable_updates[3]` | `45` |
| `garden.stages[3].occlusion_stats.candidates` | `15703` |
| `garden.stages[3].occlusion_stats.early_drawn` | `11445` |
| `garden.stages[3].occlusion_stats.late_drawn` | `0` |
| `garden.stages[3].occlusion_stats.skipped` | `4258` |
| `garden.stages[3].shadow_ms_mean` | `0.465` |
| `garden.stages[3].shadow_ms_p95` | `0.661` |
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
| `garden.stages[4].cpu_ms_p95` | `1.381` |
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
| `garden.stages[4].geometry.gpu_ms_p50` | `13.771` |
| `garden.stages[4].geometry.gpu_ms_p95` | `17.137` |
| `garden.stages[4].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[4].geometry.stream_budget_kb` | `4096` |
| `garden.stages[4].geometry.stream_cap_mb` | `96` |
| `garden.stages[4].geometry.streamed_bytes` | `0` |
| `garden.stages[4].gpu_ms_p50.occlusion_early` | `0.221` |
| `garden.stages[4].gpu_ms_p50.occlusion_late` | `0.263` |
| `garden.stages[4].gpu_ms_p50.prepass_late` | `4.462` |
| `garden.stages[4].gpu_ms_p50.pyramid` | `0.139` |
| `garden.stages[4].lod_fade` | `0.10000000149011612` |
| `garden.stages[4].movable_shadow_instances` | `339` |
| `garden.stages[4].movable_updates[0]` | `90` |
| `garden.stages[4].movable_updates[1]` | `90` |
| `garden.stages[4].movable_updates[2]` | `45` |
| `garden.stages[4].movable_updates[3]` | `45` |
| `garden.stages[4].occlusion_stats.candidates` | `15703` |
| `garden.stages[4].occlusion_stats.early_drawn` | `11464` |
| `garden.stages[4].occlusion_stats.late_drawn` | `0` |
| `garden.stages[4].occlusion_stats.skipped` | `4239` |
| `garden.stages[4].shadow_ms_mean` | `0.443` |
| `garden.stages[4].shadow_ms_p95` | `0.665` |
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
| `garden.stages[5].cpu_ms_p95` | `1.374` |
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
| `garden.stages[5].geometry.gpu_ms_p50` | `13.944` |
| `garden.stages[5].geometry.gpu_ms_p95` | `17.869` |
| `garden.stages[5].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[5].geometry.stream_budget_kb` | `4096` |
| `garden.stages[5].geometry.stream_cap_mb` | `96` |
| `garden.stages[5].geometry.streamed_bytes` | `0` |
| `garden.stages[5].gpu_ms_p50.occlusion_early` | `0.222` |
| `garden.stages[5].gpu_ms_p50.occlusion_late` | `0.265` |
| `garden.stages[5].gpu_ms_p50.prepass_late` | `4.505` |
| `garden.stages[5].gpu_ms_p50.pyramid` | `0.141` |
| `garden.stages[5].lod_fade` | `0.10000000149011612` |
| `garden.stages[5].movable_shadow_instances` | `339` |
| `garden.stages[5].movable_updates[0]` | `90` |
| `garden.stages[5].movable_updates[1]` | `90` |
| `garden.stages[5].movable_updates[2]` | `45` |
| `garden.stages[5].movable_updates[3]` | `45` |
| `garden.stages[5].occlusion_stats.candidates` | `15703` |
| `garden.stages[5].occlusion_stats.early_drawn` | `11464` |
| `garden.stages[5].occlusion_stats.late_drawn` | `0` |
| `garden.stages[5].occlusion_stats.skipped` | `4239` |
| `garden.stages[5].shadow_ms_mean` | `0.453` |
| `garden.stages[5].shadow_ms_p95` | `0.663` |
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
| `garden.stages[6].cpu_ms_p95` | `0.994` |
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
| `garden.stages[6].geometry.gpu_ms_p50` | `12.526` |
| `garden.stages[6].geometry.gpu_ms_p95` | `13.848` |
| `garden.stages[6].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[6].geometry.stream_budget_kb` | `4096` |
| `garden.stages[6].geometry.stream_cap_mb` | `96` |
| `garden.stages[6].geometry.streamed_bytes` | `0` |
| `garden.stages[6].gpu_ms_p50.occlusion_early` | `0.205` |
| `garden.stages[6].gpu_ms_p50.occlusion_late` | `0.254` |
| `garden.stages[6].gpu_ms_p50.prepass_late` | `4.11` |
| `garden.stages[6].gpu_ms_p50.pyramid` | `0.137` |
| `garden.stages[6].lod_fade` | `0.10000000149011612` |
| `garden.stages[6].movable_shadow_instances` | `339` |
| `garden.stages[6].movable_updates[0]` | `90` |
| `garden.stages[6].movable_updates[1]` | `90` |
| `garden.stages[6].movable_updates[2]` | `45` |
| `garden.stages[6].movable_updates[3]` | `45` |
| `garden.stages[6].occlusion_stats.candidates` | `15703` |
| `garden.stages[6].occlusion_stats.early_drawn` | `11464` |
| `garden.stages[6].occlusion_stats.late_drawn` | `0` |
| `garden.stages[6].occlusion_stats.skipped` | `4239` |
| `garden.stages[6].shadow_ms_mean` | `0.361` |
| `garden.stages[6].shadow_ms_p95` | `0.401` |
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
| `metadata.hardware.driver` | `""` |
| `metadata.hardware.resolution[0]` | `1280` |
| `metadata.hardware.resolution[1]` | `720` |
| `metadata.hardware.slug` | `"apple-m3-metal-aarch64"` |
