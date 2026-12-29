# Vela Benchmark Results (2026-12-28 · `3e6e9e3`)

| Field | Value |
| --- | --- |
| Date | `2026-12-28` |
| Commit | `3e6e9e3` (`3e6e9e3dc223956bd8788b01f915eabd15f3f118380aa8182793133c892301b9`) |
| GPU / Backend | AMD Radeon Graphics (RADV RENOIR) (Vulkan) |
| CPU / OS | AMD Ryzen 7 5800U with Radeon Graphics (16 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.561 | 24.182 | 24.591 | -- | -- | -- | -- | -- | -- | 21.06 | -- | 21.21 | 40.7 |
| 1: CSM Uncached | 5.478 | 42.138 | 42.869 | 5.26 | -- | -- | -- | -- | -- | 29.31 | -- | 34.68 | 23.6 |
| 1+2: CSM + Shadow Cache | 1.983 | 36.186 | 36.665 | 0.74 | -- | -- | -- | -- | -- | 31.63 | -- | 32.47 | 27.3 |
| 1-3: + HDR + Prepass Split | 1.755 | 16.720 | 17.549 | 0.75 | 8.46 | -- | -- | -- | -- | 2.40 | 0.50 | 13.24 | 58.8 |
| 1-5: + GTAO/Bent + Contact | 1.738 | 19.274 | 19.867 | 0.74 | 8.48 | -- | 1.33 | 0.49 | -- | 2.79 | 0.50 | 15.54 | 51.3 |
| 1-6: All enabled stages | 1.744 | 19.117 | 19.834 | 0.74 | 8.48 | -- | 1.32 | 0.49 | -- | 2.78 | 0.50 | 15.50 | 51.5 |
| Sunset: + Haze + Shafts | 1.937 | 23.654 | 24.396 | 0.75 | 8.46 | -- | 1.33 | 0.49 | 1.91 | 5.03 | 0.51 | 19.62 | 41.7 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 143792 | 1.847 | 23.950 | 24.459 | 0.74 | 9.55 | -- | 1.93 | 5.00 | 20.25 | 41.2 | -- |
| ab: no retained table | 7792480 | 6.015 | 29.009 | 29.956 | 0.75 | 9.62 | -- | 1.94 | 5.00 | 20.34 | 34.1 | -- |
| ab: 512 mesh edits/frame | 302128 | 2.394 | 24.754 | 25.430 | 0.75 | 9.67 | -- | 1.93 | 5.00 | 20.35 | 39.8 | -- |
| ab: clusters | 143792 | 1.955 | 23.770 | 24.438 | 0.74 | 9.19 | 0.14 | 1.94 | 5.00 | 20.00 | 41.4 | -- |
| ab: clusters + occlusion | 143792 | 1.900 | 23.571 | 24.428 | 0.75 | 8.46 | 0.49 | 1.91 | 5.10 | 19.72 | 41.8 | 4241/15703 |

### Garden CPU & SIMD Micro-benchmarks (97406 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.626 ms | 0.090 ms | 6.96x |
| `simd::cull_boxes_slabs` (4x) | 1.486 ms | 0.212 ms | 7.00x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 2.964 ms | 0.088 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.568 ms | 1.417 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 6.68 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 1541.1 | 3.92x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 6042.3 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 5637.1 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 89449.6 | Naga IR + binding/layout check |

| Pipeline (97406 meshes, 12825 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 20215 | 3.741 | 107.370 | 108.153 | 9.17 | 9.3 |
| shader: runtime GLSL #450 | 6042.3 | 16550 | 3.720 | 106.552 | 107.296 | 8.27 | 9.3 |
| shader: runtime TSL NodeMaterial | 1541.1 | 7820 | 3.697 | 107.870 | 108.714 | 9.51 | 9.2 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 42.34 dB**, mean channel diff **0.8546 / 255**.

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.92 | 11.19 | 81.6 | -- | -- | 3.90 | 9.54 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.89 | 12.59 | 78.3 | -- | -- | 5.40 | 10.94 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.88 | 13.37 | 75.1 | -- | -- | 6.24 | 11.58 | 0 | 0 |
| 3: Analytic Local Fog | 0.96 | 13.98 | 71.4 | -- | -- | 6.94 | 12.27 | 6 | 0 |
| 4: CSM God-Rays + JBU | 0.93 | 15.64 | 64.2 | 3.07 | -- | 5.38 | 13.85 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 0.97 | 13.32 | 75.3 | -- | 1.03 | 5.07 | 11.45 | 6 | 230400 |
| 6: All 5 Combined | 0.99 | 13.41 | 74.1 | 0.18 | 1.03 | 5.08 | 11.60 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 4.905 | 1.152 | 4.26x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 85.730 | 16.432 | 5.22x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.123 | 0.090 | 1.37x |
| Froxel `phi1(-u)` Integration (80x45x64) | 3.619 | 0.364 | 9.94x |

## `garden`

| Field | Value |
| --- | ---: |
| `garden.ab_features[0].cluster_ranges` | `0` |
| `garden.ab_features[0].clusters_total` | `0` |
| `garden.ab_features[0].clusters_visible` | `0` |
| `garden.ab_features[0].cpu_ms_p95` | `2.098` |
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
| `garden.ab_features[0].geometry.gpu_ms_p50` | `9.548` |
| `garden.ab_features[0].geometry.gpu_ms_p95` | `10.01` |
| `garden.ab_features[0].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[0].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[0].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[0].geometry.streamed_bytes` | `0` |
| `garden.ab_features[0].gpu_ms_p50.contact` | `0.487` |
| `garden.ab_features[0].gpu_ms_p50.gtao` | `1.329` |
| `garden.ab_features[0].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[0].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[0].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[0].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[0].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[0].gpu_ms_p50.tonemap` | `0.511` |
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
| `garden.ab_features[0].shadow_ms_mean` | `0.687` |
| `garden.ab_features[0].shadow_ms_p95` | `0.891` |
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
| `garden.ab_features[1].cpu_ms_p95` | `7.167` |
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
| `garden.ab_features[1].geometry.gpu_ms_p50` | `9.622` |
| `garden.ab_features[1].geometry.gpu_ms_p95` | `10.05` |
| `garden.ab_features[1].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[1].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[1].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[1].geometry.streamed_bytes` | `0` |
| `garden.ab_features[1].gpu_ms_p50.contact` | `0.488` |
| `garden.ab_features[1].gpu_ms_p50.gtao` | `1.322` |
| `garden.ab_features[1].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[1].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[1].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[1].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[1].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[1].gpu_ms_p50.tonemap` | `0.511` |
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
| `garden.ab_features[1].shadow_ms_mean` | `0.671` |
| `garden.ab_features[1].shadow_ms_p95` | `0.808` |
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
| `garden.ab_features[2].cpu_ms_p95` | `2.912` |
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
| `garden.ab_features[2].geometry.gpu_ms_p50` | `9.674` |
| `garden.ab_features[2].geometry.gpu_ms_p95` | `9.989` |
| `garden.ab_features[2].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[2].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[2].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[2].geometry.streamed_bytes` | `0` |
| `garden.ab_features[2].gpu_ms_p50.contact` | `0.489` |
| `garden.ab_features[2].gpu_ms_p50.gtao` | `1.321` |
| `garden.ab_features[2].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[2].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[2].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[2].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[2].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[2].gpu_ms_p50.tonemap` | `0.515` |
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
| `garden.ab_features[2].shadow_ms_mean` | `0.7` |
| `garden.ab_features[2].shadow_ms_p95` | `0.909` |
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
| `garden.ab_features[3].cpu_ms_p95` | `2.236` |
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
| `garden.ab_features[3].geometry.gpu_ms_p50` | `9.336` |
| `garden.ab_features[3].geometry.gpu_ms_p95` | `9.596` |
| `garden.ab_features[3].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[3].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[3].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[3].geometry.streamed_bytes` | `0` |
| `garden.ab_features[3].gpu_ms_p50.contact` | `0.487` |
| `garden.ab_features[3].gpu_ms_p50.gtao` | `1.327` |
| `garden.ab_features[3].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[3].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[3].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[3].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[3].gpu_ms_p50.tonemap` | `0.51` |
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
| `garden.ab_features[3].shadow_ms_mean` | `0.69` |
| `garden.ab_features[3].shadow_ms_p95` | `0.885` |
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
| `garden.ab_features[4].cpu_ms_p95` | `2.388` |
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
| `garden.ab_features[4].geometry.gpu_ms_p50` | `8.962` |
| `garden.ab_features[4].geometry.gpu_ms_p95` | `9.404` |
| `garden.ab_features[4].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[4].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[4].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[4].geometry.streamed_bytes` | `0` |
| `garden.ab_features[4].gpu_ms_p50.contact` | `0.488` |
| `garden.ab_features[4].gpu_ms_p50.gtao` | `1.32` |
| `garden.ab_features[4].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[4].gpu_ms_p50.tonemap` | `0.511` |
| `garden.ab_features[4].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[4].movable_shadow_instances` | `339` |
| `garden.ab_features[4].movable_updates[0]` | `90` |
| `garden.ab_features[4].movable_updates[1]` | `90` |
| `garden.ab_features[4].movable_updates[2]` | `45` |
| `garden.ab_features[4].movable_updates[3]` | `45` |
| `garden.ab_features[4].occlusion_stats.early_drawn` | `11462` |
| `garden.ab_features[4].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[4].shadow_ms_mean` | `0.691` |
| `garden.ab_features[4].shadow_ms_p95` | `0.879` |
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
| `garden.stages[0].cpu_ms_p95` | `1.84` |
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
| `garden.stages[1].cpu_ms_p95` | `5.994` |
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
| `garden.stages[1].gpu_ms_p50.occlusion_early` | `0.139` |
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
| `garden.stages[1].shadow_ms_mean` | `5.33` |
| `garden.stages[1].shadow_ms_p95` | `5.757` |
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
| `garden.stages[2].cpu_ms_p95` | `2.241` |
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
| `garden.stages[2].gpu_ms_p50.occlusion_early` | `0.144` |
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
| `garden.stages[2].shadow_ms_mean` | `0.707` |
| `garden.stages[2].shadow_ms_p95` | `0.885` |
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
| `garden.stages[3].cpu_ms_p95` | `2.107` |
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
| `garden.stages[3].geometry.gpu_ms_p50` | `8.982` |
| `garden.stages[3].geometry.gpu_ms_p95` | `9.365` |
| `garden.stages[3].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[3].geometry.stream_budget_kb` | `4096` |
| `garden.stages[3].geometry.stream_cap_mb` | `96` |
| `garden.stages[3].geometry.streamed_bytes` | `0` |
| `garden.stages[3].gpu_ms_p50.occlusion_early` | `0.214` |
| `garden.stages[3].gpu_ms_p50.occlusion_late` | `0.045` |
| `garden.stages[3].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[3].gpu_ms_p50.pyramid` | `0.222` |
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
| `garden.stages[3].shadow_ms_mean` | `0.691` |
| `garden.stages[3].shadow_ms_p95` | `0.864` |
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
| `garden.stages[4].cpu_ms_p95` | `2.184` |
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
| `garden.stages[4].geometry.gpu_ms_p50` | `8.991` |
| `garden.stages[4].geometry.gpu_ms_p95` | `9.478` |
| `garden.stages[4].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[4].geometry.stream_budget_kb` | `4096` |
| `garden.stages[4].geometry.stream_cap_mb` | `96` |
| `garden.stages[4].geometry.streamed_bytes` | `0` |
| `garden.stages[4].gpu_ms_p50.occlusion_early` | `0.215` |
| `garden.stages[4].gpu_ms_p50.occlusion_late` | `0.045` |
| `garden.stages[4].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[4].gpu_ms_p50.pyramid` | `0.225` |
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
| `garden.stages[4].shadow_ms_mean` | `0.7` |
| `garden.stages[4].shadow_ms_p95` | `0.941` |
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
| `garden.stages[5].cpu_ms_p95` | `2.275` |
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
| `garden.stages[5].geometry.gpu_ms_p50` | `8.975` |
| `garden.stages[5].geometry.gpu_ms_p95` | `9.368` |
| `garden.stages[5].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[5].geometry.stream_budget_kb` | `4096` |
| `garden.stages[5].geometry.stream_cap_mb` | `96` |
| `garden.stages[5].geometry.streamed_bytes` | `0` |
| `garden.stages[5].gpu_ms_p50.occlusion_early` | `0.216` |
| `garden.stages[5].gpu_ms_p50.occlusion_late` | `0.045` |
| `garden.stages[5].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[5].gpu_ms_p50.pyramid` | `0.224` |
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
| `garden.stages[5].shadow_ms_mean` | `0.705` |
| `garden.stages[5].shadow_ms_p95` | `0.922` |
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
| `garden.stages[6].cpu_ms_p95` | `2.309` |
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
| `garden.stages[6].geometry.gpu_ms_p50` | `8.954` |
| `garden.stages[6].geometry.gpu_ms_p95` | `9.44` |
| `garden.stages[6].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[6].geometry.stream_budget_kb` | `4096` |
| `garden.stages[6].geometry.stream_cap_mb` | `96` |
| `garden.stages[6].geometry.streamed_bytes` | `0` |
| `garden.stages[6].gpu_ms_p50.occlusion_early` | `0.216` |
| `garden.stages[6].gpu_ms_p50.occlusion_late` | `0.045` |
| `garden.stages[6].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[6].gpu_ms_p50.pyramid` | `0.224` |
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
| `garden.stages[6].shadow_ms_mean` | `0.698` |
| `garden.stages[6].shadow_ms_p95` | `0.945` |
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
