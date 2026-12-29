# Vela Benchmark Results (2026-12-28 · `ff7b44d`)

| Field | Value |
| --- | --- |
| Date | `2026-12-28` |
| Commit | `ff7b44d` (`ff7b44d836dba673b391f8e10286dbd8c2b4aba054f77fd8f35f87f946b05af1`) |
| GPU / Backend | AMD Radeon Graphics (RADV RENOIR) (Vulkan) |
| CPU / OS | AMD Ryzen 7 5800U with Radeon Graphics (16 cores, `x86_64-linux`) |
| SIMD Kernel | `AVX2 x8` |
| Resolution | `1280x720` headless offscreen |

## Garden Lighting Stage Sweep

| Stage Config | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre | Grd | AO | Cnt | Rays | Lit | AA | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: LDR No Shadows | 1.787 | 24.944 | 25.453 | -- | -- | -- | -- | -- | -- | 21.56 | -- | 21.71 | 39.4 |
| 1: CSM Uncached | 5.750 | 42.754 | 43.359 | 5.27 | -- | -- | -- | -- | -- | 29.72 | -- | 35.12 | 23.2 |
| 1+2: CSM + Shadow Cache | 2.090 | 36.681 | 37.114 | 0.76 | -- | -- | -- | -- | -- | 32.04 | -- | 32.92 | 27.0 |
| 1-3: + HDR + Prepass Split | 1.738 | 17.154 | 18.009 | 0.74 | 8.53 | -- | -- | -- | -- | 2.59 | 0.50 | 13.47 | 57.5 |
| 1-5: + GTAO/Bent + Contact | 1.660 | 18.775 | 20.019 | 0.74 | 8.45 | -- | 1.27 | 0.49 | -- | 2.74 | 0.50 | 15.32 | 52.3 |
| 1-6: All enabled stages | 1.776 | 19.470 | 20.171 | 0.75 | 8.56 | -- | 1.27 | 0.49 | -- | 2.75 | 0.49 | 15.49 | 50.8 |
| Sunset: + Haze + Shafts | 1.909 | 23.704 | 24.364 | 0.74 | 8.48 | -- | 1.28 | 0.49 | 1.91 | 4.93 | 0.51 | 19.58 | 41.8 |

### Garden A/B Feature Matrix

| Config | Upload (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | Shd | Pre+Lt | Pyr+Oc | Rays | Lit | GPU p50 (ms) | Wall FPS | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ab: retained table | 143792 | 1.940 | 23.877 | 24.302 | 0.75 | 9.52 | -- | 1.94 | 4.94 | 20.18 | 41.4 | -- |
| ab: no retained table | 7792480 | 6.009 | 28.889 | 29.833 | 0.75 | 9.63 | -- | 1.94 | 4.94 | 20.23 | 34.2 | -- |
| ab: 512 mesh edits/frame | 302128 | 2.255 | 24.736 | 25.211 | 0.78 | 9.63 | -- | 1.93 | 4.95 | 20.21 | 39.9 | -- |
| ab: clusters | 143792 | 1.817 | 23.550 | 24.128 | 0.75 | 9.14 | 0.14 | 1.94 | 4.93 | 19.90 | 41.9 | -- |
| ab: clusters + occlusion | 143792 | 1.797 | 23.448 | 24.147 | 0.74 | 8.52 | 0.50 | 1.94 | 4.95 | 19.60 | 42.1 | 4259/15703 |

### Garden CPU & SIMD Micro-benchmarks (97406 meshes, AVX2 x8)

| Operation | Scalar | Active (AVX2 x8) | Speedup |
| --- | ---: | ---: | ---: |
| `simd::cull_boxes` | 0.618 ms | 0.088 ms | 7.01x |
| `simd::cull_boxes_slabs` (4x) | 1.442 ms | 0.204 ms | 7.06x |
| `InstanceTable::rebuild` vs `sync` (kinetic) | 2.881 ms | 0.108 ms | -- |
| `RenderList::extract` (kinetic vs +512 edits) | 1.451 ms | 1.441 ms | -- |
| `Scene::get_mut::<Mesh>` | -- | 6.63 ns/op | -- |

### Garden Shader Pipeline Benchmark (GLSL #version 450 vs TSL Arena -> Common Contract -> WGSL -> wgpu)

| Compiler Stage | Median (us) | Notes |
| --- | ---: | --- |
| TSL `NodeMaterial::compile` (Woodland) | 1478.3 | 4.02x vs GLSL #450 |
| GLSL #450 `compile_glsl_str` (Woodland) | 5946.7 | includes `lighting.glsl` |
| GLSL #450 `compile_glsl_str` (`scene.glsl`) | 5537.8 | built-in forward+shadow |
| Validate all 18 contracts (5 root + 13 lighting) | 91262.4 | Naga IR + binding/layout check |

| Pipeline (97406 meshes, 12825 visible) | Compile (us) | WGSL (B) | CPU p50 (ms) | Frm p50 (ms) | Frm p95 (ms) | GPU p50 (ms) | Wall FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shader: built-in GLSL (trusted) | 0.0 | 20215 | 3.701 | 107.564 | 108.471 | 9.20 | 9.3 |
| shader: runtime GLSL #450 | 5946.7 | 16550 | 3.728 | 106.775 | 107.358 | 8.35 | 9.3 |
| shader: runtime TSL NodeMaterial | 1478.3 | 7820 | 3.718 | 108.041 | 109.299 | 9.64 | 9.2 |

Visual parity (GLSL #450 vs TSL `NodeMaterial`): **PSNR 42.34 dB**, mean channel diff **0.8546 / 255**.

## Volumetric & Fog Implementations

| Preset | CPU p50 (ms) | Frame p50 (ms) | FPS | God-Rays (ms) | Froxel (ms) | Lighting (ms) | GPU Total (ms) | LFVs | Froxels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0: Baseline (No Volumetrics) | 0.80 | 11.04 | 90.0 | -- | -- | 4.33 | 9.62 | 0 | 0 |
| 1: Koschmieder + SkyDissolve | 0.65 | 12.14 | 81.5 | -- | -- | 5.66 | 10.84 | 0 | 0 |
| 2: DualHeight + Mie23 | 0.73 | 13.11 | 75.8 | -- | -- | 6.36 | 11.57 | 0 | 0 |
| 3: Analytic Local Fog | 1.07 | 14.36 | 69.9 | -- | -- | 6.96 | 12.25 | 6 | 0 |
| 4: CSM God-Rays + JBU | 1.07 | 16.21 | 62.1 | 3.08 | -- | 5.69 | 14.03 | 0 | 0 |
| 5: 3D Froxel + Far Handoff | 1.12 | 14.00 | 71.4 | -- | 1.03 | 5.51 | 11.85 | 6 | 230400 |
| 6: All 5 Combined | 1.18 | 14.29 | 69.6 | 0.18 | 1.03 | 5.52 | 12.03 | 6 | 230400 |

### Volumetric CPU & SIMD Micro-benchmarks (`x86_64 AVX2+FMA`)

| Kernel | Scalar (ms) | SIMD (ms) | Speedup |
| --- | ---: | ---: | ---: |
| `fast_exp2` + `fast_erf` (1M floats) | 4.685 | 1.185 | 3.96x |
| Dual-Layer Height + Mie23 (1280x720 rays) | 74.906 | 15.780 | 4.75x |
| Height Fog + Per-Ray Inputs (64 camera tiles, 16x16) | 1.542 | 0.292 | 5.28x |
| LFV 3-Stage `Z->Y->X` Tile Cull (256 vols, 338 dedup hits) | 0.122 | 0.069 | 1.78x |
| Froxel `phi1(-u)` Integration (80x45x64) | 3.455 | 0.333 | 10.38x |

## `garden`

| Field | Value |
| --- | ---: |
| `garden.ab_features[0].cluster_ranges` | `0` |
| `garden.ab_features[0].clusters_total` | `0` |
| `garden.ab_features[0].clusters_visible` | `0` |
| `garden.ab_features[0].cpu_ms_p95` | `2.069` |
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
| `garden.ab_features[0].geometry.gpu_ms_p50` | `9.516` |
| `garden.ab_features[0].geometry.gpu_ms_p95` | `9.971` |
| `garden.ab_features[0].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[0].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[0].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[0].geometry.streamed_bytes` | `0` |
| `garden.ab_features[0].gpu_ms_p50.contact` | `0.487` |
| `garden.ab_features[0].gpu_ms_p50.gtao` | `1.269` |
| `garden.ab_features[0].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[0].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[0].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[0].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[0].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[0].gpu_ms_p50.tonemap` | `0.512` |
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
| `garden.ab_features[0].shadow_ms_mean` | `0.691` |
| `garden.ab_features[0].shadow_ms_p95` | `0.85` |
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
| `garden.ab_features[1].cpu_ms_p95` | `7.025` |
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
| `garden.ab_features[1].geometry.gpu_ms_p50` | `9.631` |
| `garden.ab_features[1].geometry.gpu_ms_p95` | `10.031` |
| `garden.ab_features[1].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[1].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[1].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[1].geometry.streamed_bytes` | `0` |
| `garden.ab_features[1].gpu_ms_p50.contact` | `0.489` |
| `garden.ab_features[1].gpu_ms_p50.gtao` | `1.269` |
| `garden.ab_features[1].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[1].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[1].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[1].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[1].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[1].gpu_ms_p50.tonemap` | `0.512` |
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
| `garden.ab_features[1].shadow_ms_mean` | `0.673` |
| `garden.ab_features[1].shadow_ms_p95` | `0.806` |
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
| `garden.ab_features[2].cpu_ms_p95` | `2.693` |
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
| `garden.ab_features[2].geometry.gpu_ms_p50` | `9.632` |
| `garden.ab_features[2].geometry.gpu_ms_p95` | `10.146` |
| `garden.ab_features[2].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[2].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[2].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[2].geometry.streamed_bytes` | `0` |
| `garden.ab_features[2].gpu_ms_p50.contact` | `0.488` |
| `garden.ab_features[2].gpu_ms_p50.gtao` | `1.274` |
| `garden.ab_features[2].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[2].gpu_ms_p50.occlusion_early` | `null` |
| `garden.ab_features[2].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[2].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[2].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[2].gpu_ms_p50.tonemap` | `0.511` |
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
| `garden.ab_features[2].shadow_ms_mean` | `0.712` |
| `garden.ab_features[2].shadow_ms_p95` | `0.939` |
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
| `garden.ab_features[3].cpu_ms_p95` | `2.044` |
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
| `garden.ab_features[3].geometry.gpu_ms_p50` | `9.288` |
| `garden.ab_features[3].geometry.gpu_ms_p95` | `9.616` |
| `garden.ab_features[3].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[3].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[3].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[3].geometry.streamed_bytes` | `0` |
| `garden.ab_features[3].gpu_ms_p50.contact` | `0.486` |
| `garden.ab_features[3].gpu_ms_p50.gtao` | `1.274` |
| `garden.ab_features[3].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[3].gpu_ms_p50.occlusion_late` | `null` |
| `garden.ab_features[3].gpu_ms_p50.prepass_late` | `null` |
| `garden.ab_features[3].gpu_ms_p50.pyramid` | `null` |
| `garden.ab_features[3].gpu_ms_p50.tonemap` | `0.515` |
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
| `garden.ab_features[3].shadow_ms_mean` | `0.692` |
| `garden.ab_features[3].shadow_ms_p95` | `0.902` |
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
| `garden.ab_features[4].cpu_ms_p95` | `2.203` |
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
| `garden.ab_features[4].geometry.batch_build_us_p50` | `5.025` |
| `garden.ab_features[4].geometry.evicted_groups` | `0` |
| `garden.ab_features[4].geometry.gpu_ms_p50` | `9.028` |
| `garden.ab_features[4].geometry.gpu_ms_p95` | `9.465` |
| `garden.ab_features[4].geometry.peak_resident_bytes` | `1158536` |
| `garden.ab_features[4].geometry.stream_budget_kb` | `4096` |
| `garden.ab_features[4].geometry.stream_cap_mb` | `96` |
| `garden.ab_features[4].geometry.streamed_bytes` | `0` |
| `garden.ab_features[4].gpu_ms_p50.contact` | `0.487` |
| `garden.ab_features[4].gpu_ms_p50.gtao` | `1.271` |
| `garden.ab_features[4].gpu_ms_p50.light_grid` | `null` |
| `garden.ab_features[4].gpu_ms_p50.tonemap` | `0.51` |
| `garden.ab_features[4].lod_fade` | `0.10000000149011612` |
| `garden.ab_features[4].movable_shadow_instances` | `339` |
| `garden.ab_features[4].movable_updates[0]` | `48` |
| `garden.ab_features[4].movable_updates[1]` | `48` |
| `garden.ab_features[4].movable_updates[2]` | `24` |
| `garden.ab_features[4].movable_updates[3]` | `24` |
| `garden.ab_features[4].occlusion_stats.early_drawn` | `11444` |
| `garden.ab_features[4].occlusion_stats.late_drawn` | `0` |
| `garden.ab_features[4].shadow_ms_mean` | `0.703` |
| `garden.ab_features[4].shadow_ms_p95` | `0.928` |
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
| `garden.stages[0].cpu_ms_p95` | `2.153` |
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
| `garden.stages[0].gpu_ms_p50.occlusion_early` | `0.157` |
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
| `garden.stages[1].cpu_ms_p95` | `6.36` |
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
| `garden.stages[1].gpu_ms_p50.occlusion_early` | `0.139` |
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
| `garden.stages[1].shadow_ms_mean` | `5.308` |
| `garden.stages[1].shadow_ms_p95` | `5.658` |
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
| `garden.stages[2].cpu_ms_p95` | `2.354` |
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
| `garden.stages[2].gpu_ms_p50.occlusion_early` | `0.144` |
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
| `garden.stages[2].shadow_ms_mean` | `0.7` |
| `garden.stages[2].shadow_ms_p95` | `0.862` |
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
| `garden.stages[3].cpu_ms_p95` | `2.021` |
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
| `garden.stages[3].geometry.batch_build_us_p50` | `4.841` |
| `garden.stages[3].geometry.evicted_groups` | `0` |
| `garden.stages[3].geometry.gpu_ms_p50` | `9.076` |
| `garden.stages[3].geometry.gpu_ms_p95` | `9.899` |
| `garden.stages[3].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[3].geometry.stream_budget_kb` | `4096` |
| `garden.stages[3].geometry.stream_cap_mb` | `96` |
| `garden.stages[3].geometry.streamed_bytes` | `0` |
| `garden.stages[3].gpu_ms_p50.occlusion_early` | `0.221` |
| `garden.stages[3].gpu_ms_p50.occlusion_late` | `0.045` |
| `garden.stages[3].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[3].gpu_ms_p50.pyramid` | `0.222` |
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
| `garden.stages[3].shadow_ms_mean` | `0.707` |
| `garden.stages[3].shadow_ms_p95` | `0.887` |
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
| `garden.stages[4].cpu_ms_p95` | `2.134` |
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
| `garden.stages[4].geometry.batch_build_us_p50` | `4.866` |
| `garden.stages[4].geometry.evicted_groups` | `0` |
| `garden.stages[4].geometry.gpu_ms_p50` | `8.979` |
| `garden.stages[4].geometry.gpu_ms_p95` | `9.463` |
| `garden.stages[4].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[4].geometry.stream_budget_kb` | `4096` |
| `garden.stages[4].geometry.stream_cap_mb` | `96` |
| `garden.stages[4].geometry.streamed_bytes` | `0` |
| `garden.stages[4].gpu_ms_p50.occlusion_early` | `0.219` |
| `garden.stages[4].gpu_ms_p50.occlusion_late` | `0.046` |
| `garden.stages[4].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[4].gpu_ms_p50.pyramid` | `0.225` |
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
| `garden.stages[4].shadow_ms_mean` | `0.708` |
| `garden.stages[4].shadow_ms_p95` | `0.896` |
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
| `garden.stages[5].cpu_ms_p95` | `2.173` |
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
| `garden.stages[5].geometry.batch_build_us_p50` | `5.058` |
| `garden.stages[5].geometry.evicted_groups` | `0` |
| `garden.stages[5].geometry.gpu_ms_p50` | `9.137` |
| `garden.stages[5].geometry.gpu_ms_p95` | `9.694` |
| `garden.stages[5].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[5].geometry.stream_budget_kb` | `4096` |
| `garden.stages[5].geometry.stream_cap_mb` | `96` |
| `garden.stages[5].geometry.streamed_bytes` | `0` |
| `garden.stages[5].gpu_ms_p50.occlusion_early` | `0.223` |
| `garden.stages[5].gpu_ms_p50.occlusion_late` | `0.046` |
| `garden.stages[5].gpu_ms_p50.prepass_late` | `0.002` |
| `garden.stages[5].gpu_ms_p50.pyramid` | `0.226` |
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
| `garden.stages[5].shadow_ms_mean` | `0.698` |
| `garden.stages[5].shadow_ms_p95` | `0.882` |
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
| `garden.stages[6].cpu_ms_p95` | `2.218` |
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
| `garden.stages[6].geometry.batch_build_us_p50` | `6.446` |
| `garden.stages[6].geometry.evicted_groups` | `0` |
| `garden.stages[6].geometry.gpu_ms_p50` | `9.058` |
| `garden.stages[6].geometry.gpu_ms_p95` | `9.546` |
| `garden.stages[6].geometry.peak_resident_bytes` | `1158536` |
| `garden.stages[6].geometry.stream_budget_kb` | `4096` |
| `garden.stages[6].geometry.stream_cap_mb` | `96` |
| `garden.stages[6].geometry.streamed_bytes` | `0` |
| `garden.stages[6].gpu_ms_p50.occlusion_early` | `0.221` |
| `garden.stages[6].gpu_ms_p50.occlusion_late` | `0.046` |
| `garden.stages[6].gpu_ms_p50.prepass_late` | `0.002` |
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
| `garden.stages[6].shadow_ms_mean` | `0.687` |
| `garden.stages[6].shadow_ms_p95` | `0.896` |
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
