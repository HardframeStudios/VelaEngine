# Optimizing Vela Applications

Features: `default-features = false`, `pipeline-cache`, `instance-uv-phase`, `instance-materials`, `texture-render-target`, `texture-buckets*`, `forward-ao`, `forward-transmittance`, `forward-hooks`, `shell-clip`, `voxel-cache`, `diagnostics`, `devtools`.

## Contents

- [Cargo Features & Shader Size](#cargo-features--shader-size)
- [Batching, Instancing & Materials](#batching-instancing--materials)
- [Startup & Pipeline Prewarming](#startup--pipeline-prewarming)
- [Shadows, Culling & Pass Reuse](#shadows-culling--pass-reuse)
- [Picking, Physics & CPU Hot Loops](#picking-physics--cpu-hot-loops)
- [Profiling & Regression Counters](#profiling--regression-counters)

## Cargo Features & Shader Size

- **Start from `default-features = false`:** `default` pulls `example-sound`, `pelagia`, `clouds`, and `virtual-geometry`. Enable only the features the app uses.
- **Shader compile & fragment cost follow Cargo features, not runtime flags:** `csm`, `clustered-lights`, `height-fog`, `volumetric-fog`, `pbr-parallax`, and `parallax` compile code into shaders even when disabled at runtime. Omit unused shading stages to cut binary size, pipeline compile time, and register pressure.
- **Keep offline tools out of runtime binaries:** tetrahedral volume baking (`vela-bake/volume`) and mesh compression (`vela-bake/compress-geometry`) stay offline; runtime apps only enable `asset-volume`, `asset-compress`, or `shell-clip` when needed.

## Batching, Instancing & Materials

- **Batch repeated geometry with `InstancedMesh`:** one `InstancedMesh` draws in a single batch and uploads only changed rows via `InstanceBuffer` / GPU scatter.
- **Vary UVs without duplicating geometry (`instance-uv-phase`):** call `inst.set_uv_phase_at(i, phase)` on `gpu::Renderer::with_textures` or `with_materials` instead of pooling copies with shifted UVs (zero extra SSBO or vertex stride when unused).
- **Vary material/array slots without splitting batches (`instance-materials`):** call `inst.set_material_id_at(i, Some(slot))` / `set_material_ids(&slots)` on `InstancedMesh` to address different `MaterialTable` entries or `with_textures` array layers in one draw call.
- **Avoid `AlphaMode::Mask` on large opaque shapes:** cutouts disable early-Z / hidden-surface removal on tile GPUs; prefer geometry for sparse large openings. Keep `settings.split_cutouts = false` for exact comparisons, enable only under heavy cutout overdraw (`split_shadow_cutouts = true` is safe by default).
- **Update dirty material layers on the GPU (`texture-render-target`):** edit via `Texture::layer_view` and run `gpu::LayerMipGenerator::generate_layer(&device, &mut encoder, &tex, layer, filter)` to rebuild mips for the dirty layer only (zero CPU readback, sibling layers untouched).

## Startup & Pipeline Prewarming

- **Share `GpuScene` across renderers:** `let shared = gpu::GpuScene::shared(&device); renderer.share_gpu_scene(shared);` uploads vertices, indices, and instances once (keep `gpu::lock_scene` guards short).
- **Separate PBR shader compilation from texture allocation:** precompile `gpu::pbr::PbrPipelines::with_options(&device, format, PbrPipelineOptions { wraps, warm_blend, warm_uv_phase })` during massing/loading, then call `renderer.attach_materials(table, pipelines)?` to upgrade in place without rebuilding pipelines or re-uploading geometry.
- **Warm lazy paths upfront:** call `renderer.prewarm(clouds)` (`pipeline-cache`), wrap pipeline creation in `gpu::PipelineLibrary::new(&device).scope(|| ...)`, and on `wasm32` await `pipe.frame_pipelines(&scene).compile().await` (after configuring settings, `set_materials`, `enable_post`) before the first frame, then schedule `pipe.pipelines().compile_each()`.

## Shadows, Culling & Pass Reuse

- **Cache static directional shadows on camera-only flythroughs (`gpu::Renderer`):** enable `renderer.enable_shadow_cache(ShadowCache::new())`. Unchanged casters and frustum skip caster extraction, upload, and `draw_shadows`; call `renderer.bump_shadow_caster_revision()` when doors, cuts, or custom casters change.
- **Avoid graph epoch churn for secondary cameras / PiP:** use `list.extract_at(&scene, cam, world_affine, w, h)` or `pipe.capture_extent_at(&scene, cam, world_mat4, [w, h])` instead of mutating a scene `Transform`.
- **Reuse the forward opaque pass instead of duplicating renderers:** call `renderer.render_with_opaque_hook(&queue, &mut scene, cam, &target, |r, encoder, target, depth| ...)` to run deposit/receiver/AO passes between opaque and blended draws.
- **Share scene bind groups in `Equal`-depth receiver passes:** pair `begin_load_pass(..., true)` with `ScenePipelineSpec::blended(...).with_layout(&scene_pipeline_layout(&device)).with_depth_compare(wgpu::CompareFunction::Equal)`.
- **Prefer lightweight forward extensions over full HDR when only one effect is needed:** `forward-ao` (`renderer.set_forward_ao(Some(ForwardAoOptions::default()))`, zero-cost when `None`), `forward-transmittance` (`SunTransmittanceProjector`, zero runtime shader compiler), `forward-hooks` (`ForwardPbrShader`), and `pbr-glass` (`with_diffuse_transmission`).
- **Cascade shadow tuning (`LightingPipeline`):** set `lod_fade_scale = 0.0` in `CascadeConfig` for pure depth-only shadow draws without `discard` cross-fade; mark static shadow casters with `mesh.as_static()`.

## Picking, Physics & CPU Hot Loops

- **Nearest-only scene picking:** prefer `raycaster.intersect_scene_nearest(&scene)` (zero hit-vector allocation, progressive distance tightening) over `intersect_scene(&scene)` when only the closest hit matters. When picking from `RenderList::pick(ndc)`, map `hit.instance` back to the `InstancedMesh` transform index via `list.local_instance_index(hit.instance)`.
- **Physics fast paths (`spatial`, `voxel-cache`):** use `SpatialWorld::raycast_any` for boolean occlusion, `overlaps_aabb` for broadphase queries, `raycast::PreparedRay::new(ray)` for repeated tests, and `PlanePatchCache::sync_dynamic` once per tick (invalidate static cells via `clear_static` instead of `clear` to keep dynamic blocks intact).
- **Procedural & SIMD batch kernels:** build parametric grids with `Geometry::surface_grid_with_uvs` (avoids per-vertex `round(v * rows)` recovery); use `simd::{Boxes, cull_boxes, cull_spheres, transform_boxes, compute_sphere_epos14}` for batch culling/bounds.
- **Incremental change tracking & zero-alloc loops:** read `Column::changed_since(epoch)` / `rows_since(epoch)` instead of full-table scans; retain `RenderList`, `IndexedSurfaceClipper`, `PlanePatchCache`, and `Vec::with_capacity` scratch across frames; iterate fixed strides with `slice.as_chunks::<N>()` and `copy_from_slice`.
- **Parallelize pure CPU generation:** use `workers::parallel_fill_with(&mut out, n, |i| ...)` (zero allocation, no `Mutex`) over manual locking.

## Profiling & Regression Counters

- **CPU frame & system spans:** `diagnostics::FrameTimes::<120>::default()` (`mean_ms`, `p95_ms`, `max_ms`), `list.extract_ms`, `list.stats()`, `renderer.uploaded_bytes`, `app.profile = Some(Vec::with_capacity(32))` (`devtools`).
- **GPU pass timings & stalls:** `pipe.extractor.telemetry.timings` (`PassTimings`: `total_ms()`, `active_ms`, `frame_ms`, `local_shadows_ms`, `mip_blur_ms`, `optics_ms`, `post_ms`, `reallocated`), `renderer.buffer_stats()`, `renderer.shadow_cache` (`hits`/`misses`), `vela::shader::gpu_bridge::stalls()`, headless `preview` `--benchmark` (`first_draw_ms` vs `wall_ms`).
