//! Feature-gated bridge connecting [`vela_lighting`] Stages 1-6 to Vela's
//! [`Scene`], [`RenderList`], and wgpu geometry buffers.

pub use vela_lighting::*;

use crate::{
    geometry::Mesh,
    scene::Scene,
    store::VACANT,
    view::{Light, RenderList},
};
#[cfg(any(feature = "clustered-lights", feature = "gpu"))]
use glam::Vec3;
#[cfg(feature = "clustered-lights")]
use glam::Vec4;
use std::num::NonZeroU32;

#[cfg(feature = "gpu")]
use crate::gpu::{BufferTooLarge, Buffers, Stream, wgpu as w};
#[cfg(feature = "csm")]
use crate::{
    geometry::Geometry,
    view::{Batch, Instance},
};
#[cfg(any(feature = "csm", feature = "gpu"))]
use std::collections::HashMap;

/// Convert Vela's core [`Light`] into a [`SunLight`] with explicit angular penumbra scale.
pub fn sun_from_light(light: Light, source_radius: f32) -> SunLight {
    SunLight {
        direction: light.direction,
        radiance: light.radiance,
        sky: light.sky,
        ground: light.ground,
        source_radius,
    }
}

/// Build a [`CameraSliceInput`] directly from an extracted [`RenderList`].
pub fn camera_slice_from_view(view: &RenderList) -> CameraSliceInput {
    CameraSliceInput::from_matrices(
        view.view_matrix(),
        view.projection_matrix(),
        view.eye(),
        view.near,
        view.far,
        view.parallel().is_some(),
    )
}

/// Encode per-mesh `cast_contact_shadows` flag in the roughness sign of an extracted view
/// (consumed by `prepass.wesl`; `forward_lit.wesl` uses `abs(rough)`).
pub fn tag_contact_shadow_casters(scene: &Scene, view: &mut RenderList) {
    let Some(meshes) = scene.components.get::<Mesh>() else {
        return;
    };
    for (inst, &id) in view.instances.iter_mut().zip(view.objects.iter()) {
        if let Some(m) = meshes.get(id) {
            let rough = inst.emission_roughness[3].abs().clamp(0.08, 1.0);
            inst.emission_roughness[3] = if m.cast_contact_shadows {
                rough
            } else {
                -rough
            };
        }
    }
}

/// Extracted shadow caster list for one cascade bucket (static, movable, or combined).
#[cfg(feature = "csm")]
#[derive(Default)]
pub struct CasterList {
    pub instances: Vec<Instance>,
    pub batches: Vec<Batch>,
    pub groups: HashMap<usize, usize>,
    pub visible: Vec<(usize, usize)>,
    pub triangles: u64,
}

#[cfg(feature = "csm")]
impl CasterList {
    pub fn clear(&mut self) {
        self.instances.clear();
        self.batches.clear();
        self.groups.clear();
        self.visible.clear();
        self.triangles = 0;
    }

    pub fn push(&mut self, geometry: &Geometry, mesh_row: usize) {
        let key = geometry.key();
        let batch = *self.groups.entry(key).or_insert_with(|| {
            self.batches.push(Batch {
                geometry: geometry.clone(),
                instances: 0..0,
            });
            self.batches.len() - 1
        });
        self.batches[batch].instances.end += 1;
        self.visible.push((batch, mesh_row));
    }

    pub fn finalize(&mut self, scene: &Scene, meshes: &crate::store::Column<Mesh>) {
        let mut offset = 0u32;
        self.triangles = 0;
        for b in &mut self.batches {
            let count = b.instances.end;
            self.triangles += count as u64 * (b.geometry.indices().len() / 3) as u64;
            b.instances = offset..offset;
            offset += count;
        }
        self.instances
            .resize(self.visible.len(), Instance::default());
        for &(batch, row) in &self.visible {
            let dst = self.batches[batch].instances.end as usize;
            self.batches[batch].instances.end += 1;
            let id = meshes.ids[row];
            if let Some(&world) = scene.slot_world(id) {
                self.instances[dst] = Instance::new(world, meshes.values[row].material);
            }
        }
    }
}

/// Single-pass SIMD multi-cascade caster extractor and frustum-culled local light extractor.
#[derive(Default)]
pub struct SceneLightingExtractor {
    pub static_revision: u64,
    pub last_scene_id: Option<NonZeroU32>,
    pub last_graph_epoch: u64,
    pub last_mesh_epoch: u64,
    pub last_removals: u64,
    pub last_static_count: usize,
    pub initialized: bool,
    pub movable_rows: Vec<u32>,
    #[cfg(feature = "csm")]
    pub cascades: Option<csm::CascadeSet>,
    #[cfg(feature = "csm")]
    pub static_lists: [CasterList; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub movable_lists: [CasterList; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub combined_lists: [CasterList; csm::MAX_CASCADES],
    #[cfg(feature = "shadow-cache")]
    pub shadow_cache: cache::ShadowCache,
    #[cfg(feature = "shadow-cache")]
    pub cache_plan: cache::ShadowCachePlan,
    #[cfg(feature = "clustered-lights")]
    pub local_lights: Vec<cluster::GpuLocalLight>,
    pub movable_cascade_mask: u8,
    pub telemetry: LightingTelemetry,
}

impl SceneLightingExtractor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Force static shadow cache invalidation (e.g. after bulk world rebuild).
    pub fn invalidate_static_shadows(&mut self) {
        self.static_revision = self.static_revision.wrapping_add(1);
        #[cfg(feature = "shadow-cache")]
        self.shadow_cache.invalidate();
    }

    /// O(1) idle / O(moved) fast-path check detecting whether any `static_caster` mesh
    /// changed in `scene` and maintaining the compact `movable_rows` index.
    pub fn refresh_static_revision(&mut self, scene: &Scene) -> u64 {
        let meshes = scene.components.get::<Mesh>();
        let mesh_epoch = meshes.map_or(0, |m| m.epoch);
        let scene_changed = self.last_scene_id != Some(scene.id);
        let removals_changed = scene.graph.removals != self.last_removals;
        let mesh_changed = mesh_epoch != self.last_mesh_epoch;
        let graph_changed = scene.graph.epoch != self.last_graph_epoch;

        if self.initialized
            && !scene_changed
            && !removals_changed
            && !mesh_changed
            && !graph_changed
        {
            return self.static_revision;
        }

        // Fast O(moved) path: single Graph::sync() with no mesh column mutations.
        if self.initialized
            && !scene_changed
            && !removals_changed
            && !mesh_changed
            && graph_changed
            && scene.graph.epoch == self.last_graph_epoch.wrapping_add(1)
        {
            if let Some(meshes) = meshes {
                for &slot in &scene.graph.last_synced {
                    let row = meshes.sparse.get(slot as usize).copied().unwrap_or(VACANT);
                    if row != VACANT
                        && let Some(mesh) = meshes.values.get(row as usize)
                        && mesh.static_caster
                    {
                        self.static_revision = self.static_revision.wrapping_add(1);
                        break;
                    }
                }
            }
            self.last_graph_epoch = scene.graph.epoch;
            return self.static_revision;
        }

        // Full scan fallback: first frame, scene swap, removals, mesh column mutation,
        // or multiple skipped Graph::sync() epochs.
        let mut static_count = 0usize;
        let mut mutated = self.initialized && (scene_changed || removals_changed || mesh_changed);
        self.movable_rows.clear();
        if let Some(meshes) = meshes {
            for (row, (&id, mesh)) in meshes.ids.iter().zip(&meshes.values).enumerate() {
                if mesh.static_caster {
                    static_count += 1;
                    if !mutated
                        && let Some(node) = scene.graph.nodes.get(id.index())
                        && node.epoch > self.last_graph_epoch
                    {
                        mutated = true;
                    }
                } else if mesh.cast_shadows {
                    self.movable_rows.push(row as u32);
                }
            }
        }
        if mutated || (self.initialized && static_count != self.last_static_count) {
            self.static_revision = self.static_revision.wrapping_add(1);
        }
        self.last_scene_id = Some(scene.id);
        self.last_graph_epoch = scene.graph.epoch;
        self.last_mesh_epoch = mesh_epoch;
        self.last_removals = scene.graph.removals;
        self.last_static_count = static_count;
        self.initialized = true;
        self.static_revision
    }

    /// Extract cascades, single-pass SIMD shadow casters, and visible local lights.
    pub fn extract(
        &mut self,
        scene: &Scene,
        view: &RenderList,
        sun: SunLight,
        settings: &LightingSettings,
        width: u32,
        height: u32,
    ) {
        let cam = camera_slice_from_view(view);
        let static_rev = self.refresh_static_revision(scene);
        let _ = (cam, static_rev, width, height, sun, settings);

        #[cfg(feature = "csm")]
        self.extract_shadows(scene, &cam, sun, settings, static_rev);

        #[cfg(feature = "clustered-lights")]
        self.extract_local_lights(scene, view, settings, width, height);
    }

    #[cfg(feature = "csm")]
    pub fn extract_shadows(
        &mut self,
        scene: &Scene,
        cam: &CameraSliceInput,
        sun: SunLight,
        settings: &LightingSettings,
        static_rev: u64,
    ) {
        if !settings.stage_enabled(STAGE_CSM) {
            self.cascades = None;
            self.movable_cascade_mask = 0;
            self.telemetry.active_cascades = 0;
            self.telemetry.static_shadow_instances = 0;
            self.telemetry.movable_shadow_instances = 0;
            return;
        }

        #[cfg(feature = "shadow-cache")]
        let mut set = csm::build_cascades(cam, sun.direction, &settings.csm);
        #[cfg(not(feature = "shadow-cache"))]
        let set = csm::build_cascades(cam, sun.direction, &settings.csm);
        let count = set.count;
        self.telemetry.active_cascades = count as u32;

        #[cfg(feature = "shadow-cache")]
        let (caching_active, rebuild_static_mask) = {
            let mut cache_cfg = settings.cache;
            cache_cfg.enabled &= settings.stage_enabled(STAGE_SHADOW_CACHE);
            let plan = self.shadow_cache.evaluate(
                &cache_cfg,
                &settings.csm,
                sun.direction,
                static_rev,
                &mut set,
            );
            self.cache_plan = plan;
            self.telemetry.cache_hits_frame = plan.frame_hits;
            self.telemetry.cache_misses_frame = plan.frame_misses;
            self.telemetry.cache_hits_total = self.shadow_cache.total_hits;
            self.telemetry.cache_misses_total = self.shadow_cache.total_misses;
            (plan.caching_active, plan.rebuild_static_mask)
        };
        #[cfg(not(feature = "shadow-cache"))]
        let (caching_active, rebuild_static_mask) = {
            let _ = static_rev;
            (false, ((1u16 << count) - 1) as u8)
        };

        for i in 0..count {
            self.static_lists[i].clear();
            self.movable_lists[i].clear();
            self.combined_lists[i].clear();
        }

        let Some(meshes) = scene.components.get::<Mesh>() else {
            self.cascades = Some(set);
            return;
        };

        let simd = set.simd;
        let texels = [
            set.slices[0].texel_size,
            set.slices[1].texel_size,
            set.slices[2].texel_size,
            set.slices[3].texel_size,
        ];

        let use_movable_fast_path = caching_active
            && rebuild_static_mask == 0
            && self.initialized
            && self.last_scene_id == Some(scene.id)
            && self.last_mesh_epoch == meshes.epoch;

        if use_movable_fast_path {
            // O(movable) fast path: all 4 static shadow layers hit cache, so skip every static mesh.
            for &row_u32 in &self.movable_rows {
                let row = row_u32 as usize;
                let id = meshes.ids[row];
                let mesh = &meshes.values[row];
                let Some(&model) = scene.slot_visible_world(id) else {
                    continue;
                };
                let bounds = mesh.bounds().transformed(model);
                let mut mask = simd.cull_aabb_mask(bounds.center, bounds.half_size);
                if mask == 0 {
                    continue;
                }
                let has_lod = mesh.has_lod();
                let inv_scale = if has_lod {
                    1.0 / crate::view::stretch(model.matrix3).max(1e-6)
                } else {
                    1.0
                };
                while mask != 0 {
                    let c = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let geom = if has_lod && c >= 1 {
                        mesh.select(texels[c] * 1.5 * inv_scale)
                    } else {
                        mesh.geometry()
                    };
                    self.movable_lists[c].push(geom, row);
                }
            }
        } else {
            // Single-pass extraction over all meshes with SIMD 4-cascade light-box culling.
            for (row, (&id, mesh)) in meshes.ids.iter().zip(&meshes.values).enumerate() {
                if !mesh.cast_shadows {
                    continue;
                }
                if caching_active && mesh.static_caster && rebuild_static_mask == 0 {
                    continue;
                }
                let Some(&model) = scene.slot_visible_world(id) else {
                    continue;
                };
                let bounds = mesh.bounds().transformed(model);
                let mut mask = simd.cull_aabb_mask(bounds.center, bounds.half_size);
                if mask == 0 {
                    continue;
                }
                if caching_active && mesh.static_caster {
                    mask &= rebuild_static_mask;
                    if mask == 0 {
                        continue;
                    }
                }

                let has_lod = mesh.has_lod();
                let inv_scale = if has_lod {
                    1.0 / crate::view::stretch(model.matrix3).max(1e-6)
                } else {
                    1.0
                };
                while mask != 0 {
                    let c = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let geom = if has_lod && c >= 1 {
                        mesh.select(texels[c] * 1.5 * inv_scale)
                    } else {
                        mesh.geometry()
                    };
                    if caching_active {
                        if mesh.static_caster {
                            self.static_lists[c].push(geom, row);
                        } else {
                            self.movable_lists[c].push(geom, row);
                        }
                    } else {
                        self.combined_lists[c].push(geom, row);
                    }
                }
            }
        }

        let mut static_total = 0u32;
        let mut movable_total = 0u32;
        let mut movable_mask = 0u8;
        for i in 0..count {
            if caching_active {
                if (rebuild_static_mask & (1u8 << i)) != 0 {
                    self.static_lists[i].finalize(scene, meshes);
                    static_total += self.static_lists[i].instances.len() as u32;
                }
                self.movable_lists[i].finalize(scene, meshes);
                let mov_len = self.movable_lists[i].instances.len() as u32;
                movable_total += mov_len;
                if mov_len > 0 {
                    movable_mask |= 1u8 << i;
                }
            } else {
                self.combined_lists[i].finalize(scene, meshes);
                movable_total += self.combined_lists[i].instances.len() as u32;
            }
        }
        #[cfg(feature = "shadow-cache")]
        if caching_active {
            self.shadow_cache
                .record_composite_state(count, movable_mask);
        }
        self.movable_cascade_mask = if caching_active { movable_mask } else { 0 };
        self.telemetry.static_shadow_instances = static_total;
        self.telemetry.movable_shadow_instances = movable_total;
        self.cascades = Some(set);
    }

    #[cfg(feature = "clustered-lights")]
    pub fn extract_local_lights(
        &mut self,
        scene: &Scene,
        view: &RenderList,
        settings: &LightingSettings,
        width: u32,
        height: u32,
    ) {
        self.local_lights.clear();
        self.telemetry.grid_cells = settings.light_grid.total_cells(width, height);
        if !settings.stage_enabled(STAGE_CLUSTERED_LIGHTS) || !settings.light_grid.enabled {
            self.telemetry.visible_local_lights = 0;
            return;
        }
        let Some(lights) = scene.components.get::<cluster::LocalLight>() else {
            self.telemetry.visible_local_lights = 0;
            return;
        };
        let clip = view.view_projection();
        let [x, y, z, w] = clip.transpose().to_cols_array_2d().map(Vec4::from);
        let raw_planes = [w + x, w - x, w + y, w - y, z, w - z];
        let planes = raw_planes.map(|p| {
            let len = p.truncate().length();
            if len > 1e-6 { p / len } else { p }
        });
        let view_affine = view.view_matrix();

        for (&id, light) in lights.ids.iter().zip(&lights.values) {
            let Some(&world) = scene.slot_visible_world(id) else {
                continue;
            };
            let pos = Vec3::from(world.translation);
            let r = light.radius;
            if planes.iter().any(|p| p.dot(pos.extend(1.0)) + r < 0.0) {
                continue;
            }
            let dir = (-Vec3::from(world.matrix3.z_axis))
                .try_normalize()
                .unwrap_or(Vec3::NEG_Y);
            self.local_lights
                .push(light.pack_gpu(pos, dir, view_affine));
        }
        self.telemetry.visible_local_lights = self.local_lights.len() as u32;
    }
}

/// High-level GPU lighting pipeline bridging Vela's `Buffers` cache with [`LitRenderer`].
#[cfg(feature = "gpu")]
pub struct LightingPipeline {
    pub renderer: gpu::LitRenderer,
    pub cache: HashMap<usize, Buffers>,
    pub color: Stream,
    #[cfg(feature = "csm")]
    pub static_streams: [Stream; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub movable_streams: [Stream; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub combined_streams: [Stream; csm::MAX_CASCADES],
}

#[cfg(feature = "gpu")]
impl LightingPipeline {
    pub fn new(
        device: &w::Device,
        queue: &w::Queue,
        surface_format: w::TextureFormat,
        width: u32,
        height: u32,
        shadow_size: u32,
    ) -> Self {
        Self {
            renderer: gpu::LitRenderer::new(
                device,
                queue,
                surface_format,
                width,
                height,
                shadow_size,
            ),
            cache: HashMap::new(),
            color: Stream::default(),
            #[cfg(feature = "csm")]
            static_streams: std::array::from_fn(|_| Stream::default()),
            #[cfg(feature = "csm")]
            movable_streams: std::array::from_fn(|_| Stream::default()),
            #[cfg(feature = "csm")]
            combined_streams: std::array::from_fn(|_| Stream::default()),
        }
    }

    pub fn depth_view(&self) -> &w::TextureView {
        self.renderer.depth_view()
    }

    /// Upload geometry/instance streams and all lighting uniforms for one frame.
    pub fn prepare(
        &mut self,
        queue: &w::Queue,
        view: &RenderList,
        extracted: &mut SceneLightingExtractor,
        sun: SunLight,
        settings: LightingSettings,
        extent: [u32; 2],
    ) -> Result<(), BufferTooLarge> {
        extracted.telemetry.timings = self.renderer.poll_timings();
        self.cache.retain(|_, g| g.owner.strong_count() > 0);
        let limit = self.renderer.device.limits().max_buffer_size;
        let required = size_of_val(view.instances()) as u64;
        if required > limit {
            return Err(BufferTooLarge { required, limit });
        }
        self.color
            .upload(&self.renderer.device, queue, view, &mut self.cache);

        #[cfg(feature = "csm")]
        if let Some(cascades) = &extracted.cascades {
            let count = cascades.count.min(csm::MAX_CASCADES);
            #[cfg(feature = "shadow-cache")]
            let (caching, rebuild_mask) = (
                extracted.cache_plan.caching_active,
                extracted.cache_plan.rebuild_static_mask,
            );
            #[cfg(not(feature = "shadow-cache"))]
            let (caching, rebuild_mask) = (false, 0x0Fu8);

            for i in 0..count {
                if caching {
                    if (rebuild_mask & (1u8 << i)) != 0 {
                        upload_caster_stream(
                            &mut self.static_streams[i],
                            &self.renderer.device,
                            queue,
                            &extracted.static_lists[i],
                            &mut self.cache,
                        );
                    }
                    upload_caster_stream(
                        &mut self.movable_streams[i],
                        &self.renderer.device,
                        queue,
                        &extracted.movable_lists[i],
                        &mut self.cache,
                    );
                } else {
                    upload_caster_stream(
                        &mut self.combined_streams[i],
                        &self.renderer.device,
                        queue,
                        &extracted.combined_lists[i],
                        &mut self.cache,
                    );
                }
            }
        }

        #[cfg(feature = "shadow-cache")]
        let hit_mask = extracted.cache_plan.hit_mask;
        #[cfg(not(feature = "shadow-cache"))]
        let hit_mask = 0u8;

        let inputs = gpu::FrameInputs {
            camera: camera_slice_from_view(view),
            sun,
            settings,
            width: extent[0],
            height: extent[1],
            cache_hit_mask: hit_mask,
            movable_cascade_mask: extracted.movable_cascade_mask,
            #[cfg(feature = "csm")]
            cascades: extracted.cascades.as_ref(),
            #[cfg(feature = "clustered-lights")]
            local_lights: &extracted.local_lights,
            #[cfg(not(any(feature = "csm", feature = "clustered-lights")))]
            _marker: std::marker::PhantomData,
        };
        self.renderer.upload_frame(queue, &inputs);
        Ok(())
    }

    /// Encode all active lighting passes into `encoder`, resolving into `target`.
    pub fn encode(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: &w::TextureView,
        extracted: &SceneLightingExtractor,
        clear: Vec3,
    ) {
        let main_draws = resolve_draws(&self.color, &self.cache);
        let main_ref = gpu::MeshStreamRef {
            instance_buffer: self.color.buffer.as_ref(),
            draws: &main_draws,
        };

        #[cfg(feature = "csm")]
        let static_vecs: [Vec<gpu::IndexedDraw<'_>>; 4] =
            std::array::from_fn(|i| resolve_draws(&self.static_streams[i], &self.cache));
        #[cfg(feature = "csm")]
        let movable_vecs: [Vec<gpu::IndexedDraw<'_>>; 4] =
            std::array::from_fn(|i| resolve_draws(&self.movable_streams[i], &self.cache));
        #[cfg(feature = "csm")]
        let combined_vecs: [Vec<gpu::IndexedDraw<'_>>; 4] =
            std::array::from_fn(|i| resolve_draws(&self.combined_streams[i], &self.cache));

        #[cfg(feature = "csm")]
        let shadow_inputs = {
            let cascade_count = extracted.cascades.map_or(0, |c| c.count);
            #[cfg(feature = "shadow-cache")]
            let (caching_active, rebuild_static_mask, composite_clean_mask, hit_mask) = (
                extracted.cache_plan.caching_active,
                extracted.cache_plan.rebuild_static_mask,
                extracted.cache_plan.composite_clean_mask,
                extracted.cache_plan.hit_mask,
            );
            #[cfg(not(feature = "shadow-cache"))]
            let (caching_active, rebuild_static_mask, composite_clean_mask, hit_mask) =
                (false, 0x0Fu8, 0u8, 0u8);

            gpu::ShadowPassInputs {
                cascade_count,
                caching_active,
                rebuild_static_mask,
                composite_clean_mask,
                hit_mask,
                static_streams: std::array::from_fn(|i| gpu::MeshStreamRef {
                    instance_buffer: self.static_streams[i].buffer.as_ref(),
                    draws: &static_vecs[i],
                }),
                movable_streams: std::array::from_fn(|i| gpu::MeshStreamRef {
                    instance_buffer: self.movable_streams[i].buffer.as_ref(),
                    draws: &movable_vecs[i],
                }),
                combined_streams: std::array::from_fn(|i| gpu::MeshStreamRef {
                    instance_buffer: self.combined_streams[i].buffer.as_ref(),
                    draws: &combined_vecs[i],
                }),
            }
        };
        #[cfg(not(feature = "csm"))]
        let shadow_inputs = {
            let _ = extracted;
            gpu::ShadowPassInputs::default()
        };

        self.renderer
            .encode_frame(encoder, target, &main_ref, &shadow_inputs, clear);
    }
}

#[cfg(all(feature = "gpu", feature = "csm"))]
pub fn upload_caster_stream(
    stream: &mut Stream,
    device: &w::Device,
    queue: &w::Queue,
    list: &CasterList,
    cache: &mut HashMap<usize, Buffers>,
) {
    stream.draws.clear();
    if list.instances.is_empty() {
        return;
    }
    let bytes = bytemuck::cast_slice(&list.instances);
    let size = bytes.len() as u64;
    if stream.buffer.as_ref().is_none_or(|b| b.size() < size) {
        stream.buffer = Some(
            device.create_buffer(&w::BufferDescriptor {
                label: Some("vela-lighting shadow instances"),
                size: size
                    .next_power_of_two()
                    .min(device.limits().max_buffer_size),
                usage: w::BufferUsages::VERTEX | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        );
    }
    let Some(buffer) = &stream.buffer else {
        return;
    };
    queue.write_buffer(buffer, 0, bytes);
    for batch in &list.batches {
        let g = &batch.geometry;
        cache
            .entry(g.key())
            .or_insert_with(|| Buffers::new(device, g));
        stream.draws.push(crate::gpu::Draw {
            key: g.key(),
            indices: g.indices().len() as u32,
            instances: batch.instances.clone(),
        });
    }
}

#[cfg(feature = "gpu")]
pub fn resolve_draws<'a>(
    stream: &Stream,
    cache: &'a HashMap<usize, Buffers>,
) -> Vec<gpu::IndexedDraw<'a>> {
    stream
        .draws
        .iter()
        .filter_map(|d| {
            let g = cache.get(&d.key)?;
            Some(gpu::IndexedDraw {
                vertices: &g.vertices,
                indices: &g.indices,
                index_count: d.indices,
                instances: d.instances.clone(),
            })
        })
        .collect()
}
