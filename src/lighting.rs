//! Feature-gated bridge connecting [`vela_lighting`] Stages 1-6 to Vela's
//! [`Scene`], [`RenderList`], and wgpu geometry buffers.

pub use vela_lighting::*;

use crate::{
    geometry::Mesh,
    scene::Scene,
    store::VACANT,
    view::{InstanceTable, Light, RenderList},
};
#[cfg(any(feature = "clustered-lights", feature = "gpu"))]
use glam::Vec3;
#[cfg(feature = "clustered-lights")]
use glam::Vec4;
use std::num::NonZeroU32;

#[cfg(feature = "gpu")]
use crate::gpu::{BufferTooLarge, GeometryPool, InstanceBuffer, RenderError, Stream, wgpu as w};
#[cfg(feature = "csm")]
use crate::{geometry::Geometry, simd, store::KeyMap, view::Batch};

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

/// Extracted shadow caster list for one cascade bucket (static, movable, or combined).
#[cfg(feature = "csm")]
pub struct CasterList {
    /// Mesh rows of the casters, grouped by `batches`: the row stream of the pass.
    pub rows: Vec<u32>,
    pub batches: Vec<Batch>,
    pub groups: KeyMap<usize>,
    pub visible: Vec<(usize, usize)>,
    /// Geometry key and batch of the previous push: skips the hash for runs of one geometry.
    pub last: (usize, usize),
    pub triangles: u64,
}
#[cfg(feature = "csm")]
impl Default for CasterList {
    fn default() -> Self {
        Self {
            rows: Vec::new(),
            batches: Vec::new(),
            groups: KeyMap::default(),
            visible: Vec::new(),
            last: (usize::MAX, 0),
            triangles: 0,
        }
    }
}

#[cfg(feature = "csm")]
impl CasterList {
    pub fn clear(&mut self) {
        self.rows.clear();
        self.batches.clear();
        self.groups.clear();
        self.visible.clear();
        self.last = (usize::MAX, 0);
        self.triangles = 0;
    }

    pub fn push(&mut self, geometry: &Geometry, mesh_row: usize) {
        let key = geometry.key();
        let batch = if self.last.0 == key {
            self.last.1
        } else {
            let batches = &mut self.batches;
            let batch = *self.groups.entry(key).or_insert_with(|| {
                batches.push(Batch {
                    geometry: geometry.clone(),
                    instances: 0..0,
                    clustered: 0,
                });
                batches.len() - 1
            });
            self.last = (key, batch);
            batch
        };
        self.batches[batch].instances.end += 1;
        self.visible.push((batch, mesh_row));
    }

    /// Group the pushed rows by batch into `rows`.
    pub fn finalize(&mut self) {
        let mut offset = 0u32;
        self.triangles = 0;
        for b in &mut self.batches {
            let count = b.instances.end;
            self.triangles += count as u64 * (b.geometry.indices().len() / 3) as u64;
            b.instances = offset..offset;
            offset += count;
        }
        self.rows.resize(self.visible.len(), 0);
        for &(batch, row) in &self.visible {
            let dst = self.batches[batch].instances.end as usize;
            self.batches[batch].instances.end += 1;
            self.rows[dst] = row as u32;
        }
    }
}

/// The light-space cascade boxes in the layout of the batched slab kernel.
#[cfg(feature = "csm")]
pub fn cascade_slabs(bounds: &csm::CascadeBoundsSimd) -> simd::Slabs4 {
    simd::Slabs4 {
        rows: [bounds.row_x, bounds.row_y, bounds.row_z],
        abs: [bounds.abs_x, bounds.abs_y, bounds.abs_z],
        min: [bounds.min_x, bounds.min_y, bounds.min_z],
        max: [bounds.max_x, bounds.max_y, bounds.max_z],
        active: bounds.active_mask,
    }
}

/// Reciprocal world stretch of a mesh with levels of detail, for texel-based shadow LOD.
#[cfg(feature = "csm")]
#[inline]
pub fn shadow_lod_scale(scene: &Scene, mesh: &Mesh, id: crate::scene::Object) -> Option<f32> {
    if !mesh.has_lod() {
        return None;
    }
    let model = scene.slot_world(id)?;
    Some(1.0 / crate::view::stretch(model.matrix3).max(1e-6))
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
    /// Used only when the view passed to `extract` does not mirror the scene.
    pub table: InstanceTable,
    /// One bitset of mesh rows per cascade: scratch of the batched caster cull.
    #[cfg(feature = "csm")]
    pub cascade_rows: [Vec<u64>; csm::MAX_CASCADES],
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
        if view.table.is_current(scene) {
            self.extract_shadows(scene, &cam, sun, settings, static_rev, &view.table);
        } else {
            let mut table = std::mem::take(&mut self.table);
            table.sync(scene);
            self.extract_shadows(scene, &cam, sun, settings, static_rev, &table);
            self.table = table;
        }

        #[cfg(feature = "clustered-lights")]
        self.extract_local_lights(scene, view, settings, width, height);
    }

    /// `table` must mirror `scene` (see [`InstanceTable::is_current`]): rows are mesh column rows.
    #[cfg(feature = "csm")]
    pub fn extract_shadows(
        &mut self,
        scene: &Scene,
        cam: &CameraSliceInput,
        sun: SunLight,
        settings: &LightingSettings,
        static_rev: u64,
        table: &InstanceTable,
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

        let cascade_bounds = set.simd;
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
                let (Some(mesh), Some(id)) = (meshes.values.get(row), meshes.ids.get(row)) else {
                    continue;
                };
                if row >= table.len() {
                    continue;
                }
                let bounds = table.bounds(row);
                let mut mask = cascade_bounds.cull_aabb_mask(bounds.center, bounds.half_size);
                if mask == 0 {
                    continue;
                }
                let inv_scale = shadow_lod_scale(scene, mesh, *id);
                while mask != 0 {
                    let c = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let geom = match inv_scale {
                        Some(inv_scale) if c >= 1 => mesh.select(texels[c] * 1.5 * inv_scale),
                        _ => mesh.geometry(),
                    };
                    self.movable_lists[c].push(geom, row);
                }
            }
        } else {
            // Batched cull of every mesh row against all cascades, then one ordered walk per cascade.
            simd::cull_boxes_slabs(
                &cascade_slabs(&cascade_bounds),
                table.boxes(),
                &mut self.cascade_rows,
            );
            for c in 0..count {
                let rebuild_static = rebuild_static_mask & (1u8 << c) != 0;
                let (statics, movables, combined) = (
                    &mut self.static_lists[c],
                    &mut self.movable_lists[c],
                    &mut self.combined_lists[c],
                );
                simd::for_each_bit(&self.cascade_rows[c], |row| {
                    let (Some(mesh), Some(id)) = (meshes.values.get(row), meshes.ids.get(row))
                    else {
                        return;
                    };
                    if !mesh.cast_shadows
                        || (caching_active && mesh.static_caster && !rebuild_static)
                    {
                        return;
                    }
                    let geom = match shadow_lod_scale(scene, mesh, *id) {
                        Some(inv_scale) if c >= 1 => mesh.select(texels[c] * 1.5 * inv_scale),
                        _ => mesh.geometry(),
                    };
                    if !caching_active {
                        combined.push(geom, row);
                    } else if mesh.static_caster {
                        statics.push(geom, row);
                    } else {
                        movables.push(geom, row);
                    }
                });
            }
        }

        let mut static_total = 0u32;
        let mut movable_total = 0u32;
        let mut movable_mask = 0u8;
        for i in 0..count {
            if caching_active {
                if (rebuild_static_mask & (1u8 << i)) != 0 {
                    self.static_lists[i].finalize();
                    static_total += self.static_lists[i].rows.len() as u32;
                }
                self.movable_lists[i].finalize();
                let mov_len = self.movable_lists[i].rows.len() as u32;
                movable_total += mov_len;
                if mov_len > 0 {
                    movable_mask |= 1u8 << i;
                }
            } else {
                self.combined_lists[i].finalize();
                movable_total += self.combined_lists[i].rows.len() as u32;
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

/// High-level GPU lighting pipeline: Vela's shared geometry pool, instance
/// buffer and row streams feeding a [`gpu::LitRenderer`].
#[cfg(feature = "gpu")]
pub struct LightingPipeline {
    pub renderer: gpu::LitRenderer,
    /// Every uploaded geometry, by [`crate::geometry::Geometry::key`].
    pub pool: GeometryPool,
    /// GPU mirror of the instance table of the prepared view.
    pub instances: InstanceBuffer,
    /// Group 1 of the mesh pipelines, and the buffer generation it was built for.
    pub instances_group: w::BindGroup,
    pub bound_instances: u64,
    pub color: Stream,
    #[cfg(feature = "csm")]
    pub static_streams: [Stream; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub movable_streams: [Stream; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub combined_streams: [Stream; csm::MAX_CASCADES],
    /// Draws of the main, static, movable and combined streams, resolved against the pool.
    pub draws: [Vec<gpu::IndexedDraw>; 13],
    /// State of [`LightingPipeline::render`]: its retained view and extractor,
    /// the stages it runs and the angular size of the scene's sun.
    pub list: RenderList,
    pub extractor: SceneLightingExtractor,
    pub settings: LightingSettings,
    pub sun_radius: f32,
    /// View-projection of the view of the last `prepare`.
    pub frame_clip: glam::Mat4,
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
        let renderer =
            gpu::LitRenderer::new(device, queue, surface_format, width, height, shadow_size);
        let instances = InstanceBuffer::new(device);
        Self {
            instances_group: instances_group(device, &renderer, &instances),
            bound_instances: instances.generation,
            renderer,
            pool: GeometryPool::new(device),
            instances,
            color: Stream::default(),
            #[cfg(feature = "csm")]
            static_streams: std::array::from_fn(|_| Stream::default()),
            #[cfg(feature = "csm")]
            movable_streams: std::array::from_fn(|_| Stream::default()),
            #[cfg(feature = "csm")]
            combined_streams: std::array::from_fn(|_| Stream::default()),
            draws: Default::default(),
            list: RenderList::new(),
            extractor: SceneLightingExtractor::new(),
            settings: LightingSettings::default(),
            sun_radius: SunLight::default().source_radius,
            frame_clip: glam::Mat4::IDENTITY,
        }
    }

    /// Draw the scene into `target` through every stage enabled in `settings` and
    /// submit, like three.js `renderer.render(scene, camera)`: world matrices are
    /// updated, the sun and sky are the scene's [`crate::lights`] objects, local
    /// lights its [`cluster::LocalLight`] objects, the clear color `scene.background`.
    pub fn render(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        target: &w::TextureView,
    ) -> Result<(), RenderError> {
        let size = target.texture().size();
        let (width, height) = (size.width, size.height);
        let (mut list, mut extractor) = (
            std::mem::take(&mut self.list),
            std::mem::take(&mut self.extractor),
        );
        let settings = self.settings;
        // Occlusion culling tests small cluster ranges: have the view record them.
        list.cluster_group = if self.renderer.occlusion.is_some() {
            crate::clusters::OCCLUSION_GROUP
        } else {
            0
        };
        let prepared = list
            .capture(scene, camera, width, height)
            .map_err(RenderError::from)
            .and_then(|()| {
                // Lights are read after the capture: it updates their world matrices.
                let sun = sun_from_light(Light::from_scene(scene), self.sun_radius);
                extractor.extract(scene, &list, sun, &settings, width, height);
                Ok(self.prepare(queue, &list, &mut extractor, sun, settings, [width, height])?)
            });
        if prepared.is_ok() {
            let mut encoder = self
                .renderer
                .device
                .create_command_encoder(&Default::default());
            self.encode(&mut encoder, target, &extractor, scene.background);
            queue.submit([encoder.finish()]);
        }
        (self.list, self.extractor) = (list, extractor);
        prepared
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
        extracted.telemetry.occlusion = self.renderer.poll_occlusion_stats();
        let device = self.renderer.device.clone();
        self.frame_clip = view.view_projection();
        self.pool.release_dead();
        self.instances.upload(&device, queue, &view.table)?;
        if self.bound_instances != self.instances.generation {
            self.instances_group = instances_group(&device, &self.renderer, &self.instances);
            self.bound_instances = self.instances.generation;
        }
        self.color
            .upload(&device, queue, view.into(), &mut self.pool)?;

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
                        {
                            let list = &extracted.static_lists[i];
                            self.static_streams[i].upload(
                                &device,
                                queue,
                                crate::gpu::StreamInput {
                                    rows: &list.rows,
                                    batches: &list.batches,
                                    clusters: &[],
                                    boxes: &[],
                                },
                                &mut self.pool,
                            )?;
                        }
                    }
                    {
                        let list = &extracted.movable_lists[i];
                        self.movable_streams[i].upload(
                            &device,
                            queue,
                            crate::gpu::StreamInput {
                                rows: &list.rows,
                                batches: &list.batches,
                                clusters: &[],
                                boxes: &[],
                            },
                            &mut self.pool,
                        )?;
                    }
                } else {
                    {
                        let list = &extracted.combined_lists[i];
                        self.combined_streams[i].upload(
                            &device,
                            queue,
                            crate::gpu::StreamInput {
                                rows: &list.rows,
                                batches: &list.batches,
                                clusters: &[],
                                boxes: &[],
                            },
                            &mut self.pool,
                        )?;
                    }
                }
            }
        }

        #[cfg(feature = "shadow-cache")]
        let hit_mask = extracted.cache_plan.hit_mask;
        #[cfg(not(feature = "shadow-cache"))]
        let hit_mask = 0u8;

        // Every geometry of the frame is pooled: cluster ranges can take their final offsets.
        self.color.resolve_clusters(&device, queue, &self.pool);
        if let Some(occlusion) = &mut self.renderer.occlusion {
            let candidates = self
                .color
                .candidates()
                .map(|(draws, boxes, count)| gpu::Candidates {
                    draws,
                    boxes,
                    count,
                });
            occlusion.prepare(&device, queue, candidates, (self.frame_clip, extent));
        }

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
        // Resolve every stream against the pool once per frame, into retained storage.
        let pool = &self.pool;
        let mut draws = std::mem::take(&mut self.draws);
        resolve_draws(&self.color, pool, &mut draws[0]);
        #[cfg(feature = "csm")]
        for i in 0..csm::MAX_CASCADES {
            resolve_draws(&self.static_streams[i], pool, &mut draws[1 + i]);
            resolve_draws(&self.movable_streams[i], pool, &mut draws[5 + i]);
            resolve_draws(&self.combined_streams[i], pool, &mut draws[9 + i]);
        }
        let buffers = Some(gpu::MeshBuffers {
            vertices: &pool.vertices,
            indices: &pool.indices,
            instances: &self.instances_group,
        });
        let main_ref = stream_ref(buffers, &self.color, &draws[0]);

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
                static_streams: std::array::from_fn(|i| {
                    stream_ref(buffers, &self.static_streams[i], &draws[1 + i])
                }),
                movable_streams: std::array::from_fn(|i| {
                    stream_ref(buffers, &self.movable_streams[i], &draws[5 + i])
                }),
                combined_streams: std::array::from_fn(|i| {
                    stream_ref(buffers, &self.combined_streams[i], &draws[9 + i])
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
        self.draws = draws;
    }
}

/// Group 1 of the mesh pipelines over the instance storage buffer.
#[cfg(feature = "gpu")]
pub fn instances_group(
    device: &w::Device,
    renderer: &gpu::LitRenderer,
    instances: &InstanceBuffer,
) -> w::BindGroup {
    device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela-lighting instances"),
        layout: &renderer.instances_bgl,
        entries: &[w::BindGroupEntry {
            binding: 0,
            resource: instances.buffer.as_entire_binding(),
        }],
    })
}

/// One pass's stream over the shared buffers.
#[cfg(feature = "gpu")]
pub fn stream_ref<'a>(
    buffers: Option<gpu::MeshBuffers<'a>>,
    stream: &'a Stream,
    draws: &'a [gpu::IndexedDraw],
) -> gpu::MeshStreamRef<'a> {
    gpu::MeshStreamRef {
        buffers,
        rows: stream.buffer.as_ref(),
        draws,
        indirect: stream.multi_draw(),
        candidates: stream
            .candidates()
            .map(|(draws, boxes, count)| gpu::Candidates {
                draws,
                boxes,
                count,
            }),
    }
}

/// Resolve the draws of a stream into pooled index ranges.
#[cfg(feature = "gpu")]
pub fn resolve_draws(stream: &Stream, pool: &GeometryPool, out: &mut Vec<gpu::IndexedDraw>) {
    out.clear();
    out.extend(stream.draws.iter().filter_map(|d| {
        let slot = pool.slot(d.key)?;
        Some(gpu::IndexedDraw {
            first_index: slot.first_index,
            index_count: slot.index_count,
            base_vertex: slot.base_vertex as i32,
            instances: d.instances.clone(),
        })
    }));
    // Without one multi-draw for the cluster runs, each becomes a draw of one instance.
    if stream.multi_draw().is_none() {
        out.extend(
            stream
                .args
                .iter()
                .map(|&[count, _, first, base, instance]| gpu::IndexedDraw {
                    first_index: first,
                    index_count: count,
                    base_vertex: base as i32,
                    instances: instance..instance + 1,
                }),
        );
    }
}
