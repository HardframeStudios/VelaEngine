//! Shadow caster and local-light extraction for [`crate::lighting::LightingPipeline`].
//! Uses per-row [`crate::store::Column::changed_since`] digests so material-only edits
//! never invalidate static shadow layers or scan all meshes.

#[cfg(feature = "clustered-lights")]
use crate::simd as light_simd;
use crate::{
    geometry::Mesh,
    lighting::{CameraSliceInput, LightingSettings, LightingTelemetry, SunLight},
    scene::Scene,
    store::VACANT,
    view::{InstanceTable, RenderList},
};
#[cfg(feature = "clustered-lights")]
use glam::{Vec3, Vec4};
use std::num::NonZeroU32;
#[cfg(feature = "clustered-lights")]
use vela_lighting::{STAGE_CLUSTERED_LIGHTS, cluster};
#[cfg(feature = "csm")]
use vela_lighting::{STAGE_CSM, csm};
#[cfg(feature = "shadow-cache")]
use vela_lighting::{STAGE_SHADOW_CACHE, cache};

#[cfg(feature = "csm")]
use crate::{geometry::Geometry, simd};

/// Convert Vela's core [`crate::view::Light`] into a [`SunLight`] with angular source radius in radians.
pub fn sun_from_light(light: crate::view::Light, source_radius: f32) -> SunLight {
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

/// Per-row shadow caster metadata used to filter out material-only `Mesh` edits in O(|edited|).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowCasterMeta {
    #[cfg(feature = "advanced-lighting")]
    pub material_id: Option<u32>,
    pub geometry_key: usize,
    pub static_caster: bool,
    pub cast_shadows: bool,
}

impl RowCasterMeta {
    /// LOD edits can move a caster into or out of a transition without
    /// replacing its finest geometry. Ignore shading-only material edits.
    pub fn from_mesh(mesh: &Mesh) -> Self {
        let geometry_key = mesh
            .lods()
            .fold(mesh.geometry.key(), |key, (error, level)| {
                key.rotate_left(11) ^ level.key().rotate_left(5) ^ error.to_bits() as usize
            });
        Self {
            #[cfg(feature = "advanced-lighting")]
            material_id: mesh.material_id,
            geometry_key,
            static_caster: mesh.static_caster && !mesh.deformable(),
            cast_shadows: mesh.cast_shadows,
        }
    }
}

#[cfg(feature = "csm")]
#[path = "lighting_casters.rs"]
pub mod casters;
#[cfg(feature = "csm")]
pub use casters::CasterList;

#[path = "lighting_volumetrics.rs"]
pub mod volumetrics;
pub use volumetrics::VolumetricExtractState;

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

/// Use the packed row, not just the owning object: InstancedMesh instances
/// can have different scales within one cascade.
#[cfg(feature = "csm")]
#[inline]
pub fn shadow_geometry<'a>(
    mesh: &'a Mesh,
    instance: &crate::view::Instance,
    world_error: f32,
) -> &'a Geometry {
    if !mesh.has_lod() {
        return mesh.geometry();
    }
    mesh.select(world_error / crate::view::stretch(instance.world().matrix3).max(1e-6))
}

/// Single-pass SIMD multi-cascade caster extractor and frustum-culled local light extractor.
#[derive(Default)]
pub struct SceneLightingExtractor {
    pub static_revision: u64,
    pub last_scene_id: Option<NonZeroU32>,
    pub last_graph_epoch: u64,
    pub last_mesh_epoch: u64,
    pub last_removals: u64,
    pub last_origin_generation: u64,
    pub last_static_count: usize,
    pub initialized: bool,
    pub movable_rows: Vec<u32>,
    /// Per-cascade bitsets of non-static casters drawn into that static page.
    /// A set bit is omitted from the cascade's movable redraw until its pose changes.
    pub settled_pages: [Vec<u64>; 4],
    /// Scratch bitset of `InstanceTable::dirty` rows for [`Self::sync_settled_shadows`].
    pub dirty_caster_bits: Vec<u64>,
    /// Per-row shadow caster digest for O(|edited|) static-only invalidation via `Column::changed_since`.
    pub row_caster_meta: Vec<RowCasterMeta>,
    /// Used only when the view passed to `extract` does not mirror the scene.
    pub table: InstanceTable,
    /// One bitset of mesh rows per cascade: scratch of the batched caster cull.
    #[cfg(feature = "csm")]
    pub cascade_rows: [Vec<u64>; csm::MAX_CASCADES],
    /// Reusable SoA scratch for batched SIMD culling on the movable shadow fast path.
    #[cfg(feature = "csm")]
    pub mov_cx: Vec<f32>,
    #[cfg(feature = "csm")]
    pub mov_cy: Vec<f32>,
    #[cfg(feature = "csm")]
    pub mov_cz: Vec<f32>,
    #[cfg(feature = "csm")]
    pub mov_hx: Vec<f32>,
    #[cfg(feature = "csm")]
    pub mov_hy: Vec<f32>,
    #[cfg(feature = "csm")]
    pub mov_hz: Vec<f32>,
    #[cfg(feature = "csm")]
    pub mov_valid_rows: Vec<u32>,
    #[cfg(feature = "csm")]
    pub cascades: Option<csm::CascadeSet>,
    /// Half width of the current view's caster transitions, in relative texel error.
    #[cfg(feature = "csm")]
    pub shadow_lod_fade: f32,
    #[cfg(feature = "csm")]
    pub receivers: [Option<super::receivers::ReceiverFootprint>; csm::MAX_CASCADES],
    #[cfg(feature = "csm")]
    pub shadow_content: (u32, u64),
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
    /// Reusable SoA scratch for SIMD sphere culling of local point/spot lights.
    #[cfg(feature = "clustered-lights")]
    pub light_cx: Vec<f32>,
    #[cfg(feature = "clustered-lights")]
    pub light_cy: Vec<f32>,
    #[cfg(feature = "clustered-lights")]
    pub light_cz: Vec<f32>,
    #[cfg(feature = "clustered-lights")]
    pub light_r: Vec<f32>,
    /// `(kind, row)` where `kind`: `0 = LocalLight`, `1 = PointLight`, `2 = SpotLight`.
    #[cfg(feature = "clustered-lights")]
    pub light_sources: Vec<(u8, u32)>,
    #[cfg(feature = "clustered-lights")]
    pub light_mask: Vec<u64>,
    pub movable_cascade_mask: u8,
    pub volumetrics: VolumetricExtractState,
    pub telemetry: LightingTelemetry,
}

include!("lighting_shadow_settle.rs");

impl SceneLightingExtractor {
    /// With every per-frame buffer reserved. `default()` is empty and does not allocate.
    pub fn new() -> Self {
        Self {
            volumetrics: super::volumetrics::VolumetricExtractState::new(),
            ..Self::default()
        }
    }

    /// Force static shadow cache invalidation (e.g. after bulk world rebuild).
    pub fn invalidate_static_shadows(&mut self) {
        self.static_revision = self.static_revision.wrapping_add(1);
        #[cfg(feature = "shadow-cache")]
        self.shadow_cache.invalidate();
    }

    lighting_shadow_settle_methods!();

    /// Confirm that static shadow rebuild passes were encoded into `target_generation`.
    pub fn confirm_shadows_rendered(&mut self, target_generation: u64) {
        #[cfg(feature = "shadow-cache")]
        {
            if self.cache_plan.caching_active {
                self.shadow_cache
                    .confirm_rendered(self.cache_plan.rebuild_static_mask, target_generation);
                let count = self.telemetry.active_cascades as usize;
                self.shadow_cache
                    .record_composite_state(count, self.movable_cascade_mask);
            }
        }
        #[cfg(not(feature = "shadow-cache"))]
        let _ = target_generation;
    }

    /// O(1) idle / O(|moved| + |edited|) fast-path check detecting whether any `static_caster`
    /// mesh transform, geometry, or shadow flag changed in `scene`. Material-only edits neither
    /// scan all meshes nor bump `static_revision`.
    pub fn refresh_static_revision(&mut self, scene: &Scene) -> u64 {
        self.refresh_static_revision_with_table(scene, None)
    }

    /// Like [`Self::refresh_static_revision`], reusing [`InstanceTable::moved_static_caster`]
    /// when `table` already incrementally walked `scene.graph.last_synced` on this frame.
    pub fn refresh_static_revision_with_table(
        &mut self,
        scene: &Scene,
        table: Option<&InstanceTable>,
    ) -> u64 {
        let meshes = scene.components.get::<Mesh>();
        let mesh_epoch = meshes.map_or(0, |m| m.epoch);
        let scene_changed = self.last_scene_id != Some(scene.id);
        let removals_changed = scene.graph.removals != self.last_removals;
        let origin_changed = scene.origin_generation != self.last_origin_generation;
        let mesh_changed = mesh_epoch != self.last_mesh_epoch;
        let graph_changed = scene.graph.epoch != self.last_graph_epoch;

        if self.initialized
            && !scene_changed
            && !removals_changed
            && !origin_changed
            && !mesh_changed
            && !graph_changed
        {
            return self.static_revision;
        }

        // Incremental O(|moved| + |edited|) path when row count matches and change logs are intact.
        if self.initialized
            && !scene_changed
            && !removals_changed
            && !origin_changed
            && let Some(meshes) = meshes
            && meshes.ids.len() == self.row_caster_meta.len()
        {
            let moved: Option<&[u32]> = if !graph_changed {
                Some(&[])
            } else if scene.graph.epoch == self.last_graph_epoch.wrapping_add(1) {
                Some(&scene.graph.last_synced)
            } else {
                None
            };
            let edited = if !mesh_changed {
                Some((&[][..], &[][..]))
            } else {
                meshes.changed_since(self.last_mesh_epoch)
            };

            if let (Some(moved_slots), Some((r0, r1))) = (moved, edited) {
                let mut static_mutated = if let Some(t) = table
                    && t.incremental_move_sync
                    && t.is_current(scene)
                    && t.prev_graph_epoch == self.last_graph_epoch
                    && t.graph_epoch == scene.graph.epoch
                {
                    t.moved_static_caster
                } else {
                    let mut hit = false;
                    for &slot in moved_slots {
                        let row = meshes.sparse.get(slot as usize).copied().unwrap_or(VACANT);
                        if row != VACANT
                            && let Some(mesh) = meshes.values.get(row as usize)
                            && mesh.static_caster
                            && !mesh.deformable()
                        {
                            hit = true;
                            break;
                        }
                    }
                    hit
                };
                let mut rebuild_movables = false;
                for &row_u32 in r0.iter().chain(r1.iter()) {
                    let row = row_u32 as usize;
                    let (Some(mesh), Some(prev)) =
                        (meshes.values.get(row), self.row_caster_meta.get_mut(row))
                    else {
                        continue;
                    };
                    let next = RowCasterMeta::from_mesh(mesh);
                    if next != *prev {
                        if prev.static_caster || next.static_caster {
                            static_mutated = true;
                        }
                        if prev.static_caster != next.static_caster
                            || prev.cast_shadows != next.cast_shadows
                        {
                            rebuild_movables = true;
                        }
                        *prev = next;
                    }
                }
                if rebuild_movables {
                    self.drop_settled_shadows();
                    self.movable_rows.clear();
                    self.last_static_count = 0;
                    for (row, meta) in self.row_caster_meta.iter().enumerate() {
                        if meta.static_caster {
                            self.last_static_count += 1;
                        } else if meta.cast_shadows {
                            self.movable_rows.push(row as u32);
                        }
                    }
                }
                if static_mutated {
                    self.static_revision = self.static_revision.wrapping_add(1);
                }
                self.last_graph_epoch = scene.graph.epoch;
                self.last_mesh_epoch = mesh_epoch;
                return self.static_revision;
            }
        }

        // Full scan fallback: first frame, scene swap, removals, row count change, or overflowed logs.
        let mut static_count = 0usize;
        let mut mutated = self.initialized
            && (scene_changed || removals_changed || origin_changed || mesh_changed);
        self.drop_settled_shadows();
        self.movable_rows.clear();
        self.row_caster_meta.clear();
        if let Some(meshes) = meshes {
            self.row_caster_meta.reserve(meshes.values.len());
            for (row, (&id, mesh)) in meshes.ids.iter().zip(&meshes.values).enumerate() {
                self.row_caster_meta.push(RowCasterMeta::from_mesh(mesh));
                if mesh.static_caster && !mesh.deformable() {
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
        if origin_changed {
            #[cfg(feature = "shadow-cache")]
            self.shadow_cache.invalidate();
        }
        self.last_scene_id = Some(scene.id);
        self.last_graph_epoch = scene.graph.epoch;
        self.last_mesh_epoch = mesh_epoch;
        self.last_removals = scene.graph.removals;
        self.last_origin_generation = scene.origin_generation;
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
        #[cfg(feature = "csm")]
        if self.shadow_lod_fade != view.fade_width() {
            self.shadow_lod_fade = view.fade_width();
            self.invalidate_static_shadows();
        }
        let static_rev = self.refresh_static_revision_with_table(scene, Some(&view.table));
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

        self.volumetrics
            .extract(scene, &cam, settings, width, height);
        self.telemetry.visible_fog_volumes = self.volumetrics.visible_volumes;
        self.telemetry.active_froxels = self.volumetrics.active_froxels;
    }

    #[cfg(feature = "csm")]
    pub fn receiver_rects(&self) -> [Option<[u32; 4]>; csm::MAX_CASCADES] {
        std::array::from_fn(|i| self.receivers[i].as_ref().map(|v| v.scissor))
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
            self.drop_settled_shadows();
            self.cascades = None;
            self.movable_cascade_mask = 0;
            self.telemetry.active_cascades = 0;
            self.telemetry.static_shadow_instances = 0;
            self.telemetry.movable_shadow_instances = 0;
            return;
        }
        // A settle miss rebuilds the page so a caster that started moving cannot
        // leave its old pose behind. Dirty rows stay on the movable pass;
        // stationary rows are captured by whatever rebuild is already running.
        self.sync_settled_shadows(table);

        #[cfg(feature = "shadow-cache")]
        let mut set = csm::build_cascades(cam, sun.direction, &settings.csm);
        #[cfg(not(feature = "shadow-cache"))]
        let set = csm::build_cascades(cam, sun.direction, &settings.csm);
        let count = set.count;
        self.telemetry.active_cascades = count as u32;

        #[cfg(feature = "shadow-cache")]
        let (caching_active, rebuild_static_mask) = {
            let mut cache_cfg = settings.cache;
            cache_cfg.sun_cone = sun.angular_radius(settings.fog.sun_angular_radius).tan();
            cache_cfg.enabled &= settings.stage_enabled(STAGE_SHADOW_CACHE);
            let plan = self.shadow_cache.evaluate_view(
                &cache_cfg,
                &settings.csm,
                sun.direction,
                static_rev,
                &mut set,
                Some(cam),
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

        let content = (table.id, table.caster_version);
        // Spend a little extra raster only for stable casters: the cached
        // movable footprint then survives several walking/turning frames.
        let guard = if caching_active && content == self.shadow_content {
            0.16
        } else {
            0.025
        };
        self.shadow_content = content;
        self.movable_cascade_mask = 0;
        let filter_world = set.filter_radius_world(&settings.csm);
        let cone = sun.angular_radius(settings.fog.sun_angular_radius).tan();
        let mut reaches = [0.0f32; csm::MAX_CASCADES];
        for (i, slice) in set.movable_slices.iter().take(count).enumerate() {
            // Bound the shadow cone by this layer's actual depth range. Distant
            // layers need far fewer texels to cover the same world footprint.
            let reach = filter_world.min(cone / slice.view_projection.row(2).truncate().length());
            reaches[i] = reach;
            let filtered = csm::CascadeConfig {
                pcf_radius_texels: reach / slice.texel_size,
                ..settings.csm
            };
            self.receivers[i] =
                super::receivers::ReceiverFootprint::with_margin(cam, slice, &filtered, guard);
            self.static_lists[i].clear();
            self.movable_lists[i].clear();
            self.combined_lists[i].clear();
        }

        let meshes = scene.components.get::<Mesh>();
        let instanced = scene
            .components
            .get::<crate::three::InstancedMesh>()
            .filter(|c| !c.ids.is_empty());
        if meshes.is_none() && instanced.is_none() {
            self.cascades = Some(set);
            return;
        }

        let cascade_bounds = set.simd;
        let texels = set.movable_slices.map(|slice| slice.texel_size);
        let penumbra_lod = settings.csm.penumbra_lod.max(0.);
        let caster_lods: [_; csm::MAX_CASCADES] = std::array::from_fn(|i| casters::ShadowLod {
            receivers: self.receivers[i].as_ref(),
            error: set.movable_slices[i].lod_error(i),
            penumbra: penumbra_lod * cone,
            max_penumbra_error: penumbra_lod * reaches[i],
            width: self.shadow_lod_fade,
            clustered: settings.clustered_shadows,
        });
        let min_far_texels = settings.csm.min_far_caster_texels;

        // A single recentered near cascade must not walk every static row
        // of the other (often much larger) layers.
        let use_movable_fast_path = caching_active
            && self.initialized
            && self.last_scene_id == Some(scene.id)
            && instanced.is_none()
            && table.instanced_meta.is_empty()
            && meshes.is_some_and(|m| self.last_mesh_epoch == m.epoch);

        if use_movable_fast_path && let Some(meshes) = meshes {
            if self.movable_rows.len() >= 16 {
                let capacity = self.movable_rows.len();
                for axis in [
                    &mut self.mov_cx,
                    &mut self.mov_cy,
                    &mut self.mov_cz,
                    &mut self.mov_hx,
                    &mut self.mov_hy,
                    &mut self.mov_hz,
                ] {
                    axis.clear();
                    axis.reserve(capacity);
                }
                self.mov_valid_rows.clear();
                self.mov_valid_rows.reserve(capacity);
                let tlen = table.len();
                for &row_u32 in &self.movable_rows {
                    let row = row_u32 as usize;
                    if row >= tlen || row >= meshes.values.len() {
                        continue;
                    }
                    self.mov_cx.push(table.cx[row]);
                    self.mov_cy.push(table.cy[row]);
                    self.mov_cz.push(table.cz[row]);
                    self.mov_hx.push(table.hx[row]);
                    self.mov_hy.push(table.hy[row]);
                    self.mov_hz.push(table.hz[row]);
                    self.mov_valid_rows.push(row_u32);
                }
                let mov_boxes = simd::Boxes {
                    cx: &self.mov_cx,
                    cy: &self.mov_cy,
                    cz: &self.mov_cz,
                    hx: &self.mov_hx,
                    hy: &self.mov_hy,
                    hz: &self.mov_hz,
                };
                let slabs = cascade_slabs(&cascade_bounds);
                simd::cull_boxes_slabs(&slabs, mov_boxes, &mut self.cascade_rows);
                let pages = &self.settled_pages;
                let classify = |c: usize, movables: &mut CasterList| {
                    if slabs.active & (1 << c) == 0 {
                        return;
                    }
                    let min_half = if c >= 2 && min_far_texels > 0.0 {
                        0.5 * min_far_texels * texels[c]
                    } else {
                        0.0
                    };
                    let valid = &self.mov_valid_rows;
                    let (mhx, mhy, mhz) = (&self.mov_hx, &self.mov_hy, &self.mov_hz);
                    simd::for_each_bit(&self.cascade_rows[c], |idx| {
                        if min_half > 0.0 && mhx[idx].max(mhy[idx]).max(mhz[idx]) < min_half {
                            return;
                        }
                        let row = valid[idx] as usize;
                        if pages
                            .get(c)
                            .and_then(|page| page.get(row >> 6))
                            .is_some_and(|word| (word & (1u64 << (row & 63))) != 0)
                        {
                            return;
                        }
                        movables.push_caster(table.kind_of(row), table, row, caster_lods[c]);
                    });
                };
                if capacity >= 2048
                    && slabs.active.count_ones() > 1
                    && crate::workers::cpu_count() > 1
                    && crate::workers::admit()
                {
                    // Independent output lists keep row order deterministic.
                    // Give the caller the far slice first (usually the most
                    // candidates). Lock once per slice, never per caster.
                    let lists = self.movable_lists.each_mut().map(std::sync::Mutex::new);
                    crate::workers::parallel_for(count, count, |job| {
                        let c = count - 1 - job;
                        let mut list = lists[c]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        classify(c, &mut list);
                    });
                } else {
                    for (c, list) in self.movable_lists.iter_mut().take(count).enumerate() {
                        classify(c, list);
                    }
                }
            } else {
                for &row_u32 in &self.movable_rows {
                    let row = row_u32 as usize;
                    if row >= table.len() || row >= meshes.values.len() {
                        continue;
                    }
                    let bounds = table.bounds(row);
                    let mut mask = cascade_bounds.cull_aabb_mask(bounds.center, bounds.half_size);
                    if mask == 0 {
                        continue;
                    }
                    let max_h = bounds.half_size.max_element();
                    while mask != 0 {
                        let c = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        if (c >= 2
                            && min_far_texels > 0.0
                            && max_h < 0.5 * min_far_texels * texels[c])
                            || self.page_settled(c, row)
                        {
                            continue;
                        }
                        self.movable_lists[c].push_caster(
                            table.kind_of(row),
                            table,
                            row,
                            caster_lods[c],
                        );
                    }
                }
            }
        }
        // A rebuild uses a different, padded grid. Only miss lanes are
        // current-basis static pages; hits need neither culling nor drawing.
        let dirty_bits = self.dirty_caster_bits.as_slice();
        for static_pass in [false, true] {
            let slabs = if static_pass {
                if !caching_active || rebuild_static_mask == 0 {
                    continue;
                }
                let mut s = cascade_slabs(&csm::CascadeBoundsSimd::from_slices(
                    set.basis,
                    &set.slices,
                    count,
                ));
                s.active &= rebuild_static_mask;
                s
            } else if use_movable_fast_path {
                continue;
            } else {
                cascade_slabs(&cascade_bounds)
            };
            simd::cull_boxes_slabs(&slabs, table.boxes(), &mut self.cascade_rows);
            let base_rows = table.base_mesh_rows;
            for (c, &live_lod) in caster_lods.iter().take(count).enumerate() {
                if slabs.active & (1u8 << c) == 0 {
                    continue;
                }
                let (lod, texel) = if static_pass {
                    // A static page can outlive the current camera footprint.
                    let page = &set.slices[c];
                    (
                        casters::ShadowLod {
                            receivers: None,
                            error: page.lod_error(c),
                            ..live_lod
                        },
                        page.texel_size,
                    )
                } else {
                    (live_lod, texels[c])
                };
                let min_half = if c >= 2 && min_far_texels > 0.0 {
                    0.5 * min_far_texels * texel
                } else {
                    0.0
                };
                let (statics, movables, combined) = (
                    &mut self.static_lists[c],
                    &mut self.movable_lists[c],
                    &mut self.combined_lists[c],
                );
                simd::for_each_bit(&self.cascade_rows[c], |row| {
                    if min_half > 0.0
                        && table.hx[row].max(table.hy[row]).max(table.hz[row]) < min_half
                    {
                        return;
                    }
                    let kind = table.kind_of(row);
                    let moving = dirty_bits
                        .get(row >> 6)
                        .is_some_and(|word| (word & (1u64 << (row & 63))) != 0);
                    let baked = kind.static_caster
                        || (static_pass
                            && !kind.deformable
                            && table.instanced_meta.is_empty()
                            && row < base_rows
                            && !moving);
                    let already = caching_active
                        && !static_pass
                        && self
                            .settled_pages
                            .get(c)
                            .and_then(|page| page.get(row >> 6))
                            .is_some_and(|word| (word & (1u64 << (row & 63))) != 0);
                    if already || !kind.cast_shadows || (caching_active && baked != static_pass) {
                        return;
                    }
                    if !caching_active {
                        combined.push_caster(kind, table, row, lod);
                    } else if baked {
                        statics.push_caster(kind, table, row, lod);
                    } else {
                        movables.push_caster(kind, table, row, lod);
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
                    self.remember_baked_page(i);
                    static_total += self.static_lists[i].caster_count();
                }
                self.movable_lists[i].finalize();
                let mov_len = self.movable_lists[i].caster_count();
                movable_total += mov_len;
                if mov_len > 0 {
                    movable_mask |= 1u8 << i;
                }
            } else {
                self.combined_lists[i].finalize();
                movable_total += self.combined_lists[i].caster_count();
            }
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
        let local_col = scene.components.get::<cluster::LocalLight>();
        let point_col = scene.components.get::<crate::lights::PointLight>();
        let spot_col = scene.components.get::<crate::lights::SpotLight>();
        if local_col.is_none() && point_col.is_none() && spot_col.is_none() {
            self.telemetry.visible_local_lights = 0;
            return;
        }
        let clip = view.view_projection();
        let [x, y, z, w] = clip.transpose().to_cols_array_2d().map(Vec4::from);
        let raw_planes = [w + x, w - x, w + y, w - y, z, w - z];
        let planes = raw_planes.map(|p| {
            let len = p.truncate().length();
            if len > 1e-6 { p / len } else { p }
        });
        let view_affine = view.view_matrix();

        self.light_cx.clear();
        self.light_cy.clear();
        self.light_cz.clear();
        self.light_r.clear();
        self.light_sources.clear();
        if let Some(lights) = local_col {
            for (row, (&id, light)) in lights.ids.iter().zip(&lights.values).enumerate() {
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                let pos = world.translation;
                self.light_cx.push(pos.x);
                self.light_cy.push(pos.y);
                self.light_cz.push(pos.z);
                self.light_r.push(light.radius);
                self.light_sources.push((0, row as u32));
            }
        }
        if let Some(points) = point_col {
            for (row, (&id, pt)) in points.ids.iter().zip(&points.values).enumerate() {
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                let pos = world.translation;
                self.light_cx.push(pos.x);
                self.light_cy.push(pos.y);
                self.light_cz.push(pos.z);
                self.light_r.push(pt.effective_radius());
                self.light_sources.push((1, row as u32));
            }
        }
        if let Some(spots) = spot_col {
            for (row, (&id, sp)) in spots.ids.iter().zip(&spots.values).enumerate() {
                let Some(&world) = scene.slot_visible_world(id) else {
                    continue;
                };
                let pos = world.translation;
                self.light_cx.push(pos.x);
                self.light_cy.push(pos.y);
                self.light_cz.push(pos.z);
                self.light_r.push(sp.effective_radius());
                self.light_sources.push((2, row as u32));
            }
        }
        light_simd::cull_spheres(
            &planes,
            (
                &self.light_cx,
                &self.light_cy,
                &self.light_cz,
                &self.light_r,
            ),
            &mut self.light_mask,
        );
        let out = &mut self.local_lights;
        let sources = &self.light_sources;
        out.reserve(sources.len());
        light_simd::for_each_bit(&self.light_mask, |idx| {
            let (kind, row_u32) = sources[idx];
            let row = row_u32 as usize;
            match kind {
                0 => {
                    if let Some(lights) = local_col
                        && let (Some(&id), Some(light)) =
                            (lights.ids.get(row), lights.values.get(row))
                        && let Some(&world) = scene.slot_world(id)
                    {
                        let pos = Vec3::from(world.translation);
                        let dir = if light.is_spot() && light.spot_direction.is_none() {
                            -Vec3::from(world.matrix3.z_axis)
                        } else {
                            Vec3::NEG_Y
                        };
                        out.push(light.pack_gpu(pos, dir, view_affine));
                    }
                }
                1 => {
                    if let Some(points) = point_col
                        && let (Some(&id), Some(pt)) = (points.ids.get(row), points.values.get(row))
                        && let Some(&world) = scene.slot_world(id)
                    {
                        let pos = Vec3::from(world.translation);
                        let ll = cluster::LocalLight::point(
                            pt.color * pt.intensity.max(0.0),
                            pt.effective_radius(),
                        )
                        .with_decay(pt.decay);
                        out.push(ll.pack_gpu(pos, Vec3::NEG_Y, view_affine));
                    }
                }
                _ => {
                    if let Some(spots) = spot_col
                        && let (Some(&id), Some(sp)) = (spots.ids.get(row), spots.values.get(row))
                        && let Some(&world) = scene.slot_world(id)
                    {
                        let pos = Vec3::from(world.translation);
                        let outer = sp.angle.clamp(0.02, std::f32::consts::FRAC_PI_2 - 0.01);
                        let inner = (outer * (1.0 - sp.penumbra.clamp(0.0, 1.0))).max(0.0);
                        let ll = cluster::LocalLight::spot(
                            sp.color * sp.intensity.max(0.0),
                            sp.effective_radius(),
                            inner,
                            outer,
                        )
                        .with_decay(sp.decay);
                        let dir = match sp.target {
                            Some(target) => target - pos,
                            None => -Vec3::from(world.matrix3.z_axis),
                        };
                        out.push(ll.pack_gpu(pos, dir, view_affine));
                    }
                }
            }
        });
        self.telemetry.visible_local_lights = self.local_lights.len() as u32;
    }
}
