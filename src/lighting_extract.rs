//! Shadow caster and local-light extraction for [`crate::lighting::LightingPipeline`].
//! [`caster_rows`] follows every mesh row, so material-only edits never invalidate static
//! shadow layers, and a birth or a death neither scans all meshes nor draws them again.

use crate::{
    lighting::{CameraSliceInput, LightingSettings, LightingTelemetry, SunLight},
    scene::Scene,
    view::{InstanceTable, RenderList},
};
use std::num::NonZeroU32;
#[cfg(feature = "clustered-lights")]
use vela_lighting::cluster;
#[cfg(feature = "csm")]
use vela_lighting::{STAGE_CSM, csm};
#[cfg(feature = "shadow-cache")]
use vela_lighting::{STAGE_SHADOW_CACHE, cache};

#[cfg(feature = "csm")]
use crate::{
    geometry::{Geometry, Mesh},
    simd,
};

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

#[path = "lighting_caster_rows.rs"]
pub mod caster_rows;
pub use caster_rows::{CasterRows, MAX_BACKOFF, PageRows, RowCasterMeta};

#[cfg(feature = "csm")]
#[path = "lighting_casters.rs"]
pub mod casters;
#[cfg(feature = "csm")]
pub use casters::CasterList;

#[path = "lighting_volumetrics.rs"]
pub mod volumetrics;
pub use volumetrics::VolumetricExtractState;

#[cfg(feature = "clustered-lights")]
#[path = "lighting_extract_lights.rs"]
pub mod extract_lights;

#[cfg(feature = "local-shadows")]
#[path = "lighting_local_shadows.rs"]
pub mod local_shadows;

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
    #[cfg(feature = "baked-light")]
    pub baked: super::baked::BakedScene,
    pub static_revision: u64,
    pub last_scene_id: Option<NonZeroU32>,
    pub last_graph_epoch: u64,
    pub last_mesh_epoch: u64,
    pub last_origin_generation: u64,
    pub initialized: bool,
    /// The casters by mesh row, and which of them a static page does not account for.
    pub casters: CasterRows,
    /// Per-cascade bitsets of non-static casters drawn into that static page.
    /// A set bit is omitted from the cascade's movable redraw until its pose changes.
    pub settled_pages: [Vec<u64>; 4],
    /// Per-cascade bitsets of static casters drawn into that static page for per-cascade invalidation.
    pub static_pages: [Vec<u64>; 4],
    /// Per-cascade frames remaining before resting non-static casters may be baked again.
    pub settle_cooldown: [u32; 4],
    /// Per-cascade recent settled-eviction window (detects repeated thrashing vs single wakeups).
    pub settle_evict_window: [u32; 4],
    /// Per-cascade exponential backoff multiplier (`1..=8`) for repeated thrash evictions.
    pub settle_backoff: [u32; 4],
    /// Configurable thrash cooldown copied from `CascadeCacheConfig::settle_thrash_cooldown`.
    pub settle_thrash_cooldown: u32,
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
    /// `(kind, row)` where `kind`: `0 = LocalLight`, `1 = PointLight`, `2 = SpotLight`, `3 = RectAreaLight`.
    #[cfg(feature = "clustered-lights")]
    pub light_sources: Vec<(u8, u32)>,
    #[cfg(feature = "clustered-lights")]
    pub light_mask: Vec<u64>,
    #[cfg(feature = "local-shadows")]
    pub local_shadow_candidates: Vec<local_shadows::ShadowLightCandidate>,
    #[cfg(feature = "local-shadows")]
    pub local_shadows: local_shadows::LocalShadowExtractState,
    pub movable_cascade_mask: u8,
    pub volumetrics: VolumetricExtractState,
    pub telemetry: LightingTelemetry,
}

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
        for page in &mut self.static_pages {
            page.clear();
        }
        #[cfg(feature = "shadow-cache")]
        self.shadow_cache.invalidate();
    }

    /// Confirm that the shadow passes planned by the last [`Self::extract`] were encoded:
    /// static cascade pages into `target_generation`, and local shadow slots.
    /// Layers of an unconfirmed frame are drawn again.
    pub fn confirm_shadows_rendered(&mut self, target_generation: u64) {
        #[cfg(feature = "local-shadows")]
        {
            self.local_shadows.unconfirmed = 0;
        }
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
        {
            let want_fade = view.fade_width() * settings.csm.lod_fade_scale.clamp(0.0, 1.0);
            if self.shadow_lod_fade != want_fade {
                self.shadow_lod_fade = want_fade;
                self.invalidate_static_shadows();
            }
        }
        let static_rev = self.refresh_static_revision_with_table(scene, Some(&view.table));
        let _ = (cam, static_rev, width, height, sun, settings);
        #[cfg(feature = "baked-light")]
        self.baked.extract(scene, &view.table);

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
        #[cfg(feature = "local-shadows")]
        {
            let static_rev = self.static_revision;
            if view.table.is_current(scene) {
                self.local_shadows
                    .extract(local_shadows::LocalShadowExtractInput {
                        scene,
                        eye: cam.eye,
                        table: &view.table,
                        static_rev,
                        settings,
                        candidates: &self.local_shadow_candidates,
                        local_lights: &mut self.local_lights,
                        telemetry: &mut self.telemetry,
                    });
            } else {
                let mut table = std::mem::take(&mut self.table);
                if !table.is_current(scene) {
                    table.sync(scene);
                }
                self.local_shadows
                    .extract(local_shadows::LocalShadowExtractInput {
                        scene,
                        eye: cam.eye,
                        table: &table,
                        static_rev,
                        settings,
                        candidates: &self.local_shadow_candidates,
                        local_lights: &mut self.local_lights,
                        telemetry: &mut self.telemetry,
                    });
                self.table = table;
            }
        }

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
        let static_rev = if self.follow_table(scene, table) {
            self.static_revision
        } else {
            static_rev
        };
        let sun_active = sun.radiance.max_element() > 1e-6;
        let sun_debug = matches!(
            settings.debug_view,
            vela_lighting::DebugView::Cascades | vela_lighting::DebugView::CacheStatus
        );
        if !settings.stage_enabled(STAGE_CSM) || (!sun_active && !sun_debug) {
            self.casters.clear_moved();
            self.drop_settled_shadows();
            // Nothing of the previous plan is drawn, so nothing of it may be confirmed.
            #[cfg(feature = "shadow-cache")]
            {
                self.cache_plan = Default::default();
            }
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
        {
            self.settle_thrash_cooldown = settings.cache.settle_thrash_cooldown;
            for c in 0..4 {
                self.settle_cooldown[c] = self.settle_cooldown[c].saturating_sub(1);
                self.settle_evict_window[c] = self.settle_evict_window[c].saturating_sub(1);
                if self.settle_evict_window[c] == 0 {
                    self.settle_backoff[c] = 1;
                }
            }
            if !settings.cache.settle_resting {
                self.drop_settled_shadows();
            }
        }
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
                super::receivers::ReceiverFootprint::with_cone(cam, slice, &filtered, guard, cone);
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
            error: set.movable_slices[i].lod_error_scaled(i, settings.csm.lod_scale),
            penumbra: penumbra_lod * cone,
            max_penumbra_error: penumbra_lod * reaches[i],
            width: self.shadow_lod_fade,
            clustered: settings.clustered_shadows,
        });
        let min_far_texels = settings.csm.min_far_caster_texels;
        let shadow_layers = settings.csm.shadow_layers;

        // A single recentered near cascade must not walk every static row
        // of the other (often much larger) layers.
        let use_movable_fast_path = caching_active
            && self.initialized
            && self.last_scene_id == Some(scene.id)
            && instanced.is_none()
            && table.instanced_meta.is_empty()
            && meshes.is_some_and(|m| {
                self.last_mesh_epoch == m.epoch && m.ids.len() == self.casters.len()
            });

        // A rebuild uses a different, padded grid. Only miss lanes are
        // current-basis static pages; hits need neither culling nor drawing.
        // Pages come first: what they bake must not be drawn into the movable layer too,
        // which would keep that copy until something else makes it redraw.
        for static_pass in [true, false] {
            let CasterRows {
                movers,
                deformable,
                loose,
                moved,
                born,
                fresh,
                wary,
                ripe,
                frame,
                ..
            } = &mut self.casters;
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
                            error: page.lod_error_scaled(c, settings.csm.lod_scale),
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
                #[cfg(feature = "shadow-cache")]
                let can_settle = settings.cache.settle_resting && self.settle_cooldown[c] == 0;
                #[cfg(not(feature = "shadow-cache"))]
                let can_settle = false;
                let wary = *wary & !*ripe & (1u8 << c) != 0;
                let youth = self.settle_thrash_cooldown.saturating_mul(MAX_BACKOFF);
                let (held, loose) = (&self.settled_pages[c], &mut loose[c]);
                if static_pass {
                    // The box of a posed mesh may grow into the page without a move.
                    loose.copy_from_slice(deformable);
                }
                let (statics, movables, combined) = (
                    &mut self.static_lists[c],
                    &mut self.movable_lists[c],
                    &mut self.combined_lists[c],
                );
                simd::for_each_bit(&self.cascade_rows[c], |row| {
                    if static_pass && caster_rows::bit(movers, row) {
                        // Until it is found in the page.
                        caster_rows::set_bit(loose, row, true);
                    }
                    if min_half > 0.0
                        && table.hx[row].max(table.hy[row]).max(table.hz[row]) < min_half
                    {
                        return;
                    }
                    let kind = table.kind_of(row);
                    let resting = can_settle
                        && static_pass
                        && row < base_rows
                        // Who is born is put in its place, which is no move.
                        && (!caster_rows::bit(moved, row) || born[row] == *frame)
                        && (!wary
                            || !caster_rows::bit(fresh, row)
                            || frame.wrapping_sub(born[row]) >= youth);
                    let baked = (row < base_rows && kind.static_caster && !kind.deformable)
                        || (resting && !kind.deformable && table.instanced_meta.is_empty());
                    let already = caching_active && !static_pass && caster_rows::bit(held, row);
                    if already
                        || !kind.cast_shadows
                        || (kind.layers & shadow_layers) == 0
                        || (caching_active && baked != static_pass)
                    {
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
            if static_pass {
                for i in (0..count).filter(|i| rebuild_static_mask & (1u8 << i) != 0) {
                    let list = &mut self.static_lists[i];
                    list.finalize();
                    let mut pages = PageRows {
                        statics: &mut self.static_pages,
                        settled: &mut self.settled_pages,
                    };
                    self.casters.remember(i, &list.rows, &mut pages);
                }
            }
        }
        if use_movable_fast_path {
            // Only what some page does not account for: a scene at rest costs nothing.
            let loose = &self.casters.loose;
            self.mov_valid_rows.clear();
            // A full table has fewer rows than the scene has meshes.
            let words = self.casters.movers.len().min(table.len().div_ceil(64));
            for word in 0..words {
                let mut rows = (loose.iter().take(count)).fold(0, |rows, page| rows | page[word]);
                while rows != 0 {
                    self.mov_valid_rows
                        .push(word as u32 * 64 + rows.trailing_zeros());
                    rows &= rows - 1;
                }
            }
            let drawn = (self.mov_valid_rows).partition_point(|&row| (row as usize) < table.len());
            self.mov_valid_rows.truncate(drawn);
            let capacity = self.mov_valid_rows.len();
            if capacity != 0 {
                for (axis, from) in [
                    (&mut self.mov_cx, &table.cx),
                    (&mut self.mov_cy, &table.cy),
                    (&mut self.mov_cz, &table.cz),
                    (&mut self.mov_hx, &table.hx),
                    (&mut self.mov_hy, &table.hy),
                    (&mut self.mov_hz, &table.hz),
                ] {
                    axis.clear();
                    axis.extend(self.mov_valid_rows.iter().map(|&row| from[row as usize]));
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
                        if !caster_rows::bit(&loose[c], row) {
                            return;
                        }
                        let kind = table.kind_of(row);
                        if (kind.layers & shadow_layers) != 0 {
                            movables.push_caster(kind, table, row, caster_lods[c]);
                        }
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
            }
        }
        let mut static_total = 0u32;
        let mut movable_total = 0u32;
        let mut movable_mask = 0u8;
        for i in 0..count {
            if caching_active {
                if (rebuild_static_mask & (1u8 << i)) != 0 {
                    static_total += self.static_lists[i].caster_count();
                }
                self.movable_lists[i].finalize();
                let mov_len = self.movable_lists[i].caster_count();
                movable_total += mov_len;
                if mov_len > 0 {
                    movable_mask |= 1u8 << i;
                }
                #[cfg(feature = "shadow-cache")]
                if use_movable_fast_path
                    && settings.cache.settle_resting
                    && self.settle_cooldown[i] == 0
                    && rebuild_static_mask & (1u8 << i) == 0
                    && self.casters.owe(i, &self.movable_lists[i].rows)
                {
                    self.invalidate_static_page(i);
                }
            } else {
                self.combined_lists[i].finalize();
                movable_total += self.combined_lists[i].caster_count();
            }
        }
        self.casters.clear_moved();
        self.movable_cascade_mask = if caching_active { movable_mask } else { 0 };
        self.telemetry.static_shadow_instances = static_total;
        self.telemetry.movable_shadow_instances = movable_total;
        self.cascades = Some(set);
    }
}
