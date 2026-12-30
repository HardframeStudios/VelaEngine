//! Shadow caster and local-light extraction for [`crate::lighting::LightingPipeline`].
//! Uses per-row [`crate::store::Column::changed_since`] digests so material-only edits
//! never invalidate static shadow layers or scan all meshes.

use crate::{
    geometry::Mesh,
    lighting::{CameraSliceInput, LightingSettings, LightingTelemetry, SunLight},
    scene::Scene,
    store::VACANT,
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
    pub layers: u32,
    pub lod_bias_bits: u32,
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
            layers: mesh.layers,
            lod_bias_bits: mesh.lod_bias.to_bits(),
            static_caster: Self::is_static(mesh),
            cast_shadows: mesh.cast_shadows,
        }
    }

    /// Whether the mesh belongs to static pages whatever moves around it.
    pub fn is_static(mesh: &Mesh) -> bool {
        mesh.cast_shadows && mesh.static_caster && !mesh.deformable()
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
    pub last_removals: u64,
    pub last_origin_generation: u64,
    pub last_static_count: usize,
    pub last_static_digest: u64,
    /// Incremental caster mutations advance the revision without a full hash.
    pub static_digest_stale: bool,
    pub initialized: bool,
    pub movable_rows: Vec<u32>,
    /// Per-cascade bitsets of non-static casters drawn into that static page.
    /// A set bit is omitted from the cascade's movable redraw until its pose changes.
    /// Empty when the page holds none.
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
    /// Bitset of mesh rows that moved since the last extraction (see [`Self::mark_moved`]).
    pub moved_bits: Vec<u64>,
    /// Words of `moved_bits` that may be non-zero.
    pub moved_words: std::ops::Range<usize>,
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
    /// What a movable layer holds that is drawn again only if a pose in it has changed.
    #[cfg(all(feature = "gpu", feature = "csm"))]
    pub pose_checks: [Option<super::MovableLayer>; csm::MAX_CASCADES],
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
    /// See [`local_shadows::LocalShadowExtractInput::lamps_out_of_view`].
    #[cfg(feature = "local-shadows")]
    pub shadow_lamps_out_of_view: bool,
    #[cfg(feature = "local-shadows")]
    pub local_shadows: local_shadows::LocalShadowExtractState,
    /// Shadow layers of the frames that are still on their way.
    #[cfg(all(feature = "gpu", feature = "csm"))]
    pub shadow_frames: vela_shader::Journal<super::drawn::DrawnShadows>,
    pub movable_cascade_mask: u8,
    pub volumetrics: VolumetricExtractState,
    pub telemetry: LightingTelemetry,
    /// Meshes that found room on the GPU after they had been refused, when shadows were last
    /// invalidated for it.
    pub lifted: u64,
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
        for page in &mut self.static_pages {
            page.clear();
        }
        #[cfg(feature = "shadow-cache")]
        self.shadow_cache.invalidate();
        #[cfg(feature = "local-shadows")]
        self.local_shadows.forget_maps();
    }

    lighting_shadow_settle_methods!();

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
            let moved: Option<[&[u32]; 4]> = if !graph_changed {
                Some([&[]; 4])
            } else {
                scene.graph.moved_since(self.last_graph_epoch)
            };
            let edited = if !mesh_changed {
                Some((&[][..], &[][..]))
            } else {
                meshes.changed_since(self.last_mesh_epoch)
            };

            if let (Some(moved_slices), Some((r0, r1))) = (moved, edited) {
                // The table's delta is ours only when its last sync spans exactly the gap since
                // our last look. A skipped frame or another list leaves the scene journal.
                let synced = table.filter(|t| {
                    t.incremental_move_sync
                        && t.is_current(scene)
                        && t.prev_graph_epoch == self.last_graph_epoch
                        && t.graph_epoch == scene.graph.epoch
                });
                let edited = r0.iter().chain(r1).copied();
                let track = self.tracks_moves();
                let mut static_mutated = if let Some(t) = synced {
                    if track {
                        let dirty = if t.refreshed > 0 { &t.dirty[..] } else { &[] };
                        self.mark_moved(dirty.iter().copied().chain(edited));
                    }
                    t.moved_static_caster
                } else {
                    let moved = moved_slices
                        .into_iter()
                        .flatten()
                        .filter_map(|&slot| meshes.sparse.get(slot as usize).copied())
                        .filter(|&row| row != VACANT);
                    if track {
                        self.mark_moved(moved.clone().chain(edited));
                    }
                    moved
                        .filter_map(|row| meshes.values.get(row as usize))
                        .any(RowCasterMeta::is_static)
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
                    if let Some(t) = synced {
                        let dirty = if t.refreshed > 0 { &t.dirty[..] } else { &[] };
                        let rows = dirty.iter().chain(r0.iter()).chain(r1.iter()).copied();
                        self.bump_static_revision_for_rows(scene, table, rebuild_movables, rows);
                    } else {
                        let moved = moved_slices
                            .into_iter()
                            .flatten()
                            .filter_map(|&slot| meshes.sparse.get(slot as usize).copied())
                            .filter(|&row| row != VACANT);
                        let rows = moved.chain(r0.iter().chain(r1.iter()).copied());
                        self.bump_static_revision_for_rows(scene, table, rebuild_movables, rows);
                    }
                }
                self.last_graph_epoch = scene.graph.epoch;
                self.last_mesh_epoch = mesh_epoch;
                return self.static_revision;
            }
        }

        // Full scan fallback: first frame, scene swap, removals, row count change, or overflowed logs.
        // Digest all static casters so multi-camera `update_world()` calls or material edits
        // never spuriously invalidate cached static CSM/local shadows.
        let mut static_count = 0usize;
        // A sum of one hash per caster: rows may trade places when something else despawns.
        let mut static_digest = 0u64;
        self.movable_rows.clear();
        self.row_caster_meta.clear();
        if let Some(meshes) = meshes {
            self.row_caster_meta.reserve(meshes.values.len());
            for (row, (&id, mesh)) in meshes.ids.iter().zip(&meshes.values).enumerate() {
                let meta = RowCasterMeta::from_mesh(mesh);
                self.row_caster_meta.push(meta);
                if meta.static_caster {
                    static_count += 1;
                    let mut caster = 0xCBF2_9CE4_8422_2325u64;
                    let mut mix = |v: u64| {
                        caster = (caster ^ v).wrapping_mul(0x0000_0100_0000_01B3);
                    };
                    mix((u64::from(id.generation) << 32) | u64::from(id.slot));
                    mix(meta.geometry_key as u64);
                    #[cfg(feature = "advanced-lighting")]
                    mix(meta.material_id.map_or(u64::MAX, u64::from));
                    mix((u64::from(meta.layers) << 32) | u64::from(meta.lod_bias_bits));
                    let vis = scene.graph.inherited.get(id.index()).copied().unwrap_or(0);
                    mix(u64::from(vis));
                    if let Some(world) = scene.slot_world(id) {
                        for col in [
                            world.matrix3.x_axis.to_array(),
                            world.matrix3.y_axis.to_array(),
                            world.matrix3.z_axis.to_array(),
                            world.translation.to_array(),
                        ] {
                            for f in col {
                                mix(u64::from(f.to_bits()));
                            }
                        }
                    }
                    // FNV leaves the high input bits weak: finish before adding.
                    caster = (caster ^ caster >> 32).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    static_digest = static_digest.wrapping_add(caster ^ caster >> 29);
                } else if meta.cast_shadows {
                    self.movable_rows.push(row as u32);
                }
            }
        }
        let digest_changed = self.initialized
            && (self.static_digest_stale
                || static_count != self.last_static_count
                || static_digest != self.last_static_digest);
        let mutated = self.initialized && (scene_changed || origin_changed || digest_changed);
        // Without a complete change log we cannot certify baked movable poses.
        self.clear_moved();
        self.drop_settled_shadows();
        let changed = meshes
            .filter(|_| !scene_changed)
            .and_then(|m| m.rows_since(self.last_mesh_epoch));
        self.widen_static_pages(changed, self.row_caster_meta.len());
        if mutated {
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
        self.last_static_digest = static_digest;
        self.static_digest_stale = false;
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

        #[cfg(all(feature = "gpu", feature = "csm"))]
        self.forget_dropped_shadows();
        #[cfg(feature = "csm")]
        if view.table.is_current(scene) {
            self.extract_shadows(scene, &cam, sun, settings, static_rev, &view.table);
        } else {
            let mut table = std::mem::take(&mut self.table);
            table.row_limit = view.table.row_limit;
            table.sync(scene);
            self.extract_shadows(scene, &cam, sun, settings, static_rev, &table);
            self.table = table;
        }

        #[cfg(feature = "clustered-lights")]
        self.extract_local_lights(scene, view, settings, width, height);
        #[cfg(feature = "local-shadows")]
        {
            if view.table.is_current(scene) {
                self.local_shadows
                    .extract(local_shadows::LocalShadowExtractInput {
                        scene,
                        eye: cam.eye,
                        table: &view.table,
                        static_rev,
                        settings,
                        candidates: &self.local_shadow_candidates,
                        lamps_out_of_view: self.shadow_lamps_out_of_view,
                        local_lights: &mut self.local_lights,
                        telemetry: &mut self.telemetry,
                    });
            } else {
                let mut table = std::mem::take(&mut self.table);
                table.row_limit = view.table.row_limit;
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
                        lamps_out_of_view: self.shadow_lamps_out_of_view,
                        local_lights: &mut self.local_lights,
                        telemetry: &mut self.telemetry,
                    });
                self.table = table;
            }
        }

        self.volumetrics
            .extract(scene, &cam, settings, width, height);
        self.telemetry.visible_fog_volumes = self.volumetrics.visible_volumes;
        self.telemetry.lost_fog_volumes = self.volumetrics.lost_volumes;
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
        let sun_active = sun.radiance.max_element() > 1e-6;
        let sun_debug = matches!(
            settings.debug_view,
            vela_lighting::DebugView::Cascades | vela_lighting::DebugView::CacheStatus
        );
        if !settings.stage_enabled(STAGE_CSM) || (!sun_active && !sun_debug) {
            self.clear_moved();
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
            for c in 0..count {
                if (plan.rebuild_static_mask & (1u8 << c)) != 0
                    && (!settings.cache.settle_resting || self.settle_cooldown[c] > 0)
                {
                    self.settled_pages[c].clear();
                }
            }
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
        let receivers = self.receivers;
        let caster_lods: [_; csm::MAX_CASCADES] = std::array::from_fn(|i| casters::ShadowLod {
            receivers: receivers[i].as_ref(),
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
            && meshes.is_some_and(|m| self.last_mesh_epoch == m.epoch);

        // A rebuild uses a different, padded grid. Only miss lanes are
        // current-basis static pages; hits need neither culling nor drawing.
        // Pages come first: what they bake must not be drawn into the movable layer too,
        // which would keep that copy until something else makes it redraw.
        for static_pass in [true, false] {
            let moved_bits = self.moved_bits.as_slice();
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
                    let moving = moved_bits
                        .get(row >> 6)
                        .is_some_and(|word| (word & (1u64 << (row & 63))) != 0);
                    let baked = (row < base_rows && kind.static_caster && !kind.deformable)
                        || (can_settle
                            && static_pass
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
                    self.static_lists[i].finalize();
                    #[cfg(feature = "shadow-cache")]
                    self.remember_baked_page_with_settle(
                        i,
                        settings.cache.settle_resting && self.settle_cooldown[i] == 0,
                    );
                    #[cfg(not(feature = "shadow-cache"))]
                    self.remember_baked_page(i);
                }
            }
        }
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
                        let kind = table.kind_of(row);
                        if (kind.layers & shadow_layers) != 0 {
                            self.movable_lists[c].push_caster(kind, table, row, caster_lods[c]);
                        }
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
            } else {
                self.combined_lists[i].finalize();
                movable_total += self.combined_lists[i].caster_count();
            }
        }
        self.clear_moved();
        self.movable_cascade_mask = if caching_active { movable_mask } else { 0 };
        self.telemetry.static_shadow_instances = static_total;
        self.telemetry.movable_shadow_instances = movable_total;
        self.cascades = Some(set);
    }
}
