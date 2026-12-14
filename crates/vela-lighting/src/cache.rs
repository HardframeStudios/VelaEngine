//! Stage 2 — Zero-blit dual-array page-pinned static/movable directional shadow cache.
//!
//! Static casters render into persistent `static_shadow_array` layers only when
//! the sun rotates, a static caster changes, `caster_back_distance` changes, or
//! the camera slice leaves (or shrinks far below) its padded page-pinned ortho bounds.
//! Movable casters render independently into `active_shadow_array` with `LoadOp::Clear(0.0)`
//! only for cascades with movable casters, and `forward_lit.wesl` composes the two
//! layers with early-out when `vis_static <= 0.001`.

use crate::csm::{
    CascadeBoundsSimd, CascadeConfig, CascadeSet, CascadeSlice, MAX_CASCADES, SliceBuildParams,
    build_snapped_slice,
};
use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct CascadeCacheConfig {
    pub enabled: bool,
    /// Radius margin multiplier so gentle camera motion stays inside cached static bounds.
    pub padding_scale: f32,
    /// Snap static cache centers to coarse light-space pages (in shadow texels).
    pub page_snap_texels: u32,
    /// Minimum dot product between previous and current sun directions to retain cache.
    pub sun_cos_epsilon: f32,
}

impl Default for CascadeCacheConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            padding_scale: 1.18,
            page_snap_texels: 32,
            sun_cos_epsilon: 0.999995,
        }
    }
}

/// Persistent cache slot for one directional cascade layer.
#[derive(Clone, Copy, Debug)]
pub struct CascadeCacheEntry {
    pub static_valid: bool,
    pub composite_clean: bool,
    pub sun_direction: Vec3,
    pub static_revision: u64,
    pub shadow_size: u32,
    pub caster_back_distance: f32,
    pub cached_slice: CascadeSlice,
}

impl Default for CascadeCacheEntry {
    fn default() -> Self {
        Self {
            static_valid: false,
            composite_clean: false,
            sun_direction: Vec3::Y,
            static_revision: 0,
            shadow_size: 0,
            caster_back_distance: 0.0,
            cached_slice: CascadeSlice::default(),
        }
    }
}

/// Frame action plan emitted by [`ShadowCache::evaluate`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ShadowCachePlan {
    pub caching_active: bool,
    /// Bit `i` is 1 when cascade `i` must re-render static casters into `static_shadow_array[i]`.
    pub rebuild_static_mask: u8,
    /// Bit `i` is 1 when cascade `i` was a cache hit this frame (for debug visualization & telemetry).
    pub hit_mask: u8,
    /// Bit `i` is 1 when `active_shadow_array[i]` already matches `static_shadow_array[i]` cleanly.
    pub composite_clean_mask: u8,
    pub frame_hits: u32,
    pub frame_misses: u32,
}

/// Dual-state static/movable shadow cache across all cascades.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShadowCache {
    pub entries: [CascadeCacheEntry; MAX_CASCADES],
    pub total_hits: u64,
    pub total_misses: u64,
}

impl ShadowCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn invalidate(&mut self) {
        for e in &mut self.entries {
            e.static_valid = false;
            e.composite_clean = false;
        }
    }

    /// Evaluate cache residency for every active cascade and update `cascades` in place
    /// so fragment projection and caster culling share the exact cached texel grid.
    pub fn evaluate(
        &mut self,
        cache_cfg: &CascadeCacheConfig,
        csm_cfg: &CascadeConfig,
        sun_direction: Vec3,
        static_revision: u64,
        cascades: &mut CascadeSet,
    ) -> ShadowCachePlan {
        let sun = sun_direction.try_normalize().unwrap_or(Vec3::Y);
        let count = cascades.count.min(MAX_CASCADES);
        let mut plan = ShadowCachePlan {
            caching_active: cache_cfg.enabled,
            ..Default::default()
        };

        if !cache_cfg.enabled {
            self.invalidate();
            plan.rebuild_static_mask = ((1u16 << count) - 1) as u8;
            plan.frame_misses = count as u32;
            self.total_misses += count as u64;
            return plan;
        }

        let padding = cache_cfg.padding_scale.clamp(1.0, 2.0);
        for i in 0..count {
            let live = cascades.slices[i];
            let entry = &mut self.entries[i];
            let live_center_ls = live.basis.transpose() * live.snapped_center;
            let live_back = csm_cfg.caster_back_distance.max(live.radius * 2.0);
            let max_cached_radius = live.radius * padding * 1.25 + 0.25;

            let hit = entry.static_valid
                && entry.static_revision == static_revision
                && entry.shadow_size == csm_cfg.shadow_size
                && (entry.caster_back_distance - csm_cfg.caster_back_distance).abs() <= 1e-3
                && entry.cached_slice.radius <= max_cached_radius
                && entry.sun_direction.dot(sun) >= cache_cfg.sun_cos_epsilon
                && slice_contained_in_cache(
                    &entry.cached_slice,
                    live_center_ls,
                    live.radius,
                    live_back,
                );

            if hit {
                let mut reused = entry.cached_slice;
                reused.split_near = live.split_near;
                reused.split_far = live.split_far;
                reused.raw_far = live.raw_far;
                reused.fade_plane = live.fade_plane;
                reused.fade_length = live.fade_length;
                cascades.slices[i] = reused;
                plan.hit_mask |= 1u8 << i;
                if entry.composite_clean {
                    plan.composite_clean_mask |= 1u8 << i;
                }
                plan.frame_hits += 1;
                self.total_hits += 1;
            } else {
                let extra_z_pad = (live.radius * (padding - 1.0)).max(0.5);
                let padded = build_snapped_slice(
                    SliceBuildParams {
                        basis: cascades.basis,
                        world_center: live.snapped_center,
                        radius: live.radius * padding,
                        shadow_size: csm_cfg.shadow_size,
                        snap_texels: cache_cfg.page_snap_texels.max(1),
                        caster_back_distance: csm_cfg.caster_back_distance + extra_z_pad,
                    },
                    live.split_near,
                    live.split_far,
                    live.raw_far,
                    live.fade_plane,
                    live.fade_length,
                );
                entry.static_valid = true;
                entry.composite_clean = false;
                entry.sun_direction = sun;
                entry.static_revision = static_revision;
                entry.shadow_size = csm_cfg.shadow_size;
                entry.caster_back_distance = csm_cfg.caster_back_distance;
                entry.cached_slice = padded;
                cascades.slices[i] = padded;
                plan.rebuild_static_mask |= 1u8 << i;
                plan.frame_misses += 1;
                self.total_misses += 1;
            }
        }

        cascades.simd = CascadeBoundsSimd::from_slices(cascades.basis, &cascades.slices, count);
        plan
    }

    /// Record whether movable casters are active in each cascade layer this frame.
    ///
    /// Under the zero-blit dual-array cache, `composite_clean` marks static-valid cascades
    /// with zero movable casters so callers and telemetry can identify zero-work cascades.
    pub fn record_composite_state(&mut self, count: usize, movable_nonempty_mask: u8) {
        for (i, entry) in self
            .entries
            .iter_mut()
            .enumerate()
            .take(count.min(MAX_CASCADES))
        {
            let has_movable = (movable_nonempty_mask & (1u8 << i)) != 0;
            entry.composite_clean = entry.static_valid && !has_movable;
        }
    }
}

/// True iff the unpadded live sphere `(live_center_ls, live_radius)` and its sun-side
/// caster extension `live_back` fit inside the cached static cascade's light-space ortho volume.
#[inline]
pub fn slice_contained_in_cache(
    cached: &CascadeSlice,
    live_center_ls: Vec3,
    live_radius: f32,
    live_back: f32,
) -> bool {
    let dx = (live_center_ls.x - cached.center_ls.x).abs();
    let dy = (live_center_ls.y - cached.center_ls.y).abs();
    let z_ok = live_center_ls.z - live_radius >= cached.min_z_ls
        && live_center_ls.z + live_radius + live_back <= cached.max_z_ls;
    dx + live_radius <= cached.radius && dy + live_radius <= cached.radius && z_ok
}
