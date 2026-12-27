//! Stage 2 — Zero-blit page-pinned static/movable directional shadow cache.
//!
//! Static casters render into persistent layers of their own only when
//! the sun rotates, a static caster changes, `caster_back_distance` changes, the
//! target texture generation changes, or the camera slice leaves its padded ortho bounds.
//! Static layers are marked valid only *after* `encode_shadows` renders them via
//! [`ShadowCache::confirm_rendered`], preventing stale hits on dropped frames.

use crate::csm::{
    CascadeConfig, CascadeSet, CascadeSlice, MAX_CASCADES, SliceBuildParams, build_snapped_slice,
};
use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct CascadeCacheConfig {
    pub enabled: bool,
    /// Radius margin multiplier so gentle camera motion stays inside cached static bounds.
    pub padding_scale: f32,
    /// Snap static cache centers to coarse light-space pages (in shadow texels).
    pub page_snap_texels: u32,
    /// Maximum projected ground displacement in cached texels per layer.
    pub sun_error_texels: f32,
    /// Optional additional angular cutoff, never a substitute for projected error.
    pub sun_cos_epsilon: f32,
    /// Tangent of the sun half-angle; infinity retains the full PCSS budget.
    pub sun_cone: f32,
    /// Frame update cadence for movable shadow cascades starting at `far_movable_start_cascade` (`<= 1` updates every frame).
    pub far_movable_cadence: u8,
    /// First cascade index eligible for staggered far movable updates (default `2` -> cascades 2 and 3).
    pub far_movable_start_cascade: u8,
}

impl Default for CascadeCacheConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            padding_scale: 1.18,
            page_snap_texels: 32,
            sun_error_texels: 0.5,
            sun_cos_epsilon: 0.999995,
            sun_cone: f32::INFINITY,
            far_movable_cadence: 2,
            far_movable_start_cascade: 2,
        }
    }
}

/// Persistent cache slot for one directional cascade layer.
#[derive(Clone, Copy, Debug)]
pub struct CascadeCacheEntry {
    pub static_valid: bool,
    /// Set by `evaluate` on a miss; promoted to `static_valid` only by `confirm_rendered`.
    pub pending_valid: bool,
    pub composite_clean: bool,
    pub sun_direction: Vec3,
    pub static_revision: u64,
    pub shadow_size: u32,
    pub shadow_layers: u32,
    pub caster_back_distance: f32,
    pub cached_slice: CascadeSlice,
}

impl Default for CascadeCacheEntry {
    fn default() -> Self {
        Self {
            static_valid: false,
            pending_valid: false,
            composite_clean: false,
            sun_direction: Vec3::Y,
            static_revision: 0,
            shadow_size: 0,
            shadow_layers: 0,
            caster_back_distance: 0.0,
            cached_slice: CascadeSlice::default(),
        }
    }
}

/// Frame action plan emitted by [`ShadowCache::evaluate`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ShadowCachePlan {
    pub caching_active: bool,
    /// Bit `i` is 1 when cascade `i` must re-render static casters into its cached layer.
    pub rebuild_static_mask: u8,
    /// Bit `i` is 1 when cascade `i` was a cache hit this frame (for debug visualization & telemetry).
    pub hit_mask: u8,
    /// Bit `i` is 1 when the layer of cascade `i` drawn every frame matches its cached one cleanly.
    pub composite_clean_mask: u8,
    pub frame_hits: u32,
    pub frame_misses: u32,
}

/// Dual-state static/movable shadow cache across all cascades.
#[derive(Clone, Copy, Debug)]
pub struct ShadowCache {
    pub entries: [CascadeCacheEntry; MAX_CASCADES],
    /// Generation of the paired GPU [`crate::gpu_targets::ShadowTargets`]; mismatch auto-invalidates.
    pub target_generation: u64,
    pub total_hits: u64,
    pub total_misses: u64,
}

impl Default for ShadowCache {
    fn default() -> Self {
        Self {
            entries: [CascadeCacheEntry::default(); MAX_CASCADES],
            target_generation: 0,
            total_hits: 0,
            total_misses: 0,
        }
    }
}

impl ShadowCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn invalidate(&mut self) {
        for e in &mut self.entries {
            e.static_valid = false;
            e.pending_valid = false;
            e.composite_clean = false;
        }
    }

    /// Synchronize with the owning GPU shadow target texture generation.
    /// Automatically invalidates all layers whenever the texture array was created or resized.
    /// Layers planned for this frame stay pending: they are drawn into the new array.
    pub fn sync_target_generation(&mut self, generation: u64) {
        if generation == 0 {
            return;
        }
        if self.target_generation == 0 {
            self.target_generation = generation;
        } else if self.target_generation != generation {
            for entry in &mut self.entries {
                entry.static_valid = false;
                entry.composite_clean = false;
            }
            self.target_generation = generation;
        }
    }

    /// Evaluate cache residency for every active cascade and update `cascades` in place
    /// so fragment projection and caster culling share the exact cached texel grid and basis.
    pub fn evaluate(
        &mut self,
        cache_cfg: &CascadeCacheConfig,
        csm_cfg: &CascadeConfig,
        sun_direction: Vec3,
        static_revision: u64,
        cascades: &mut CascadeSet,
    ) -> ShadowCachePlan {
        self.evaluate_view(
            cache_cfg,
            csm_cfg,
            sun_direction,
            static_revision,
            cascades,
            None,
        )
    }

    /// With a camera, also accept a page containing the actual swept view
    /// slice, even if an unused corner of its bounding sphere went outside.
    pub fn evaluate_view(
        &mut self,
        cache_cfg: &CascadeCacheConfig,
        csm_cfg: &CascadeConfig,
        sun_direction: Vec3,
        static_revision: u64,
        cascades: &mut CascadeSet,
        camera: Option<&crate::CameraSliceInput>,
    ) -> ShadowCachePlan {
        let sun = sun_direction.try_normalize().unwrap_or(Vec3::Y);
        let count = cascades.count.min(MAX_CASCADES);
        let mut plan = ShadowCachePlan {
            caching_active: cache_cfg.enabled,
            ..Default::default()
        };

        if !cache_cfg.enabled {
            self.invalidate();
            cascades.slices = cascades.movable_slices;
            plan.rebuild_static_mask = ((1u16 << count) - 1) as u8;
            plan.frame_misses = count as u32;
            self.total_misses += count as u64;
            return plan;
        }

        let padding = cache_cfg.padding_scale.clamp(1.0, 2.0);
        for i in 0..count {
            let live = cascades.movable_slices[i];
            let entry = &mut self.entries[i];
            // Test containment in the actual page basis, not the live one.
            let live_center_ls = entry.cached_slice.basis.transpose() * live.snapped_center;
            let live_back = csm_cfg.caster_back_distance.max(live.radius * 2.0);
            let max_cached_radius = live.radius * padding * 1.25 + 0.25;

            let hit = entry.static_valid
                && entry.static_revision == static_revision
                && entry.shadow_size == csm_cfg.shadow_size
                && entry.shadow_layers == csm_cfg.shadow_layers
                && (entry.caster_back_distance - csm_cfg.caster_back_distance).abs() <= 1e-3
                && entry.cached_slice.radius <= max_cached_radius
                && (entry.sun_direction == sun
                    || (entry.sun_direction.dot(sun) >= cache_cfg.sun_cos_epsilon
                        && projected_sun_error(entry, sun) <= cache_cfg.sun_error_texels.max(0.)))
                && (slice_contained_in_cache(
                    &entry.cached_slice,
                    live_center_ls,
                    live.radius,
                    live_back,
                ) || camera.is_some_and(|cam| {
                    let filtered = CascadeConfig {
                        pcf_radius_texels: cascades.filter_radius_world(csm_cfg).min(
                            cache_cfg.sun_cone
                                / entry
                                    .cached_slice
                                    .view_projection
                                    .row(2)
                                    .truncate()
                                    .length(),
                        ) / entry.cached_slice.texel_size,
                        ..*csm_cfg
                    };
                    receiver_slice_contained(cam, &filtered, &entry.cached_slice, &live, live_back)
                }));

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
                // Do NOT mark `static_valid = true` until `confirm_rendered` confirms GPU encoding.
                entry.static_valid = false;
                entry.pending_valid = true;
                entry.composite_clean = false;
                entry.sun_direction = sun;
                entry.static_revision = static_revision;
                entry.shadow_size = csm_cfg.shadow_size;
                entry.shadow_layers = csm_cfg.shadow_layers;
                entry.caster_back_distance = csm_cfg.caster_back_distance;
                entry.cached_slice = padded;
                cascades.slices[i] = padded;
                plan.rebuild_static_mask |= 1u8 << i;
                plan.frame_misses += 1;
                self.total_misses += 1;
            }
        }

        plan
    }

    /// Promote pending rebuilt static layers to `static_valid = true` once their GPU
    /// shadow render passes have actually been encoded into `target_generation`.
    pub fn confirm_rendered(&mut self, rendered_static_mask: u8, target_generation: u64) {
        if target_generation != 0 {
            if self.target_generation == 0 {
                self.target_generation = target_generation;
            } else if self.target_generation != target_generation {
                self.invalidate();
                self.target_generation = target_generation;
                return;
            }
        }
        for (i, entry) in self.entries.iter_mut().enumerate() {
            if (rendered_static_mask & (1u8 << i)) != 0 && entry.pending_valid {
                entry.static_valid = true;
                entry.pending_valid = false;
            }
        }
    }

    /// The static layers in `mask` were recorded in a frame that was never submitted.
    pub fn forget(&mut self, mask: u8) {
        for (i, entry) in self.entries.iter_mut().enumerate() {
            if mask & (1u8 << i) != 0 {
                entry.static_valid = false;
                entry.composite_clean = false;
            }
        }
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

/// Worst ground-plane shadow displacement in cached texels. A cached ray
/// of length d spans height d * old.y, so a new ray spanning the same height
/// has length d * old.y / sun.y. Bound d by the entire caster/receiver depth
/// range of this page. Unlike acos(dot), subtraction resolves sub-milliradian
/// changes near the horizon and accounts for both elevation and azimuth.
pub fn projected_sun_error(entry: &CascadeCacheEntry, sun: Vec3) -> f32 {
    let old = entry.sun_direction;
    if old == sun {
        return 0.;
    }
    if old.y * sun.y <= 0. {
        return f32::INFINITY;
    }
    let page = &entry.cached_slice;
    let delta = old - sun * (old.y / sun.y);
    delta.length() * (page.max_z_ls - page.min_z_ls) / page.texel_size
}

/// The eight corners bound the convex receiver slice in every light-space
/// direction. Include the whole filter footprint and the sunward caster tail;
/// never use the scissor, which is already clamped to the page.
pub fn receiver_slice_contained(
    cam: &crate::CameraSliceInput,
    cfg: &CascadeConfig,
    cached: &CascadeSlice,
    live: &CascadeSlice,
    back: f32,
) -> bool {
    let candidate = CascadeSlice {
        split_near: live.split_near,
        split_far: live.split_far,
        ..*cached
    };
    let Some(receivers) = crate::receivers::ReceiverFootprint::new(cam, &candidate, cfg) else {
        return false;
    };
    let limit = cached.radius - receivers.filter;
    let to_light = cached.basis.transpose();
    receivers.corners.iter().all(|&p| {
        let q = to_light * p;
        (q.x - cached.center_ls.x).abs() <= limit
            && (q.y - cached.center_ls.y).abs() <= limit
            && q.z - receivers.filter >= cached.min_z_ls
            && q.z + receivers.filter + back <= cached.max_z_ls
    })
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
