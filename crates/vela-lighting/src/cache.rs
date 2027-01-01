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
    /// Maximum padded static pages to fill per frame (0 = unlimited). On
    /// excess misses draw the live receiver footprint, never a stale page.
    /// Trades extra draws on subsequent frames for smaller simultaneous fills.
    pub static_fill_budget: u8,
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
    /// Bake non-static casters that are currently at rest into rebuilding static cascade pages
    /// (default `true`). Disable in scenes with sliding animation radii (e.g. distance-faded wind)
    /// so waking casters never invalidate cached static pages.
    pub settle_resting: bool,
    /// Frames to pause resting-caster baking on a cascade after repeated settled-caster evictions
    /// (thrashing protection, default `60`; `0` disables automatic cooldown). Single stop-start
    /// casters still re-bake on the very next rebuild.
    pub settle_thrash_cooldown: u32,
}

impl Default for CascadeCacheConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            padding_scale: 1.18,
            static_fill_budget: 0,
            page_snap_texels: 32,
            sun_error_texels: 0.5,
            sun_cos_epsilon: 0.999995,
            sun_cone: f32::INFINITY,
            far_movable_cadence: 2,
            far_movable_start_cascade: 2,
            settle_resting: true,
            settle_thrash_cooldown: 60,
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
    pub lod_scale: f32,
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
            lod_scale: 1.0,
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
    /// Static casters drawn just for the current view, not reusable pages.
    pub transient_static_mask: u8,
    /// Bit `i` is 1 when cascade `i` was a cache hit this frame (for debug visualization & telemetry).
    pub hit_mask: u8,
    /// Bit `i` is 1 when the layer of cascade `i` drawn every frame matches its cached one cleanly.
    pub composite_clean_mask: u8,
    pub frame_hits: u32,
    pub frame_misses: u32,
}

impl ShadowCachePlan {
    /// Layers whose static depth must be overwritten, including one-frame draws.
    pub fn raster_static_mask(self) -> u8 {
        self.rebuild_static_mask | self.transient_static_mask
    }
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

    /// Invalidate only cascades marked in `affected_mask` and advance `static_revision` on
    /// unaffected still-valid cascades so distant static edits/streaming never thrash near pages.
    pub fn advance_unaffected_revision(&mut self, affected_mask: u8, old_rev: u64, new_rev: u64) {
        for (i, entry) in self.entries.iter_mut().enumerate() {
            if (affected_mask & (1u8 << i)) != 0 {
                entry.static_valid = false;
                entry.pending_valid = false;
                entry.composite_clean = false;
            } else if entry.static_valid && entry.static_revision == old_rev {
                entry.static_revision = new_rev;
            }
        }
    }

    /// Synchronize with the owning GPU shadow target texture generation.
    /// Automatically invalidates all layers whenever the texture array was created or resized.
    pub fn sync_target_generation(&mut self, generation: u64) {
        if generation == 0 {
            return;
        }
        if self.target_generation == 0 {
            self.target_generation = generation;
        } else if self.target_generation != generation {
            self.invalidate();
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
                && (entry.lod_scale - csm_cfg.lod_scale).abs() <= 1e-4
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
                entry.lod_scale = csm_cfg.lod_scale;
                entry.cached_slice = padded;
                cascades.slices[i] = padded;
                plan.rebuild_static_mask |= 1u8 << i;
                plan.frame_misses += 1;
                self.total_misses += 1;
            }
        }

        let budget = u32::from(cache_cfg.static_fill_budget);
        if budget > 0 {
            // Fill the largest pages first. On a burst of misses the cheaper
            // near layers can use the tightly culled live cut until their turn.
            // A transient layer must remain invalid even after GPU submission.
            while plan.rebuild_static_mask.count_ones() > budget {
                let i = plan.rebuild_static_mask.trailing_zeros() as usize;
                plan.rebuild_static_mask &= !(1 << i);
                plan.transient_static_mask |= 1 << i;
                self.entries[i].pending_valid = false;
                cascades.slices[i] = cascades.movable_slices[i];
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

/// Contiguous SoA world-space bounding boxes tested against cached shadow cascades.
#[derive(Clone, Copy)]
pub struct BoxStreams<'a> {
    pub cx: &'a [f32],
    pub cy: &'a [f32],
    pub cz: &'a [f32],
    pub hx: &'a [f32],
    pub hy: &'a [f32],
    pub hz: &'a [f32],
}

/// Scalar light-space AABB vs cached cascade slice overlap test.
#[inline]
pub fn slice_overlaps_box(slice: &CascadeSlice, center: Vec3, half: Vec3) -> bool {
    let bx = slice.basis.x_axis;
    let by = slice.basis.y_axis;
    let bz = slice.basis.z_axis;
    let lx = bx.dot(center);
    let ly = by.dot(center);
    let lz = bz.dot(center);
    let rx = bx.abs().dot(half);
    let ry = by.abs().dot(half);
    let rz = bz.abs().dot(half);
    (lx - slice.center_ls.x).abs() <= slice.radius + rx
        && (ly - slice.center_ls.y).abs() <= slice.radius + ry
        && lz + rz >= slice.min_z_ls
        && lz - rz <= slice.max_z_ls
}

/// SIMD 4-wide test returning `true` as soon as any box in `boxes` overlaps `slice`'s cached
/// light-space ortho volume. Non-finite (`NaN`) hidden boxes evaluate to `false`.
pub fn slice_overlaps_any_box_simd(slice: &CascadeSlice, boxes: BoxStreams<'_>) -> bool {
    let n = boxes
        .cx
        .len()
        .min(boxes.cy.len())
        .min(boxes.cz.len())
        .min(boxes.hx.len())
        .min(boxes.hy.len())
        .min(boxes.hz.len());
    if n == 0 {
        return false;
    }
    // Only the blocks below read these: a target without one of them would warn.
    #[cfg(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    let (bx, by, bz, abx, aby, abz) = {
        let (bx, by, bz) = (slice.basis.x_axis, slice.basis.y_axis, slice.basis.z_axis);
        (bx, by, bz, bx.abs(), by.abs(), bz.abs())
    };
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        // SAFETY: `aarch64` mandates NEON; `i + 4 <= n` guarantees every 4-lane load is in bounds.
        unsafe {
            let v_bxx = vdupq_n_f32(bx.x);
            let v_bxy = vdupq_n_f32(bx.y);
            let v_bxz = vdupq_n_f32(bx.z);
            let v_byx = vdupq_n_f32(by.x);
            let v_byy = vdupq_n_f32(by.y);
            let v_byz = vdupq_n_f32(by.z);
            let v_bzx = vdupq_n_f32(bz.x);
            let v_bzy = vdupq_n_f32(bz.y);
            let v_bzz = vdupq_n_f32(bz.z);
            let v_abxx = vdupq_n_f32(abx.x);
            let v_abxy = vdupq_n_f32(abx.y);
            let v_abxz = vdupq_n_f32(abx.z);
            let v_abyx = vdupq_n_f32(aby.x);
            let v_abyy = vdupq_n_f32(aby.y);
            let v_abyz = vdupq_n_f32(aby.z);
            let v_abzx = vdupq_n_f32(abz.x);
            let v_abzy = vdupq_n_f32(abz.y);
            let v_abzz = vdupq_n_f32(abz.z);
            let v_clx = vdupq_n_f32(slice.center_ls.x);
            let v_cly = vdupq_n_f32(slice.center_ls.y);
            let v_rad = vdupq_n_f32(slice.radius);
            let v_minz = vdupq_n_f32(slice.min_z_ls);
            let v_maxz = vdupq_n_f32(slice.max_z_ls);

            while i + 4 <= n {
                let cx = vld1q_f32(boxes.cx.as_ptr().add(i));
                let cy = vld1q_f32(boxes.cy.as_ptr().add(i));
                let cz = vld1q_f32(boxes.cz.as_ptr().add(i));
                let hx = vld1q_f32(boxes.hx.as_ptr().add(i));
                let hy = vld1q_f32(boxes.hy.as_ptr().add(i));
                let hz = vld1q_f32(boxes.hz.as_ptr().add(i));

                let lx = vfmaq_f32(vfmaq_f32(vmulq_f32(v_bxx, cx), v_bxy, cy), v_bxz, cz);
                let rx = vfmaq_f32(vfmaq_f32(vmulq_f32(v_abxx, hx), v_abxy, hy), v_abxz, hz);
                let ok_x = vcleq_f32(vabdq_f32(lx, v_clx), vaddq_f32(v_rad, rx));

                let ly = vfmaq_f32(vfmaq_f32(vmulq_f32(v_byx, cx), v_byy, cy), v_byz, cz);
                let ry = vfmaq_f32(vfmaq_f32(vmulq_f32(v_abyx, hx), v_abyy, hy), v_abyz, hz);
                let ok_y = vcleq_f32(vabdq_f32(ly, v_cly), vaddq_f32(v_rad, ry));

                let lz = vfmaq_f32(vfmaq_f32(vmulq_f32(v_bzx, cx), v_bzy, cy), v_bzz, cz);
                let rz = vfmaq_f32(vfmaq_f32(vmulq_f32(v_abzx, hx), v_abzy, hy), v_abzz, hz);
                let ok_z0 = vcgeq_f32(vaddq_f32(lz, rz), v_minz);
                let ok_z1 = vcleq_f32(vsubq_f32(lz, rz), v_maxz);

                let hit = vandq_u32(vandq_u32(ok_x, ok_y), vandq_u32(ok_z0, ok_z1));
                if vmaxvq_u32(hit) != 0 {
                    return true;
                }
                i += 4;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        // SAFETY: `x86_64` mandates SSE2; `i + 4 <= n` guarantees every 4-lane unaligned load is in bounds.
        unsafe {
            let v_bxx = _mm_set1_ps(bx.x);
            let v_bxy = _mm_set1_ps(bx.y);
            let v_bxz = _mm_set1_ps(bx.z);
            let v_byx = _mm_set1_ps(by.x);
            let v_byy = _mm_set1_ps(by.y);
            let v_byz = _mm_set1_ps(by.z);
            let v_bzx = _mm_set1_ps(bz.x);
            let v_bzy = _mm_set1_ps(bz.y);
            let v_bzz = _mm_set1_ps(bz.z);
            let v_abxx = _mm_set1_ps(abx.x);
            let v_abxy = _mm_set1_ps(abx.y);
            let v_abxz = _mm_set1_ps(abx.z);
            let v_abyx = _mm_set1_ps(aby.x);
            let v_abyy = _mm_set1_ps(aby.y);
            let v_abyz = _mm_set1_ps(aby.z);
            let v_abzx = _mm_set1_ps(abz.x);
            let v_abzy = _mm_set1_ps(abz.y);
            let v_abzz = _mm_set1_ps(abz.z);
            let v_clx = _mm_set1_ps(slice.center_ls.x);
            let v_cly = _mm_set1_ps(slice.center_ls.y);
            let v_rad = _mm_set1_ps(slice.radius);
            let v_minz = _mm_set1_ps(slice.min_z_ls);
            let v_maxz = _mm_set1_ps(slice.max_z_ls);
            let abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7FFF_FFFFu32 as i32));

            while i + 4 <= n {
                let cx = _mm_loadu_ps(boxes.cx.as_ptr().add(i));
                let cy = _mm_loadu_ps(boxes.cy.as_ptr().add(i));
                let cz = _mm_loadu_ps(boxes.cz.as_ptr().add(i));
                let hx = _mm_loadu_ps(boxes.hx.as_ptr().add(i));
                let hy = _mm_loadu_ps(boxes.hy.as_ptr().add(i));
                let hz = _mm_loadu_ps(boxes.hz.as_ptr().add(i));

                let lx = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(v_bxx, cx), _mm_mul_ps(v_bxy, cy)),
                    _mm_mul_ps(v_bxz, cz),
                );
                let rx = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(v_abxx, hx), _mm_mul_ps(v_abxy, hy)),
                    _mm_mul_ps(v_abxz, hz),
                );
                let dx = _mm_and_ps(_mm_sub_ps(lx, v_clx), abs_mask);
                let ok_x = _mm_cmple_ps(dx, _mm_add_ps(v_rad, rx));

                let ly = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(v_byx, cx), _mm_mul_ps(v_byy, cy)),
                    _mm_mul_ps(v_byz, cz),
                );
                let ry = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(v_abyx, hx), _mm_mul_ps(v_abyy, hy)),
                    _mm_mul_ps(v_abyz, hz),
                );
                let dy = _mm_and_ps(_mm_sub_ps(ly, v_cly), abs_mask);
                let ok_y = _mm_cmple_ps(dy, _mm_add_ps(v_rad, ry));

                let lz = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(v_bzx, cx), _mm_mul_ps(v_bzy, cy)),
                    _mm_mul_ps(v_bzz, cz),
                );
                let rz = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(v_abzx, hx), _mm_mul_ps(v_abzy, hy)),
                    _mm_mul_ps(v_abzz, hz),
                );
                let ok_z0 = _mm_cmpge_ps(_mm_add_ps(lz, rz), v_minz);
                let ok_z1 = _mm_cmple_ps(_mm_sub_ps(lz, rz), v_maxz);

                let hit = _mm_and_ps(_mm_and_ps(ok_x, ok_y), _mm_and_ps(ok_z0, ok_z1));
                if _mm_movemask_ps(hit) != 0 {
                    return true;
                }
                i += 4;
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        // SAFETY: `simd128` is enabled; `i + 4 <= n` guarantees every `v128_load` is in bounds.
        unsafe {
            let v_bxx = f32x4_splat(bx.x);
            let v_bxy = f32x4_splat(bx.y);
            let v_bxz = f32x4_splat(bx.z);
            let v_byx = f32x4_splat(by.x);
            let v_byy = f32x4_splat(by.y);
            let v_byz = f32x4_splat(by.z);
            let v_bzx = f32x4_splat(bz.x);
            let v_bzy = f32x4_splat(bz.y);
            let v_bzz = f32x4_splat(bz.z);
            let v_abxx = f32x4_splat(abx.x);
            let v_abxy = f32x4_splat(abx.y);
            let v_abxz = f32x4_splat(abx.z);
            let v_abyx = f32x4_splat(aby.x);
            let v_abyy = f32x4_splat(aby.y);
            let v_abyz = f32x4_splat(aby.z);
            let v_abzx = f32x4_splat(abz.x);
            let v_abzy = f32x4_splat(abz.y);
            let v_abzz = f32x4_splat(abz.z);
            let v_clx = f32x4_splat(slice.center_ls.x);
            let v_cly = f32x4_splat(slice.center_ls.y);
            let v_rad = f32x4_splat(slice.radius);
            let v_minz = f32x4_splat(slice.min_z_ls);
            let v_maxz = f32x4_splat(slice.max_z_ls);

            while i + 4 <= n {
                let cx = v128_load(boxes.cx.as_ptr().add(i).cast());
                let cy = v128_load(boxes.cy.as_ptr().add(i).cast());
                let cz = v128_load(boxes.cz.as_ptr().add(i).cast());
                let hx = v128_load(boxes.hx.as_ptr().add(i).cast());
                let hy = v128_load(boxes.hy.as_ptr().add(i).cast());
                let hz = v128_load(boxes.hz.as_ptr().add(i).cast());

                let lx = f32x4_add(
                    f32x4_add(f32x4_mul(v_bxx, cx), f32x4_mul(v_bxy, cy)),
                    f32x4_mul(v_bxz, cz),
                );
                let rx = f32x4_add(
                    f32x4_add(f32x4_mul(v_abxx, hx), f32x4_mul(v_abxy, hy)),
                    f32x4_mul(v_abxz, hz),
                );
                let ok_x = f32x4_le(f32x4_abs(f32x4_sub(lx, v_clx)), f32x4_add(v_rad, rx));

                let ly = f32x4_add(
                    f32x4_add(f32x4_mul(v_byx, cx), f32x4_mul(v_byy, cy)),
                    f32x4_mul(v_byz, cz),
                );
                let ry = f32x4_add(
                    f32x4_add(f32x4_mul(v_abyx, hx), f32x4_mul(v_abyy, hy)),
                    f32x4_mul(v_abyz, hz),
                );
                let ok_y = f32x4_le(f32x4_abs(f32x4_sub(ly, v_cly)), f32x4_add(v_rad, ry));

                let lz = f32x4_add(
                    f32x4_add(f32x4_mul(v_bzx, cx), f32x4_mul(v_bzy, cy)),
                    f32x4_mul(v_bzz, cz),
                );
                let rz = f32x4_add(
                    f32x4_add(f32x4_mul(v_abzx, hx), f32x4_mul(v_abzy, hy)),
                    f32x4_mul(v_abzz, hz),
                );
                let ok_z0 = f32x4_ge(f32x4_add(lz, rz), v_minz);
                let ok_z1 = f32x4_le(f32x4_sub(lz, rz), v_maxz);

                let hit = v128_and(v128_and(ok_x, ok_y), v128_and(ok_z0, ok_z1));
                if v128_any_true(hit) {
                    return true;
                }
                i += 4;
            }
        }
    }

    while i < n {
        if slice_overlaps_box(
            slice,
            Vec3::new(boxes.cx[i], boxes.cy[i], boxes.cz[i]),
            Vec3::new(boxes.hx[i], boxes.hy[i], boxes.hz[i]),
        ) {
            return true;
        }
        i += 1;
    }
    false
}
