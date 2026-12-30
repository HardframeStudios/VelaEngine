//! Stage 1 — Closed-form cascaded shadow maps, dyadic circumsphere fitting,
//! texel-grid origin snapping, and 4-wide SIMD shared-basis light-box culling.

use crate::CameraSliceInput;
use glam::{Mat3, Mat4, Vec3, Vec4};

pub const MAX_CASCADES: usize = 4;

/// Dyadic 1/64 m stability quantum: exact in IEEE-754 binary floating point.
pub const RADIUS_QUANTUM_INV: f32 = 64.0;

#[derive(Clone, Copy, Debug)]
pub struct CascadeConfig {
    pub cascade_count: usize,
    pub max_distance: f32,
    /// Per-cascade geometric expansion ratio (>= 1.0; 1.0 = linear, 4.0 = 4x per slice).
    pub distribution_ratio: f32,
    /// Fraction on each side of an inner split (one side at the range limit).
    pub transition_fraction: f32,
    pub shadow_size: u32,
    /// Extension toward the sun behind the slice sphere so tall off-slice geometry casts shadows.
    pub caster_back_distance: f32,
    /// Distance-scaled tangential normal offset factor (meters per meter of frustum width).
    pub normal_bias: f32,
    /// Minimum tangential offset expressed in cascade shadow texels.
    pub texel_normal_bias: f32,
    /// Receiver depth bias expressed in shadow texels (converted per-cascade to NDC).
    pub receiver_depth_bias: f32,
    /// Maximum PCSS search/filter radius in near-layer texels. Zero selects hard
    /// (bilinear comparison) shadows. Actual width follows sun size and blocker distance.
    pub pcf_radius_texels: f32,
    /// Minimum caster world extent (in cascade texels) required in far cascades (`c >= 2`).
    pub min_far_caster_texels: f32,
    /// Restrict transient raster and casters to the swept view slice.
    pub receiver_culling: bool,
    /// Share of a penumbra's radius that the level of detail of a transient
    /// caster may err by, measured where its shadow can first land: the sun's
    /// disk blurs anything finer. Needs `receiver_culling`. Zero keeps the
    /// texel-derived detail of the layer for every caster.
    pub penumbra_lod: f32,
    /// Render-layer bitmask of meshes allowed to cast sun shadows (default `u32::MAX`).
    pub shadow_layers: u32,
    /// Frames without sun shadows after which their maps are freed. They are made in the first
    /// frame that draws them, so a sun that only blinks should not lose them. Disabling
    /// [`crate::STAGE_CSM`] frees them at once.
    pub keep_frames: u32,
    /// Multiplier on each cascade's shadow LOD error budget (`1.0` = default texel grid;
    /// `> 1.0` selects coarser LODs in shadow passes while keeping main-view detail untouched).
    pub lod_scale: f32,
    /// Multiplier on the main view's LOD cross-fade width applied to shadow passes (`1.0` = match
    /// view fade; `0.0` = single-LOD pure depth-only shadow draws with zero `discard` cross-fade).
    pub lod_fade_scale: f32,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            cascade_count: MAX_CASCADES,
            max_distance: 520.0,
            distribution_ratio: 4.0,
            transition_fraction: 0.10,
            shadow_size: 2048,
            caster_back_distance: 360.0,
            normal_bias: 0.0032,
            texel_normal_bias: 1.35,
            receiver_depth_bias: 1.5,
            pcf_radius_texels: 256.0,
            min_far_caster_texels: 0.5,
            receiver_culling: true,
            penumbra_lod: 0.25,
            shadow_layers: u32::MAX,
            keep_frames: 300,
            lod_scale: 1.0,
            lod_fade_scale: 1.0,
        }
    }
}

impl CascadeConfig {
    /// Limit even very wide light sources to an eighth of the layer width.
    /// Both the receiver sweep and shader use this exact upper bound.
    pub fn filter_radius(&self) -> f32 {
        self.pcf_radius_texels
            .clamp(0., self.shadow_size as f32 / 8.)
    }
}

/// Shadow LOD error threshold in cascade texels.
#[inline]
pub fn cascade_lod_texels(cascade_idx: usize) -> f32 {
    1.5 + 0.5 * (cascade_idx as f32)
}

/// One fitted, texel-snapped directional shadow cascade slice.
#[derive(Clone, Copy, Debug)]
pub struct CascadeSlice {
    pub view_projection: Mat4,
    pub planes: [Vec4; 6],
    pub basis: Mat3,
    pub snapped_center: Vec3,
    pub center_ls: Vec3,
    pub radius: f32,
    pub texel_size: f32,
    pub split_near: f32,
    pub split_far: f32,
    pub raw_far: f32,
    pub fade_plane: f32,
    pub fade_length: f32,
    pub min_z_ls: f32,
    pub max_z_ls: f32,
}

impl CascadeSlice {
    /// World-space error allowed by this layer's actual (possibly cached and
    /// padded) texel grid. Shared by discrete casters and GPU DAG traversal.
    #[inline]
    pub fn lod_error(&self, index: usize) -> f32 {
        self.lod_error_scaled(index, 1.0)
    }

    /// World-space error scaled by [`CascadeConfig::lod_scale`].
    #[inline]
    pub fn lod_error_scaled(&self, index: usize, lod_scale: f32) -> f32 {
        (self.texel_size * cascade_lod_texels(index) * lod_scale.max(0.01)).max(1e-4)
    }

    /// Light-grid origin modulo the coverage tile. Raster Y points down.
    pub fn texel_origin(&self) -> [u32; 4] {
        let grid = self.center_ls / self.texel_size;
        [
            grid.x.round().rem_euclid(256.) as u32,
            (-grid.y).round().rem_euclid(256.) as u32,
            0,
            0,
        ]
    }
}

impl Default for CascadeSlice {
    fn default() -> Self {
        Self {
            view_projection: Mat4::IDENTITY,
            planes: [Vec4::ZERO; 6],
            basis: Mat3::IDENTITY,
            snapped_center: Vec3::ZERO,
            center_ls: Vec3::ZERO,
            radius: 1.0,
            texel_size: 1.0 / 1024.0,
            split_near: 0.1,
            split_far: 10.0,
            raw_far: 10.0,
            fade_plane: 10.0,
            fade_length: 0.0,
            min_z_ls: -1.0,
            max_z_ls: 1.0,
        }
    }
}

/// Complete cascade set for one frame, including packed SIMD light-space culling bounds.
#[derive(Clone, Copy, Debug)]
pub struct CascadeSet {
    pub count: usize,
    /// Pinned static pages (combined layers when caching is disabled). Each
    /// static hit keeps the basis with which that particular page was drawn.
    pub slices: [CascadeSlice; MAX_CASCADES],
    /// Live unpadded fit for transient casters. Never overwritten by the cache.
    pub movable_slices: [CascadeSlice; MAX_CASCADES],
    /// Live basis and SIMD bounds describe movable_slices, not pinned pages.
    pub basis: Mat3,
    pub simd: CascadeBoundsSimd,
}

impl CascadeSet {
    /// A single world-space cap avoids a step at the split even if the light
    /// is wide enough that the physical search would saturate the budget.
    pub fn filter_radius_world(&self, cfg: &CascadeConfig) -> f32 {
        cfg.filter_radius() * self.movable_slices[0].texel_size
    }
}

/// Closed-form O(1) geometric split cumulative fraction in `[0, 1]`.
///
/// Exact match to geometric cascade weighting `sum_{j < i} r^j / sum_{j < n} r^j`
/// without any iteration loop.
#[inline]
pub fn geometric_split_fraction(ratio: f32, index: usize, count: usize) -> f32 {
    if index == 0 || count == 0 {
        return 0.0;
    }
    if index >= count {
        return 1.0;
    }
    let r = ratio.max(1.0);
    if (r - 1.0).abs() <= 1e-4 {
        return index as f32 / count as f32;
    }
    let num = r.powi(index as i32) - 1.0;
    let den = r.powi(count as i32) - 1.0;
    if den > 0.0 {
        (num / den).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// View-space positive depth of cascade boundary `split_index` in `0..=count`.
#[inline]
pub fn cascade_split_depth(
    near: f32,
    max_distance: f32,
    ratio: f32,
    split_index: usize,
    count: usize,
) -> f32 {
    let span = (max_distance - near).max(0.0);
    near + geometric_split_fraction(ratio, split_index, count) * span
}

/// Closed-form minimal bounding sphere for a camera frustum depth slice `[z0, z1]`.
///
/// Computes the exact axial circumcenter `cz = 0.5 * (z0 + z1) * (1 + tx^2 + ty^2)`
/// clamped to `[z0, z1]`, producing a rotationally invariant radius in O(1) with no
/// 8-corner iteration. Quantizes radius on a dyadic `1/64 m` grid to eliminate
/// floating-point scale jitter across camera rotations.
pub fn fit_slice_bounding_sphere(
    cam: &CameraSliceInput,
    split_near: f32,
    split_far: f32,
) -> (Vec3, f32) {
    let z0 = split_near.max(0.001);
    let z1 = split_far.max(z0 + 1e-4);
    let px = cam.projection.x_axis.x.abs().max(1e-6);
    let py = cam.projection.y_axis.y.abs().max(1e-6);
    let (cz, raw_radius) = if cam.orthographic {
        let half_w = 1.0 / px;
        let half_h = 1.0 / py;
        let half_d = 0.5 * (z1 - z0);
        (
            0.5 * (z0 + z1),
            (half_w * half_w + half_h * half_h + half_d * half_d).sqrt(),
        )
    } else {
        let tx = 1.0 / px;
        let ty = 1.0 / py;
        let k = tx * tx + ty * ty;
        let cz = (0.5 * (z0 + z1) * (1.0 + k)).clamp(z0, z1);
        let far_d2 = (z1 - cz) * (z1 - cz) + k * z1 * z1;
        let near_d2 = (cz - z0) * (cz - z0) + k * z0 * z0;
        (cz, far_d2.max(near_d2).sqrt())
    };
    let quantized = ((raw_radius * RADIUS_QUANTUM_INV).ceil() / RADIUS_QUANTUM_INV).max(0.25);
    (cam.eye + cam.forward * cz, quantized)
}

/// Deterministic right-handed orthonormal light basis `(right, up, to_sun)`.
#[inline]
pub fn light_basis(sun_direction: Vec3) -> Mat3 {
    let sun = sun_direction.try_normalize().unwrap_or(Vec3::Y);
    let up_ref = if sun.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
    let right = up_ref.cross(sun).normalize();
    let up = sun.cross(right).normalize();
    Mat3::from_cols(right, up, sun)
}

/// Snap a cascade sphere center in light space to integer multiples of `snap_texels`
/// texels to eliminate edge swimming during camera motion.
#[inline]
pub fn snap_cascade_to_texel_grid(
    basis: Mat3,
    world_center: Vec3,
    radius: f32,
    shadow_size: u32,
    snap_texels: u32,
) -> (Vec3, Vec3, f32) {
    let texel_size = (2.0 * radius) / shadow_size.max(1) as f32;
    let step_xy = texel_size * snap_texels.max(1) as f32;
    let step_z = (texel_size * 16.0).max(0.25);
    let ls = basis.as_dmat3().transpose() * world_center.as_dvec3();
    let snap = |value: f64, step: f32| ((value / f64::from(step)).round() * f64::from(step)) as f32;
    let snapped_ls = Vec3::new(snap(ls.x, step_xy), snap(ls.y, step_xy), snap(ls.z, step_z));
    (basis * snapped_ls, snapped_ls, texel_size)
}

/// Parameters for building a single texel-snapped orthographic Reverse-Z cascade matrix.
#[derive(Clone, Copy, Debug)]
pub struct SliceBuildParams {
    pub basis: Mat3,
    pub world_center: Vec3,
    pub radius: f32,
    pub shadow_size: u32,
    pub snap_texels: u32,
    pub caster_back_distance: f32,
}

/// Build a texel-snapped Reverse-Z orthographic cascade slice.
pub fn build_snapped_slice(
    params: SliceBuildParams,
    split_near: f32,
    split_far: f32,
    raw_far: f32,
    fade_plane: f32,
    fade_length: f32,
) -> CascadeSlice {
    let radius = ((params.radius * RADIUS_QUANTUM_INV).ceil() / RADIUS_QUANTUM_INV).max(0.25);
    let (snapped_center, center_ls, texel_size) = snap_cascade_to_texel_grid(
        params.basis,
        params.world_center,
        radius,
        params.shadow_size,
        params.snap_texels,
    );
    let back = params.caster_back_distance.max(radius * 2.0);
    let step_z = (texel_size * 16.0).max(0.25);
    let min_z_ls = center_ls.z - radius - 0.5 * step_z;
    let inv_span = (2.0 * radius + back + step_z).recip();
    // Orthonormal light basis: use the transpose directly, avoiding the
    // inverse of a distant world-space eye. Form XY translations from integer
    // texel indices so even large translations advance by whole grid cells.
    let origin = (center_ls / texel_size).round() * (-2.0 / params.shadow_size.max(1) as f32);
    let clip = Mat4::from_cols(
        (params.basis.x_axis / radius).extend(origin.x),
        (params.basis.y_axis / radius).extend(origin.y),
        (params.basis.z_axis * inv_span).extend(-min_z_ls * inv_span),
        Vec4::W,
    )
    .transpose();
    let [x, y, z, w] = clip.transpose().to_cols_array_2d().map(Vec4::from);
    let planes = [w + x, w - x, w + y, w - y, z, w - z];
    CascadeSlice {
        view_projection: clip,
        planes,
        basis: params.basis,
        snapped_center,
        center_ls,
        radius,
        texel_size,
        split_near,
        split_far,
        raw_far,
        fade_plane,
        fade_length,
        min_z_ls,
        max_z_ls: center_ls.z + radius + back + 0.5 * step_z,
    }
}

/// Build all active directional cascades for a camera and sun direction.
///
/// GPU vertex positions are still f32. For fine near-field shadows beyond
/// roughly 250 m from the origin, use WorldPos anchors and Scene::rebase_origin
/// (e.g. 256 m cells) before view extraction, including camera and casters.
pub fn build_cascades(
    cam: &CameraSliceInput,
    sun_direction: Vec3,
    cfg: &CascadeConfig,
) -> CascadeSet {
    let count = cfg.cascade_count.clamp(1, MAX_CASCADES);
    let basis = light_basis(sun_direction);
    let max_dist = cfg.max_distance.min(cam.far).max(cam.near + 0.5);
    let transition = cfg.transition_fraction.clamp(0.0, 0.45);
    let mut slices = [CascadeSlice::default(); MAX_CASCADES];

    // Fit both light volumes over the entire blend, not just the portion
    // beyond the nominal split. Keep widths based on unextended slices.
    let mut raw_near = cam.near;
    let mut split_near = cam.near;
    for (i, slot) in slices.iter_mut().enumerate().take(count) {
        let raw_far = cascade_split_depth(cam.near, max_dist, cfg.distribution_ratio, i + 1, count);
        let fade_ext = (raw_far - raw_near) * transition;
        let fade_plane = raw_far - fade_ext;
        let split_far = if i + 1 < count {
            raw_far + fade_ext
        } else {
            raw_far
        };
        let fade_length = split_far - fade_plane;
        let (center, radius) = fit_slice_bounding_sphere(cam, split_near, split_far);
        *slot = build_snapped_slice(
            SliceBuildParams {
                basis,
                world_center: center,
                radius,
                shadow_size: cfg.shadow_size,
                snap_texels: 1,
                caster_back_distance: cfg.caster_back_distance,
            },
            split_near,
            split_far,
            raw_far,
            fade_plane,
            fade_length,
        );
        split_near = fade_plane;
        raw_near = raw_far;
    }

    let simd = CascadeBoundsSimd::from_slices(basis, &slices, count);
    CascadeSet {
        count,
        slices,
        movable_slices: slices,
        basis,
        simd,
    }
}

/// Packed 4-cascade light-space AABB intervals sharing one orthogonal light basis.
///
/// Projecting a mesh world AABB once into `basis` and testing all 4 cascades in
/// one 4-wide SIMD pass replaces 24 frustum plane dot products with 3 dot products
/// and 6 vector comparisons.
#[derive(Clone, Copy, Debug)]
pub struct CascadeBoundsSimd {
    pub row_x: Vec3,
    pub row_y: Vec3,
    pub row_z: Vec3,
    pub abs_x: Vec3,
    pub abs_y: Vec3,
    pub abs_z: Vec3,
    pub min_x: [f32; MAX_CASCADES],
    pub max_x: [f32; MAX_CASCADES],
    pub min_y: [f32; MAX_CASCADES],
    pub max_y: [f32; MAX_CASCADES],
    pub min_z: [f32; MAX_CASCADES],
    pub max_z: [f32; MAX_CASCADES],
    pub active_mask: u8,
}

impl CascadeBoundsSimd {
    pub fn from_slices(basis: Mat3, slices: &[CascadeSlice; MAX_CASCADES], count: usize) -> Self {
        let count = count.min(MAX_CASCADES);
        let mut min_x = [f32::INFINITY; MAX_CASCADES];
        let mut max_x = [f32::NEG_INFINITY; MAX_CASCADES];
        let mut min_y = [f32::INFINITY; MAX_CASCADES];
        let mut max_y = [f32::NEG_INFINITY; MAX_CASCADES];
        let mut min_z = [f32::INFINITY; MAX_CASCADES];
        let mut max_z = [f32::NEG_INFINITY; MAX_CASCADES];
        for i in 0..count {
            let s = &slices[i];
            min_x[i] = s.center_ls.x - s.radius;
            max_x[i] = s.center_ls.x + s.radius;
            min_y[i] = s.center_ls.y - s.radius;
            max_y[i] = s.center_ls.y + s.radius;
            min_z[i] = s.min_z_ls;
            max_z[i] = s.max_z_ls;
        }
        let row_x = basis.x_axis;
        let row_y = basis.y_axis;
        let row_z = basis.z_axis;
        Self {
            row_x,
            row_y,
            row_z,
            abs_x: row_x.abs(),
            abs_y: row_y.abs(),
            abs_z: row_z.abs(),
            min_x,
            max_x,
            min_y,
            max_y,
            min_z,
            max_z,
            active_mask: ((1u16 << count) - 1) as u8,
        }
    }

    /// Portable scalar 4-cascade light-space AABB overlap mask (`bit i` = cascade `i`).
    #[inline]
    pub fn cull_aabb_scalar(&self, center: Vec3, half_size: Vec3) -> u8 {
        let cx = self.row_x.dot(center);
        let cy = self.row_y.dot(center);
        let cz = self.row_z.dot(center);
        let ex = self.abs_x.dot(half_size);
        let ey = self.abs_y.dot(half_size);
        let ez = self.abs_z.dot(half_size);
        let lo_x = cx - ex;
        let hi_x = cx + ex;
        let lo_y = cy - ey;
        let hi_y = cy + ey;
        let lo_z = cz - ez;
        let hi_z = cz + ez;
        let mut mask = 0u8;
        for i in 0..MAX_CASCADES {
            let hit = hi_x >= self.min_x[i]
                && lo_x <= self.max_x[i]
                && hi_y >= self.min_y[i]
                && lo_y <= self.max_y[i]
                && hi_z >= self.min_z[i]
                && lo_z <= self.max_z[i];
            mask |= (u8::from(hit)) << i;
        }
        mask & self.active_mask
    }

    /// SIMD-accelerated 4-cascade light-space AABB overlap mask (NEON, SSE2, WASM simd128, scalar).
    #[inline]
    pub fn cull_aabb_mask(&self, center: Vec3, half_size: Vec3) -> u8 {
        #[cfg(target_arch = "aarch64")]
        {
            self.cull_aabb_neon(center, half_size)
        }
        #[cfg(target_arch = "x86_64")]
        {
            self.cull_aabb_sse2(center, half_size)
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            self.cull_aabb_wasm128(center, half_size)
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            self.cull_aabb_scalar(center, half_size)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub fn cull_aabb_sse2(&self, center: Vec3, half_size: Vec3) -> u8 {
        use core::arch::x86_64::{
            _mm_and_ps, _mm_cmpge_ps, _mm_cmple_ps, _mm_loadu_ps, _mm_movemask_ps, _mm_set1_ps,
        };
        let cx = self.row_x.dot(center);
        let cy = self.row_y.dot(center);
        let cz = self.row_z.dot(center);
        let ex = self.abs_x.dot(half_size);
        let ey = self.abs_y.dot(half_size);
        let ez = self.abs_z.dot(half_size);
        // SAFETY: SSE2 is mandatory on x86_64; every `min_*`/`max_*` array holds 4 `f32` values.
        unsafe {
            let ok_x = _mm_and_ps(
                _mm_cmpge_ps(_mm_set1_ps(cx + ex), _mm_loadu_ps(self.min_x.as_ptr())),
                _mm_cmple_ps(_mm_set1_ps(cx - ex), _mm_loadu_ps(self.max_x.as_ptr())),
            );
            let ok_y = _mm_and_ps(
                _mm_cmpge_ps(_mm_set1_ps(cy + ey), _mm_loadu_ps(self.min_y.as_ptr())),
                _mm_cmple_ps(_mm_set1_ps(cy - ey), _mm_loadu_ps(self.max_y.as_ptr())),
            );
            let ok_z = _mm_and_ps(
                _mm_cmpge_ps(_mm_set1_ps(cz + ez), _mm_loadu_ps(self.min_z.as_ptr())),
                _mm_cmple_ps(_mm_set1_ps(cz - ez), _mm_loadu_ps(self.max_z.as_ptr())),
            );
            let ok = _mm_and_ps(_mm_and_ps(ok_x, ok_y), ok_z);
            (_mm_movemask_ps(ok) as u8) & self.active_mask
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[inline]
    pub fn cull_aabb_wasm128(&self, center: Vec3, half_size: Vec3) -> u8 {
        use core::arch::wasm32::{
            f32x4_ge, f32x4_le, f32x4_splat, i32x4_bitmask, v128_and, v128_load,
        };
        let cx = self.row_x.dot(center);
        let cy = self.row_y.dot(center);
        let cz = self.row_z.dot(center);
        let ex = self.abs_x.dot(half_size);
        let ey = self.abs_y.dot(half_size);
        let ez = self.abs_z.dot(half_size);
        // SAFETY: compiled with wasm32 `simd128`; every `min_*`/`max_*` array holds 4 `f32` values.
        unsafe {
            let ok_x = v128_and(
                f32x4_ge(f32x4_splat(cx + ex), v128_load(self.min_x.as_ptr().cast())),
                f32x4_le(f32x4_splat(cx - ex), v128_load(self.max_x.as_ptr().cast())),
            );
            let ok_y = v128_and(
                f32x4_ge(f32x4_splat(cy + ey), v128_load(self.min_y.as_ptr().cast())),
                f32x4_le(f32x4_splat(cy - ey), v128_load(self.max_y.as_ptr().cast())),
            );
            let ok_z = v128_and(
                f32x4_ge(f32x4_splat(cz + ez), v128_load(self.min_z.as_ptr().cast())),
                f32x4_le(f32x4_splat(cz - ez), v128_load(self.max_z.as_ptr().cast())),
            );
            let ok = v128_and(v128_and(ok_x, ok_y), ok_z);
            (i32x4_bitmask(ok) as u8) & self.active_mask
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub fn cull_aabb_neon(&self, center: Vec3, half_size: Vec3) -> u8 {
        use std::arch::aarch64::{
            vaddvq_u32, vandq_u32, vcgeq_f32, vcleq_f32, vdupq_n_f32, vld1q_f32, vld1q_u32,
        };
        let cx = self.row_x.dot(center);
        let cy = self.row_y.dot(center);
        let cz = self.row_z.dot(center);
        let ex = self.abs_x.dot(half_size);
        let ey = self.abs_y.dot(half_size);
        let ez = self.abs_z.dot(half_size);
        const BITS: [u32; 4] = [1, 2, 4, 8];
        // SAFETY: NEON is mandatory on all aarch64 targets, and every array passed
        // to `vld1q_f32` / `vld1q_u32` has exact length 4 (16 bytes) and valid alignment.
        unsafe {
            let hx = vdupq_n_f32(cx + ex);
            let lx = vdupq_n_f32(cx - ex);
            let hy = vdupq_n_f32(cy + ey);
            let ly = vdupq_n_f32(cy - ey);
            let hz = vdupq_n_f32(cz + ez);
            let lz = vdupq_n_f32(cz - ez);

            let ok_x = vandq_u32(
                vcgeq_f32(hx, vld1q_f32(self.min_x.as_ptr())),
                vcleq_f32(lx, vld1q_f32(self.max_x.as_ptr())),
            );
            let ok_y = vandq_u32(
                vcgeq_f32(hy, vld1q_f32(self.min_y.as_ptr())),
                vcleq_f32(ly, vld1q_f32(self.max_y.as_ptr())),
            );
            let ok_z = vandq_u32(
                vcgeq_f32(hz, vld1q_f32(self.min_z.as_ptr())),
                vcleq_f32(lz, vld1q_f32(self.max_z.as_ptr())),
            );
            let ok = vandq_u32(vandq_u32(ok_x, ok_y), ok_z);
            let bits = vandq_u32(ok, vld1q_u32(BITS.as_ptr()));
            (vaddvq_u32(bits) as u8) & self.active_mask
        }
    }
}
