//! SIMD and scalar participating-media batches: dual-layer height fog and analytic local
//! fog volumes.

use super::{eval_phase_simd_x4, fast_erf_x4, fast_exp_x4, phi1_neg_x4};
use crate::volumetric::{
    FogFalloffCurve, FogSettings, LocalFogShape, LocalFogVolume, PrecomputedPhase, SQRT_PI_OVER_2,
    phi1_neg_scalar, quadratic_integral,
};
use glam::{Affine3A, Vec3};

/// The longest sky ray. The optical depth of any fog is still finite here, unlike at `f32::MAX`.
pub const MAX_SKY_DISTANCE: f32 = 1e9;

impl FogSettings {
    /// [`Self::sky_max_distance`] as the renderers use it: at least 1, and finite.
    pub fn sky_distance(&self) -> f32 {
        if self.sky_max_distance > 1.0 {
            self.sky_max_distance.min(MAX_SKY_DISTANCE)
        } else {
            1.0
        }
    }
}

/// Precomputed per-frame CPU context for SIMD & scalar dual-layer height fog batching.
#[derive(Clone, Copy, Debug)]
pub struct SimdHeightFogCtx {
    pub settings: FogSettings,
    pub phase: PrecomputedPhase,
    pub eye_y: f32,
    pub collapsed: [f32; 2],
    pub sun_dir: Vec3,
    pub sun_radiance: Vec3,
    pub sky_color: Vec3,
    pub ground_color: Vec3,
    pub max_observer_y: f32,
    /// End of the direct-light segment already integrated by the god-ray pass.
    pub shaft_end: f32,
    /// Radial start distance for single rays. For a view, use `HeightFogPaths::exclude`.
    pub exclude_distance: f32,
}

impl SimdHeightFogCtx {
    pub fn new(
        settings: FogSettings,
        eye_y: f32,
        sun_dir: Vec3,
        sun_radiance: Vec3,
        sky_color: Vec3,
        exclude_distance: f32,
    ) -> Self {
        let (collapsed, max_observer_y) = settings.collapsed_origin_densities(eye_y);
        Self {
            settings,
            phase: PrecomputedPhase::from_model(settings.phase),
            eye_y,
            collapsed,
            sun_dir: sun_dir.normalize_or_zero(),
            sun_radiance,
            sky_color,
            ground_color: sky_color,
            max_observer_y,
            shaft_end: 0.0,
            exclude_distance: exclude_distance.max(0.0),
        }
    }
}

/// SoA ray packet for SIMD volumetric/fog batch evaluation.
pub struct SimdRayPacket<'a> {
    pub dir_x: &'a [f32],
    pub dir_y: &'a [f32],
    pub dir_z: &'a [f32],
    pub dist: &'a [f32],
}

/// Optional per-ray information for camera rendering. Empty slices use the context defaults.
#[derive(Default)]
pub struct HeightFogPaths<'a> {
    pub origins: &'a [Vec3],
    /// Radial distance of the last froxel edge: `max_view_depth / dot(ray, forward)`.
    pub exclude: &'a [f32],
    pub visibility: Option<&'a (dyn Fn(Vec3) -> f32 + Sync)>,
    /// Integrated direct source on [start, shaft_end], already attenuated along that segment.
    pub shafts: &'a [Vec3],
}

/// Scalar reference implementation of dual-layer height fog + Mie phase + sky dissolve.
pub fn eval_height_fog_batch_scalar(
    ctx: &SimdHeightFogCtx,
    rays: &SimdRayPacket<'_>,
    out_inscatter: &mut [[f32; 3]],
    out_transmittance: &mut [f32],
) {
    eval_height_fog_paths::<false>(
        ctx,
        rays,
        &HeightFogPaths::default(),
        out_inscatter,
        out_transmittance,
    );
}

/// Explicit four-wide SIMD height fog and phase kernels.
pub fn eval_height_fog_batch_simd(
    ctx: &SimdHeightFogCtx,
    rays: &SimdRayPacket<'_>,
    out_inscatter: &mut [[f32; 3]],
    out_transmittance: &mut [f32],
) {
    eval_height_fog_paths::<true>(
        ctx,
        rays,
        &HeightFogPaths::default(),
        out_inscatter,
        out_transmittance,
    );
}

#[inline]
pub fn height_exp<const SIMD: bool>(v: [f32; 4]) -> [f32; 4] {
    if SIMD {
        fast_exp_x4(v)
    } else {
        v.map(f32::exp)
    }
}

#[inline]
pub fn height_phi<const SIMD: bool>(v: [f32; 4]) -> [f32; 4] {
    if SIMD {
        phi1_neg_x4(v)
    } else {
        v.map(phi1_neg_scalar)
    }
}

/// Optical depths for four finite segments. Choose the denser endpoint so that
/// `phi1` only sees nonnegative inputs (including on long descending rays).
#[inline]
pub fn height_depth_x4<const SIMD: bool>(
    fog: &FogSettings,
    eye: [f32; 4],
    dy: [f32; 4],
    a: [f32; 4],
    b: [f32; 4],
) -> [f32; 4] {
    if !SIMD {
        return std::array::from_fn(|i| super::height_tau(fog, eye[i], dy[i], a[i], b[i]));
    }
    let dt: [f32; 4] = std::array::from_fn(|i| (b[i] - a[i]).max(0.0));
    let low: [f32; 4] =
        std::array::from_fn(|i| eye[i] + dy[i] * if dy[i] < 0.0 { b[i] } else { a[i] });
    let mut tau = [0.0; 4];
    for layer in &fog.layers {
        if layer.density > 0.0 {
            let f = layer.falloff.max(0.0);
            let e = fast_exp_x4(low.map(|y| (-f * (y - layer.height)).clamp(-85.0, 40.0)));
            let phi = phi1_neg_x4(std::array::from_fn(|i| f * dy[i].abs() * dt[i]));
            for i in 0..4 {
                tau[i] += layer.density * e[i] * dt[i] * phi[i];
            }
        }
    }
    tau
}

/// The analytic tail adds sunlight only after any shaft segment. Global ambient
/// and extinction cover the entire non-froxel interval exactly once.
pub fn eval_height_fog_paths<const SIMD: bool>(
    ctx: &SimdHeightFogCtx,
    rays: &SimdRayPacket<'_>,
    paths: &HeightFogPaths<'_>,
    out_inscatter: &mut [[f32; 3]],
    out_transmittance: &mut [f32],
) {
    let n = rays
        .dist
        .len()
        .min(rays.dir_x.len())
        .min(rays.dir_y.len())
        .min(rays.dir_z.len())
        .min(out_inscatter.len())
        .min(out_transmittance.len());
    #[cfg(target_arch = "aarch64")]
    if SIMD {
        // SAFETY: NEON is mandatory on all aarch64 targets.
        unsafe {
            super::neon_height::eval_height_fog_paths_neon(
                ctx,
                rays,
                paths,
                out_inscatter,
                out_transmittance,
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if SIMD && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA were detected at runtime above.
        unsafe {
            super::x86_height::eval_height_fog_paths_avx2(
                ctx,
                rays,
                paths,
                out_inscatter,
                out_transmittance,
            );
        }
        return;
    }
    let s = &ctx.settings;
    let min_t = 1.0 - s.max_opacity.clamp(0.0, 1.0);
    let default_origin = Vec3::Y * ctx.eye_y;
    for base in (0..n).step_by(4) {
        let ids: [usize; 4] = std::array::from_fn(|j| (base + j).min(n - 1));
        let origins = ids.map(|i| paths.origins.get(i).copied().unwrap_or(default_origin));
        let eye = origins.map(|o| o.y.min(ctx.max_observer_y));
        let dir = ids.map(|i| Vec3::new(rays.dir_x[i], rays.dir_y[i], rays.dir_z[i]));
        let dy = dir.map(|d| d.y);
        let end = ids.map(|i| rays.dist[i]);
        let start = ids.map(|i| {
            paths
                .exclude
                .get(i)
                .copied()
                .unwrap_or(ctx.exclude_distance)
                .max(s.start_distance)
                .max(0.0)
        });
        let active: [bool; 4] = std::array::from_fn(|j| {
            end[j] > start[j]
                && (s.cutoff_distance <= 0.0
                    || s.curve == FogFalloffCurve::Linear
                    || end[j] <= s.cutoff_distance)
        });
        let lanes = (n - base).min(4);
        out_inscatter[base..base + lanes].fill([0.0; 3]);
        out_transmittance[base..base + lanes].fill(1.0);
        if !active.iter().any(|&a| a) {
            continue;
        }
        let tau = height_depth_x4::<SIMD>(s, eye, dy, start, end);
        let physical_t = height_exp::<SIMD>(tau.map(|t| -t));
        let raw_t = match s.curve {
            FogFalloffCurve::Exponential => physical_t,
            #[cfg(feature = "aerial-perspective")]
            FogFalloffCurve::Aerial => physical_t.map(|t| min_t + (1.0 - min_t) * t),
            FogFalloffCurve::Gaussian => height_exp::<SIMD>(tau.map(|t| -t * t)),
            FogFalloffCurve::Linear => std::array::from_fn(|j| {
                1.0 - ((end[j] - start[j]) / (s.cutoff_distance - start[j]).max(1.0))
                    .clamp(0.0, 1.0)
            }),
        };
        let lit_start = start.map(|a| a.max(ctx.shaft_end).max(s.sun_inscatter_start));
        let mut direct = [0.0; 4];
        if s.sun_inscatter_intensity > 0.0 && (0..4).any(|j| active[j] && lit_start[j] < end[j]) {
            let (prior, lit) = if lit_start == start {
                ([0.0; 4], tau)
            } else {
                (
                    height_depth_x4::<SIMD>(s, eye, dy, start, lit_start),
                    height_depth_x4::<SIMD>(s, eye, dy, lit_start, end),
                )
            };
            let pos: [Vec3; 4] =
                std::array::from_fn(|j| origins[j] + dir[j] * (0.5 * (lit_start[j] + end[j])));
            let mut sun_tau = prior;
            for layer in &s.layers {
                if layer.density <= 0.0 {
                    continue;
                }
                let f = layer.falloff.max(0.0);
                let exp =
                    height_exp::<SIMD>(pos.map(|p| (-f * (p.y - layer.height)).clamp(-85.0, 40.0)));
                for j in 0..4 {
                    sun_tau[j] += super::sun_path_tau(layer.density * exp[j], f, ctx.sun_dir.y);
                }
            }
            let beam = height_exp::<SIMD>(sun_tau.map(|t| -t));
            let phi = height_phi::<SIMD>(lit);
            let mu = dir.map(|d| d.dot(ctx.sun_dir));
            let phase = if SIMD {
                eval_phase_simd_x4(&ctx.phase, mu)
            } else {
                mu.map(|m| ctx.phase.evaluate_scalar(m))
            };
            for j in 0..lanes {
                if active[j] && lit_start[j] < end[j] && beam[j] > 0.0 {
                    let vis = paths
                        .visibility
                        .map_or(1.0, |sample| sample(pos[j]).clamp(0.0, 1.0));
                    direct[j] =
                        s.sun_inscatter_intensity * phase[j] * (lit[j] * phi[j]) * vis * beam[j];
                }
            }
        }
        for j in 0..lanes {
            if !active[j] {
                continue;
            }
            let idx = base + j;
            let trans = raw_t[j].max(min_t).clamp(0.0, 1.0);
            let opacity = 1.0 - trans;
            let dissolve = opacity * opacity * s.sky_dissolve.clamp(0.0, 1.0);
            let horizon = ctx
                .ground_color
                .lerp(ctx.sky_color, (dy[j] * 0.5 + 0.5).clamp(0.0, 1.0));
            let ambient = s.inscatter_color.lerp(horizon, dissolve);
            let shafts = paths.shafts.get(idx).copied().unwrap_or(Vec3::ZERO);
            let scale = opacity / (1.0 - physical_t[j]).max(1e-7);
            out_inscatter[idx] =
                (ambient * opacity + (shafts + ctx.sun_radiance * direct[j]) * scale).to_array();
            out_transmittance[idx] = trans;
        }
    }
}

/// 4-ray SIMD input bundle for [`eval_local_fog_x4_simd`].
#[derive(Clone, Copy, Debug)]
pub struct LocalFogRayQuad {
    pub origin: Vec3,
    pub dir_x: [f32; 4],
    pub dir_y: [f32; 4],
    pub dir_z: [f32; 4],
    pub max_t: [f32; 4],
}

/// 4-ray SIMD closed-form optical depth evaluation for a single [`LocalFogVolume`]
/// (zero raymarching; uses `fast_erf_x4` for Gaussian spheres and `phi1_neg_x4` for height/OBB).
pub fn eval_local_fog_x4_simd(
    vol: &LocalFogVolume,
    inv_world: &Affine3A,
    _uniform_scale: f32,
    rays: &LocalFogRayQuad,
) -> [f32; 4] {
    eval_local_fog_clipped_x4(vol, inv_world, rays, [0.0; 4])
}

/// Exclude the already-voxelised interval independently for each ray in a packet.
pub fn eval_local_fog_clipped_x4(
    vol: &LocalFogVolume,
    inv_world: &Affine3A,
    rays: &LocalFogRayQuad,
    min_t: [f32; 4],
) -> [f32; 4] {
    eval_local_fog_segment_x4(vol, inv_world, rays, [rays.origin; 4], min_t).0
}

/// Return both optical depths and the midpoints of the actual clipped intersections.
pub fn eval_local_fog_segment_x4(
    vol: &LocalFogVolume,
    inv_world: &Affine3A,
    rays: &LocalFogRayQuad,
    origins: [Vec3; 4],
    min_t: [f32; 4],
) -> ([f32; 4], [f32; 4]) {
    let origins = origins.map(|o| inv_world.transform_point3(o));
    let mut midpoint = [0.0; 4];
    let mut scale = [0.0; 4];
    let m = inv_world.matrix3;
    let mut d_u = [Vec3::ZERO; 4];
    let mut t_start_u = [0.0f32; 4];
    let mut t_end_u = [0.0f32; 4];
    let mut active = [false; 4];

    for k in 0..4 {
        let raw = m * Vec3::new(rays.dir_x[k], rays.dir_y[k], rays.dir_z[k]);
        let len_sq = raw.length_squared();
        let start = min_t[k].max(vol.start_distance).max(0.0);
        if origins[k].is_finite() && len_sq.is_finite() && len_sq > 1e-14 && rays.max_t[k] > start {
            let len = len_sq.sqrt();
            d_u[k] = raw / len;
            scale[k] = len.recip();
            t_start_u[k] = start * len;
            t_end_u[k] = rays.max_t[k] * len;
            active[k] = true;
        }
    }

    let depth = match vol.shape {
        LocalFogShape::SphereGaussian => {
            let inv_sigma = 3.0f32;
            let sigma_g = 1.0 / 3.0;
            let mut a0 = [0.0f32; 4];
            let mut a1 = [0.0f32; 4];
            let mut d_perp_exp_arg = [0.0f32; 4];
            let mut valid = [false; 4];
            for k in 0..4 {
                if !active[k] {
                    continue;
                }
                let o_u = origins[k];
                let b = d_u[k].dot(o_u);
                let d_perp_sq = (o_u - b * d_u[k]).length_squared();
                let h = 1.0 - d_perp_sq;
                if h <= 0.0 {
                    continue;
                }
                let sh = h.sqrt();
                let t0 = (-b - sh).clamp(t_start_u[k], t_end_u[k]);
                let t1 = (-b + sh).clamp(t_start_u[k], t_end_u[k]);
                if t1 <= t0 {
                    continue;
                }
                let tc = -b;
                a0[k] = (t0 - tc) * inv_sigma;
                a1[k] = (t1 - tc) * inv_sigma;
                d_perp_exp_arg[k] = -d_perp_sq * inv_sigma * inv_sigma;
                midpoint[k] = 0.5 * (t0 + t1) * scale[k];
                valid[k] = true;
            }
            let erf0 = fast_erf_x4(a0);
            let erf1 = fast_erf_x4(a1);
            let radial_exp = fast_exp_x4(d_perp_exp_arg);
            let pref = vol.radial_density.max(0.0) * SQRT_PI_OVER_2 * sigma_g;
            let mut out = [0.0f32; 4];
            for k in 0..4 {
                if valid[k] {
                    out[k] = pref * scale[k] * radial_exp[k] * (erf1[k] - erf0[k]).max(0.0);
                }
            }
            out
        }
        LocalFogShape::SphereQuadratic => {
            let mut tau_r = [0.0f32; 4];
            let mut u_h = [0.0f32; 4];
            let mut exp_h_arg = [0.0f32; 4];
            let mut dt_arr = [0.0f32; 4];
            let mut valid = [false; 4];
            let falloff = vol.height_falloff.max(0.0);
            for k in 0..4 {
                if !active[k] {
                    continue;
                }
                let o_u = origins[k];
                let b = d_u[k].dot(o_u);
                let d_perp_sq = (o_u - b * d_u[k]).length_squared();
                let h = 1.0 - d_perp_sq;
                if h <= 0.0 {
                    continue;
                }
                let sh = h.sqrt();
                let t0 = (-b - sh).clamp(t_start_u[k], t_end_u[k]);
                let t1 = (-b + sh).clamp(t_start_u[k], t_end_u[k]);
                if t1 <= t0 {
                    continue;
                }
                tau_r[k] = 0.75 * vol.radial_density.max(0.0) * quadratic_integral(h, b, t0, t1);
                dt_arr[k] = t1 - t0;
                u_h[k] = falloff * d_u[k].y * dt_arr[k];
                exp_h_arg[k] =
                    (-falloff * (o_u.y + t0 * d_u[k].y - vol.height_offset)).clamp(-80.0, 35.0);
                midpoint[k] = 0.5 * (t0 + t1) * scale[k];
                valid[k] = true;
            }
            let mut tau_h = [0.0f32; 4];
            if vol.height_density > 0.0 {
                let p1 = phi1_neg_x4(u_h);
                let exp_h = fast_exp_x4(exp_h_arg);
                for k in 0..4 {
                    if valid[k] {
                        tau_h[k] = (vol.height_density * exp_h[k] * dt_arr[k] * p1[k]).max(0.0);
                    }
                }
            }
            std::array::from_fn(|k| (tau_r[k] + tau_h[k]) * scale[k])
        }
        LocalFogShape::OrientedBox => {
            let mut u_h = [0.0f32; 4];
            let mut exp_arg = [0.0f32; 4];
            let mut dt_arr = [0.0f32; 4];
            let mut valid = [false; 4];
            let falloff = vol.height_falloff.max(0.0);
            for k in 0..4 {
                if !active[k] {
                    continue;
                }
                let o_u = origins[k];
                let o_arr = o_u.to_array();
                let mut t0 = t_start_u[k];
                let mut t1 = t_end_u[k];
                let d_arr = d_u[k].to_array();
                let mut hit = true;
                for axis in 0..3 {
                    let da = d_arr[axis];
                    let oa = o_arr[axis];
                    if da.abs() < 1e-7 {
                        if !(-1.0..=1.0).contains(&oa) {
                            hit = false;
                            break;
                        }
                    } else {
                        let inv_d = 1.0 / da;
                        let s0 = (-1.0 - oa) * inv_d;
                        let s1 = (1.0 - oa) * inv_d;
                        t0 = t0.max(s0.min(s1));
                        t1 = t1.min(s0.max(s1));
                    }
                }
                if !hit || t1 <= t0 {
                    continue;
                }
                dt_arr[k] = t1 - t0;
                u_h[k] = falloff * d_u[k].y * dt_arr[k];
                exp_arg[k] =
                    (-falloff * (o_u.y + t0 * d_u[k].y - vol.height_offset)).clamp(-80.0, 35.0);
                midpoint[k] = 0.5 * (t0 + t1) * scale[k];
                valid[k] = true;
            }
            let p1 = phi1_neg_x4(u_h);
            let exp_h = fast_exp_x4(exp_arg);
            let base_d = if vol.height_density > 0.0 {
                vol.height_density
            } else {
                vol.radial_density
            }
            .max(0.0);
            let mut out = [0.0f32; 4];
            for k in 0..4 {
                if valid[k] {
                    out[k] = (base_d * exp_h[k] * dt_arr[k] * p1[k]).max(0.0) * scale[k];
                }
            }
            out
        }
    };
    (depth, midpoint)
}
