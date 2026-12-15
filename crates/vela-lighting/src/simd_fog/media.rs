//! SIMD and scalar participating-media batches: dual-layer height fog and analytic local
//! fog volumes.

use super::{eval_phase_simd_x4, fast_erf_x4, fast_exp_x4, phi1_neg_x4};
use crate::volumetric::{
    FogFalloffCurve, FogSettings, LocalFogShape, LocalFogVolume, PrecomputedPhase, SQRT_PI_OVER_2,
    phi1_neg_scalar,
};
use glam::{Affine3A, Vec3};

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
        let (collapsed, _) = settings.collapsed_origin_densities(eye_y);
        Self {
            settings,
            phase: PrecomputedPhase::from_model(settings.phase),
            eye_y,
            collapsed,
            sun_dir: sun_dir.normalize_or_zero(),
            sun_radiance,
            sky_color,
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

/// Scalar reference implementation of dual-layer height fog + Mie phase + sky dissolve.
pub fn eval_height_fog_batch_scalar(
    ctx: &SimdHeightFogCtx,
    rays: &SimdRayPacket<'_>,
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
    let s = &ctx.settings;
    let t_start = s.start_distance.max(ctx.exclude_distance).max(0.0);
    let min_t = 1.0 - s.max_opacity.clamp(0.0, 1.0);
    let cutoff = s.cutoff_distance;
    for i in 0..n {
        let d = rays.dist[i];
        if d <= t_start || (cutoff > 0.0 && s.curve != FogFalloffCurve::Linear && d > cutoff) {
            out_inscatter[i] = [0.0; 3];
            out_transmittance[i] = 1.0;
            continue;
        }
        let dx = rays.dir_x[i];
        let dy = rays.dir_y[i];
        let dz = rays.dir_z[i];
        let dt = (d - t_start).max(0.0);
        let y_a = ctx.eye_y + t_start * dy;

        let mut tau = 0.0f32;
        for (k, layer) in s.layers.iter().enumerate() {
            if layer.density <= 0.0 {
                continue;
            }
            let sigma_a = if t_start <= 1e-5 {
                ctx.collapsed[k]
            } else {
                layer.density
                    * (-layer.falloff.max(0.0) * (y_a - layer.height))
                        .clamp(-85.0, 40.0)
                        .exp()
            };
            let u = layer.falloff.max(0.0) * dy * dt;
            tau += (sigma_a * dt * phi1_neg_scalar(u)).max(0.0);
        }

        let trans = match s.curve {
            FogFalloffCurve::Exponential => (-tau).exp(),
            FogFalloffCurve::Gaussian => (-(tau * tau)).exp(),
            FogFalloffCurve::Linear => {
                let end = cutoff.max(t_start + 1.0);
                1.0 - ((d - t_start) / (end - t_start)).clamp(0.0, 1.0)
            }
        }
        .max(min_t)
        .clamp(0.0, 1.0);

        let fog_f = 1.0 - trans;
        let mu = dx * ctx.sun_dir.x + dy * ctx.sun_dir.y + dz * ctx.sun_dir.z;
        let phase = ctx.phase.evaluate_scalar(mu);
        let sun_gate = if d > s.sun_inscatter_start {
            let sun_frac = ((d - s.sun_inscatter_start) / dt.max(1e-4)).clamp(0.0, 1.0);
            1.0 - (-(tau * sun_frac)).exp()
        } else {
            0.0
        };
        let sun_add = ctx.sun_radiance * (s.sun_inscatter_intensity * phase * sun_gate);
        let dissolve = (fog_f * fog_f * s.sky_dissolve).clamp(0.0, 1.0);
        let base_col = s.inscatter_color.lerp(ctx.sky_color, dissolve);
        let inscat = base_col * fog_f + sun_add;
        out_inscatter[i] = inscat.to_array();
        out_transmittance[i] = trans;
    }
}

/// Vectorized 4-wide SIMD dual-layer analytic height fog + Mie (`HG + Draine`) + sky dissolve.
pub fn eval_height_fog_batch_simd(
    ctx: &SimdHeightFogCtx,
    rays: &SimdRayPacket<'_>,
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
    let s = &ctx.settings;
    let t_start = s.start_distance.max(ctx.exclude_distance).max(0.0);
    let min_t = 1.0 - s.max_opacity.clamp(0.0, 1.0);
    let cutoff = s.cutoff_distance;
    let l0 = s.layers[0];
    let l1 = s.layers[1];
    let use_origin = t_start <= 1e-5;

    let mut i = 0usize;
    while i + 4 <= n {
        let d = [
            rays.dist[i],
            rays.dist[i + 1],
            rays.dist[i + 2],
            rays.dist[i + 3],
        ];
        let dx = [
            rays.dir_x[i],
            rays.dir_x[i + 1],
            rays.dir_x[i + 2],
            rays.dir_x[i + 3],
        ];
        let dy = [
            rays.dir_y[i],
            rays.dir_y[i + 1],
            rays.dir_y[i + 2],
            rays.dir_y[i + 3],
        ];
        let dz = [
            rays.dir_z[i],
            rays.dir_z[i + 1],
            rays.dir_z[i + 2],
            rays.dir_z[i + 3],
        ];

        let dt = [
            (d[0] - t_start).max(0.0),
            (d[1] - t_start).max(0.0),
            (d[2] - t_start).max(0.0),
            (d[3] - t_start).max(0.0),
        ];
        let mut tau = [0.0f32; 4];

        for (k, layer) in [l0, l1].iter().enumerate() {
            if layer.density <= 0.0 {
                continue;
            }
            let b = layer.falloff.max(0.0);
            let sigma_a = if use_origin {
                [ctx.collapsed[k]; 4]
            } else {
                let e = fast_exp_x4([
                    (-b * (ctx.eye_y + t_start * dy[0] - layer.height)).clamp(-85.0, 40.0),
                    (-b * (ctx.eye_y + t_start * dy[1] - layer.height)).clamp(-85.0, 40.0),
                    (-b * (ctx.eye_y + t_start * dy[2] - layer.height)).clamp(-85.0, 40.0),
                    (-b * (ctx.eye_y + t_start * dy[3] - layer.height)).clamp(-85.0, 40.0),
                ]);
                [
                    layer.density * e[0],
                    layer.density * e[1],
                    layer.density * e[2],
                    layer.density * e[3],
                ]
            };
            let p1 = phi1_neg_x4([
                b * dy[0] * dt[0],
                b * dy[1] * dt[1],
                b * dy[2] * dt[2],
                b * dy[3] * dt[3],
            ]);
            for lane in 0..4 {
                tau[lane] += (sigma_a[lane] * dt[lane] * p1[lane]).max(0.0);
            }
        }

        let raw_t = match s.curve {
            FogFalloffCurve::Exponential => fast_exp_x4([-tau[0], -tau[1], -tau[2], -tau[3]]),
            FogFalloffCurve::Gaussian => fast_exp_x4([
                -(tau[0] * tau[0]),
                -(tau[1] * tau[1]),
                -(tau[2] * tau[2]),
                -(tau[3] * tau[3]),
            ]),
            FogFalloffCurve::Linear => {
                let inv_span = 1.0 / (cutoff.max(t_start + 1.0) - t_start);
                [
                    1.0 - ((d[0] - t_start) * inv_span).clamp(0.0, 1.0),
                    1.0 - ((d[1] - t_start) * inv_span).clamp(0.0, 1.0),
                    1.0 - ((d[2] - t_start) * inv_span).clamp(0.0, 1.0),
                    1.0 - ((d[3] - t_start) * inv_span).clamp(0.0, 1.0),
                ]
            }
        };

        let mu = [
            dx[0] * ctx.sun_dir.x + dy[0] * ctx.sun_dir.y + dz[0] * ctx.sun_dir.z,
            dx[1] * ctx.sun_dir.x + dy[1] * ctx.sun_dir.y + dz[1] * ctx.sun_dir.z,
            dx[2] * ctx.sun_dir.x + dy[2] * ctx.sun_dir.y + dz[2] * ctx.sun_dir.z,
            dx[3] * ctx.sun_dir.x + dy[3] * ctx.sun_dir.y + dz[3] * ctx.sun_dir.z,
        ];
        let phase = eval_phase_simd_x4(&ctx.phase, mu);
        let sun_exp = fast_exp_x4([
            -(tau[0] * ((d[0] - s.sun_inscatter_start) / dt[0].max(1e-4)).clamp(0.0, 1.0)),
            -(tau[1] * ((d[1] - s.sun_inscatter_start) / dt[1].max(1e-4)).clamp(0.0, 1.0)),
            -(tau[2] * ((d[2] - s.sun_inscatter_start) / dt[2].max(1e-4)).clamp(0.0, 1.0)),
            -(tau[3] * ((d[3] - s.sun_inscatter_start) / dt[3].max(1e-4)).clamp(0.0, 1.0)),
        ]);

        for lane in 0..4 {
            let idx = i + lane;
            if d[lane] <= t_start
                || (cutoff > 0.0 && s.curve != FogFalloffCurve::Linear && d[lane] > cutoff)
            {
                out_inscatter[idx] = [0.0; 3];
                out_transmittance[idx] = 1.0;
                continue;
            }
            let trans = raw_t[lane].max(min_t).clamp(0.0, 1.0);
            let fog_f = 1.0 - trans;
            let sun_gate = if d[lane] > s.sun_inscatter_start {
                1.0 - sun_exp[lane]
            } else {
                0.0
            };
            let sun_scale = s.sun_inscatter_intensity * phase[lane] * sun_gate;
            let dissolve = (fog_f * fog_f * s.sky_dissolve).clamp(0.0, 1.0);
            let base = s.inscatter_color.lerp(ctx.sky_color, dissolve);
            out_inscatter[idx] = [
                base.x * fog_f + ctx.sun_radiance.x * sun_scale,
                base.y * fog_f + ctx.sun_radiance.y * sun_scale,
                base.z * fog_f + ctx.sun_radiance.z * sun_scale,
            ];
            out_transmittance[idx] = trans;
        }
        i += 4;
    }

    if i < n {
        let tail = SimdRayPacket {
            dir_x: &rays.dir_x[i..n],
            dir_y: &rays.dir_y[i..n],
            dir_z: &rays.dir_z[i..n],
            dist: &rays.dist[i..n],
        };
        eval_height_fog_batch_scalar(
            ctx,
            &tail,
            &mut out_inscatter[i..n],
            &mut out_transmittance[i..n],
        );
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
    uniform_scale: f32,
    rays: &LocalFogRayQuad,
) -> [f32; 4] {
    let o_u = inv_world.transform_point3(rays.origin);
    let m = inv_world.matrix3;
    let mut d_u = [Vec3::ZERO; 4];
    let mut t_start_u = [0.0f32; 4];
    let mut t_end_u = [0.0f32; 4];
    let mut active = [false; 4];

    for k in 0..4 {
        let raw = m * Vec3::new(rays.dir_x[k], rays.dir_y[k], rays.dir_z[k]);
        let len_sq = raw.length_squared();
        if len_sq > 1e-14 && rays.max_t[k] > vol.start_distance {
            let len = len_sq.sqrt();
            d_u[k] = raw / len;
            t_start_u[k] = vol.start_distance.max(0.0) * len;
            t_end_u[k] = rays.max_t[k] * len;
            active[k] = true;
        }
    }
    let scale = uniform_scale.max(1e-4);

    match vol.shape {
        LocalFogShape::SphereGaussian => {
            let inv_sigma = 3.0f32;
            let sigma_g = 1.0 / 3.0;
            let o_len2 = o_u.length_squared();
            let c = o_len2 - 1.0;
            let mut a0 = [0.0f32; 4];
            let mut a1 = [0.0f32; 4];
            let mut d_perp_exp_arg = [0.0f32; 4];
            let mut valid = [false; 4];
            for k in 0..4 {
                if !active[k] {
                    continue;
                }
                let b = d_u[k].dot(o_u);
                let h = b * b - c;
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
                let d_perp_sq = (o_len2 - tc * tc).max(0.0);
                a0[k] = (t0 - tc) * inv_sigma;
                a1[k] = (t1 - tc) * inv_sigma;
                d_perp_exp_arg[k] = -d_perp_sq * inv_sigma * inv_sigma;
                valid[k] = true;
            }
            let erf0 = fast_erf_x4(a0);
            let erf1 = fast_erf_x4(a1);
            let radial_exp = fast_exp_x4(d_perp_exp_arg);
            let pref = vol.radial_density.max(0.0) * SQRT_PI_OVER_2 * sigma_g * scale;
            let mut out = [0.0f32; 4];
            for k in 0..4 {
                if valid[k] {
                    out[k] = pref * radial_exp[k] * (erf1[k] - erf0[k]).max(0.0);
                }
            }
            out
        }
        LocalFogShape::SphereQuadratic => {
            let c = o_u.length_squared() - 1.0;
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
                let b = d_u[k].dot(o_u);
                let h = b * b - c;
                if h <= 0.0 {
                    continue;
                }
                let sh = h.sqrt();
                let t0 = (-b - sh).clamp(t_start_u[k], t_end_u[k]);
                let t1 = (-b + sh).clamp(t_start_u[k], t_end_u[k]);
                if t1 <= t0 {
                    continue;
                }
                let int_fn = |t: f32| -(c * t + b * t * t + (t * t * t) / 3.0);
                tau_r[k] =
                    (0.75 * vol.radial_density.max(0.0) * (int_fn(t1) - int_fn(t0))).max(0.0);
                dt_arr[k] = t1 - t0;
                u_h[k] = falloff * d_u[k].y * dt_arr[k];
                exp_h_arg[k] =
                    (-falloff * (o_u.y + t0 * d_u[k].y - vol.height_offset)).clamp(-80.0, 35.0);
                valid[k] = true;
            }
            let p1 = phi1_neg_x4(u_h);
            let exp_h = fast_exp_x4(exp_h_arg);
            let mut tau_h = [0.0f32; 4];
            if vol.height_density > 0.0 {
                for k in 0..4 {
                    if valid[k] {
                        tau_h[k] = (vol.height_density * exp_h[k] * dt_arr[k] * p1[k]).max(0.0);
                    }
                }
            }
            let tr = fast_exp_x4([-tau_r[0], -tau_r[1], -tau_r[2], -tau_r[3]]);
            let th = fast_exp_x4([-tau_h[0], -tau_h[1], -tau_h[2], -tau_h[3]]);
            let mut out = [0.0f32; 4];
            for k in 0..4 {
                if !valid[k] {
                    continue;
                }
                let unit = if tau_r[k] > 0.0 && tau_h[k] > 0.0 {
                    -(1.0 - (1.0 - tr[k]) * (1.0 - th[k])).max(1e-7).ln()
                } else {
                    tau_r[k] + tau_h[k]
                };
                out[k] = unit * scale;
            }
            out
        }
        LocalFogShape::OrientedBox => {
            let mut u_h = [0.0f32; 4];
            let mut exp_arg = [0.0f32; 4];
            let mut dt_arr = [0.0f32; 4];
            let mut valid = [false; 4];
            let falloff = vol.height_falloff.max(0.0);
            let o_arr = o_u.to_array();
            for k in 0..4 {
                if !active[k] {
                    continue;
                }
                let mut t0 = t_start_u[k];
                let mut t1 = t_end_u[k];
                let d_arr = d_u[k].to_array();
                let mut hit = true;
                for axis in 0..3 {
                    let da = d_arr[axis];
                    let oa = o_arr[axis];
                    if da.abs() < 1e-7 {
                        if oa < -1.0 || oa > 1.0 {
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
                    out[k] = (base_d * exp_h[k] * dt_arr[k] * p1[k]).max(0.0) * scale;
                }
            }
            out
        }
    }
}
