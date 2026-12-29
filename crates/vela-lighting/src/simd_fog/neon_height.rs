//! `aarch64` NEON 4-wide height fog path batch built on [`super::neon`] kernels.

use super::media::{HeightFogPaths, SimdHeightFogCtx, SimdRayPacket};
use super::neon::{expq, phi1_negq, rsqrtq};
use crate::volumetric::{
    FogFalloffCurve, FogSettings, INV_FOUR_PI, PHASE_CORNETTE_SHANKS, PHASE_DUAL_LOBE_HG, PHASE_HG,
    PHASE_ISOTROPIC, PHASE_RAYLEIGH, PHASE_SCHLICK, PrecomputedPhase, THREE_OVER_SIXTEEN_PI,
};
use core::arch::aarch64::{
    float32x4_t, float32x4x3_t, uint32x4_t, vabsq_f32, vaddq_f32, vaddvq_u32, vandq_u32, vbslq_f32,
    vceqq_f32, vcgtq_f32, vcleq_f32, vcltq_f32, vdivq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32,
    vld1q_u32, vld3q_f32, vmaxq_f32, vmaxvq_u32, vminq_f32, vminvq_u32, vmulq_f32, vnegq_f32,
    vst1q_f32, vst3q_f32, vsubq_f32,
};
use glam::Vec3;

/// Clamp four lanes while preserving NaN (ARMv8 `vminq_f32`/`vmaxq_f32` propagate NaN).
///
/// # Safety
/// Caller must run on `aarch64`.
#[inline]
pub unsafe fn clampq(x: float32x4_t, lo: float32x4_t, hi: float32x4_t) -> float32x4_t {
    // SAFETY: NEON is mandatory on aarch64; register-only math.
    unsafe { vminq_f32(vmaxq_f32(x, lo), hi) }
}

/// Extract a 4-bit lane mask from a NEON comparison vector (`0` or `!0` per lane).
///
/// # Safety
/// Caller must run on `aarch64`.
#[inline]
pub unsafe fn movemaskq(mask: uint32x4_t, bits: uint32x4_t) -> u32 {
    // SAFETY: NEON is mandatory on aarch64; register-only math.
    unsafe { vaddvq_u32(vandq_u32(mask, bits)) }
}

/// Henyey-Greenstein phase for four scattering angles on NEON.
///
/// # Safety
/// Caller must run on `aarch64`.
#[inline]
pub unsafe fn hg_phase_neon(mu: float32x4_t, g: f32) -> float32x4_t {
    // SAFETY: NEON is mandatory on aarch64; register-only math.
    unsafe {
        let one_g2 = vdupq_n_f32(1.0 + g * g);
        let neg_two_g = vdupq_n_f32(-2.0 * g);
        let num = vdupq_n_f32(INV_FOUR_PI * (1.0 - g * g));
        let d = vmaxq_f32(vfmaq_f32(one_g2, neg_two_g, mu), vdupq_n_f32(1e-4));
        let r = rsqrtq(d);
        vmulq_f32(vmulq_f32(vmulq_f32(num, r), r), r)
    }
}

/// 4-wide NEON normalized phase evaluation matching [`PrecomputedPhase::evaluate_scalar`].
///
/// # Safety
/// Caller must run on `aarch64`.
#[inline]
pub unsafe fn eval_phase_neon(phase: &PrecomputedPhase, cos_theta: float32x4_t) -> float32x4_t {
    // SAFETY: NEON is mandatory on aarch64; register-only math.
    unsafe {
        let one = vdupq_n_f32(1.0);
        let mu = clampq(cos_theta, vdupq_n_f32(-1.0), one);
        match phase.mode {
            PHASE_ISOTROPIC => vdupq_n_f32(INV_FOUR_PI),
            PHASE_RAYLEIGH => vmulq_f32(vdupq_n_f32(THREE_OVER_SIXTEEN_PI), vfmaq_f32(one, mu, mu)),
            PHASE_SCHLICK => {
                let neg_k = vdupq_n_f32(-phase.g1);
                let num = vdupq_n_f32(INV_FOUR_PI * (1.0 - phase.g1 * phase.g1));
                let d = vmaxq_f32(vfmaq_f32(one, neg_k, mu), vdupq_n_f32(1e-4));
                vdivq_f32(num, vmulq_f32(d, d))
            }
            PHASE_HG => hg_phase_neon(mu, phase.g1),
            PHASE_CORNETTE_SHANKS => {
                let g = phase.g1;
                let d = vmaxq_f32(
                    vfmaq_f32(vdupq_n_f32(1.0 + g * g), vdupq_n_f32(-2.0 * g), mu),
                    vdupq_n_f32(1e-4),
                );
                let r = rsqrtq(d);
                let weighted = vmulq_f32(vdupq_n_f32(phase.norm_draine), vfmaq_f32(one, mu, mu));
                vmulq_f32(vmulq_f32(vmulq_f32(weighted, r), r), r)
            }
            PHASE_DUAL_LOBE_HG => {
                let pf = hg_phase_neon(mu, phase.g1);
                let pb = hg_phase_neon(mu, phase.g2);
                vfmaq_f32(
                    vmulq_f32(pf, vdupq_n_f32(1.0 - phase.weight)),
                    pb,
                    vdupq_n_f32(phase.weight),
                )
            }
            _ => {
                let p_hg = hg_phase_neon(mu, phase.g1);
                let p_d_base = hg_phase_neon(mu, phase.g2);
                let mu2 = vmulq_f32(mu, mu);
                let draine = vmulq_f32(
                    vmulq_f32(p_d_base, vfmaq_f32(one, vdupq_n_f32(phase.alpha), mu2)),
                    vdupq_n_f32(phase.norm_draine * phase.weight),
                );
                vfmaq_f32(draine, p_hg, vdupq_n_f32(1.0 - phase.weight))
            }
        }
    }
}

/// 4-wide NEON optical depth for finite height fog segments.
///
/// # Safety
/// Caller must run on `aarch64`.
#[inline]
pub unsafe fn height_depth_neon(
    fog: &FogSettings,
    eye: float32x4_t,
    dy: float32x4_t,
    a: float32x4_t,
    b: float32x4_t,
) -> float32x4_t {
    // SAFETY: NEON is mandatory on aarch64; register-only math.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let dt = vmaxq_f32(vsubq_f32(b, a), zero);
        let neg_dy = vcltq_f32(dy, zero);
        let low = vfmaq_f32(eye, dy, vbslq_f32(neg_dy, b, a));
        let abs_dy = vabsq_f32(dy);
        let lo_clamp = vdupq_n_f32(-85.0);
        let hi_clamp = vdupq_n_f32(40.0);
        let mut tau = zero;
        for layer in &fog.layers {
            if layer.density > 0.0 {
                let f = layer.falloff.max(0.0);
                let arg = clampq(
                    vmulq_f32(vdupq_n_f32(-f), vsubq_f32(low, vdupq_n_f32(layer.height))),
                    lo_clamp,
                    hi_clamp,
                );
                let e = expq(arg);
                let u = vmulq_f32(vmulq_f32(vdupq_n_f32(f), abs_dy), dt);
                let phi = phi1_negq(u);
                let term = vmulq_f32(vmulq_f32(vdupq_n_f32(layer.density), e), dt);
                tau = vfmaq_f32(tau, term, phi);
            }
        }
        tau
    }
}

/// 4-wide NEON total, pre-shaft and lit-segment optical depths sharing the
/// denser-endpoint exponentials between the three segments.
///
/// # Safety
/// Caller must run on `aarch64`.
#[inline]
pub unsafe fn height_depth_split_neon(
    fog: &FogSettings,
    eye: float32x4_t,
    dy: float32x4_t,
    start: float32x4_t,
    lit: float32x4_t,
    end: float32x4_t,
) -> (float32x4_t, float32x4_t, float32x4_t) {
    // SAFETY: NEON is mandatory on aarch64; register-only math.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let neg_dy = vcltq_f32(dy, zero);
        let dt_total = vmaxq_f32(vsubq_f32(end, start), zero);
        let dt_prior = vmaxq_f32(vsubq_f32(lit, start), zero);
        let dt_lit = vmaxq_f32(vsubq_f32(end, lit), zero);
        let low_total = vfmaq_f32(eye, dy, vbslq_f32(neg_dy, end, start));
        let low_mid = vfmaq_f32(eye, dy, lit);
        let abs_dy = vabsq_f32(dy);
        let lo_clamp = vdupq_n_f32(-85.0);
        let hi_clamp = vdupq_n_f32(40.0);
        let mut tau = zero;
        let mut prior = zero;
        let mut lit_tau = zero;
        for layer in &fog.layers {
            if layer.density > 0.0 {
                let f = layer.falloff.max(0.0);
                let height = vdupq_n_f32(layer.height);
                let neg_f = vdupq_n_f32(-f);
                let e_total = expq(clampq(
                    vmulq_f32(neg_f, vsubq_f32(low_total, height)),
                    lo_clamp,
                    hi_clamp,
                ));
                let e_mid = expq(clampq(
                    vmulq_f32(neg_f, vsubq_f32(low_mid, height)),
                    lo_clamp,
                    hi_clamp,
                ));
                let e_prior = vbslq_f32(neg_dy, e_mid, e_total);
                let e_lit = vbslq_f32(neg_dy, e_total, e_mid);
                let f_abs = vmulq_f32(vdupq_n_f32(f), abs_dy);
                let density = vdupq_n_f32(layer.density);
                let phi_total = phi1_negq(vmulq_f32(f_abs, dt_total));
                let phi_prior = phi1_negq(vmulq_f32(f_abs, dt_prior));
                let phi_lit = phi1_negq(vmulq_f32(f_abs, dt_lit));
                let total_term = vmulq_f32(vmulq_f32(density, e_total), dt_total);
                let prior_term = vmulq_f32(vmulq_f32(density, e_prior), dt_prior);
                let lit_term = vmulq_f32(vmulq_f32(density, e_lit), dt_lit);
                tau = vfmaq_f32(tau, total_term, phi_total);
                prior = vfmaq_f32(prior, prior_term, phi_prior);
                lit_tau = vfmaq_f32(lit_tau, lit_term, phi_lit);
            }
        }
        (tau, prior, lit_tau)
    }
}

/// 4-wide NEON dual-layer height fog, Mie phase, sky dissolve, and visibility path batch.
///
/// # Safety
/// Caller must run on `aarch64` (NEON is mandatory on all AArch64 targets).
pub unsafe fn eval_height_fog_paths_neon(
    ctx: &SimdHeightFogCtx,
    rays: &SimdRayPacket<'_>,
    paths: &HeightFogPaths<'_>,
    out_inscatter: &mut [[f32; 3]],
    out_transmittance: &mut [f32],
) {
    // SAFETY: NEON is mandatory on aarch64; every slice load/store is strictly bounded by `n`
    // or reads/writes a 4-element stack buffer. `glam::Vec3` is `#[repr(C)] { x, y, z }`.
    unsafe {
        let n = rays
            .dist
            .len()
            .min(rays.dir_x.len())
            .min(rays.dir_y.len())
            .min(rays.dir_z.len())
            .min(out_inscatter.len())
            .min(out_transmittance.len());
        let s = &ctx.settings;
        let min_t = 1.0 - s.max_opacity.clamp(0.0, 1.0);
        let default_origin = Vec3::Y * ctx.eye_y;
        let sky_dissolve = s.sky_dissolve.clamp(0.0, 1.0);
        let default_start = ctx.exclude_distance.max(s.start_distance).max(0.0);
        let default_lit = default_start.max(ctx.shaft_end).max(s.sun_inscatter_start);
        let cutoff_all = s.cutoff_distance <= 0.0 || s.curve == FogFalloffCurve::Linear;
        let max_obs = ctx.max_observer_y;

        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let half = vdupq_n_f32(0.5);
        let bit_weights = vld1q_u32([1, 2, 4, 8].as_ptr());
        let v_min_t = vdupq_n_f32(min_t);
        let v_sky_dissolve = vdupq_n_f32(sky_dissolve);
        let v_max_obs = vdupq_n_f32(max_obs);
        let v_cutoff = vdupq_n_f32(s.cutoff_distance);
        let v_start_floor = vdupq_n_f32(s.start_distance.max(0.0));
        let v_lit_floor = vdupq_n_f32(ctx.shaft_end.max(s.sun_inscatter_start));
        let v_default_start = vdupq_n_f32(default_start);
        let v_default_lit = vdupq_n_f32(default_lit);
        let v_eye_y = vdupq_n_f32(ctx.eye_y);
        let v_sun_x = vdupq_n_f32(ctx.sun_dir.x);
        let v_sun_y = vdupq_n_f32(ctx.sun_dir.y);
        let v_sun_z = vdupq_n_f32(ctx.sun_dir.z);
        let v_sun_int = vdupq_n_f32(s.sun_inscatter_intensity);
        let v_eps = vdupq_n_f32(1e-7);

        let sun = ctx.sun_radiance;
        let ground = ctx.ground_color;
        let sky = ctx.sky_color;
        let ambient_color = s.inscatter_color;

        let unpack = |v: float32x4_t| {
            let mut values = [0.0f32; 4];
            vst1q_f32(values.as_mut_ptr(), v);
            values
        };

        for base in (0..n).step_by(4) {
            let lanes = (n - base).min(4);
            let lane_mask = (1u32 << lanes) - 1;
            let load = |values: &[f32]| {
                if lanes == 4 {
                    vld1q_f32(values[base..base + 4].as_ptr())
                } else {
                    let mut tail = [0.0f32; 4];
                    tail[..lanes].copy_from_slice(&values[base..n]);
                    vld1q_f32(tail.as_ptr())
                }
            };
            let v_dx = load(rays.dir_x);
            let v_dy = load(rays.dir_y);
            let v_dz = load(rays.dir_z);
            let v_end = load(rays.dist);

            let (v_start, v_lit) = if base >= paths.exclude.len() {
                (v_default_start, v_default_lit)
            } else {
                let exclude = if let Some(packet) = paths.exclude.get(base..base + 4) {
                    vld1q_f32(packet.as_ptr())
                } else {
                    let tail: [f32; 4] = std::array::from_fn(|j| {
                        paths
                            .exclude
                            .get(base + j)
                            .copied()
                            .unwrap_or(ctx.exclude_distance)
                    });
                    vld1q_f32(tail.as_ptr())
                };
                let start = vmaxq_f32(exclude, v_start_floor);
                let lit = vmaxq_f32(start, v_lit_floor);
                (start, lit)
            };

            let v_oy = if base >= paths.origins.len() {
                v_eye_y
            } else if let Some(packet) = paths.origins.get(base..base + 4) {
                vld3q_f32(packet.as_ptr().cast()).1
            } else {
                let heights: [f32; 4] =
                    std::array::from_fn(|j| paths.origins.get(base + j).map_or(ctx.eye_y, |p| p.y));
                vld1q_f32(heights.as_ptr())
            };
            let v_eye = vminq_f32(v_oy, v_max_obs);
            let end_gt_start = vcgtq_f32(v_end, v_start);
            let active_mask = if cutoff_all {
                end_gt_start
            } else {
                vandq_u32(end_gt_start, vcleq_f32(v_end, v_cutoff))
            };
            if lanes == 4 {
                if vmaxvq_u32(active_mask) == 0 {
                    out_inscatter[base..base + 4].fill([0.0; 3]);
                    out_transmittance[base..base + 4].fill(1.0);
                    continue;
                }
            } else if (movemaskq(active_mask, bit_weights) & lane_mask) == 0 {
                out_inscatter[base..base + lanes].fill([0.0; 3]);
                out_transmittance[base..base + lanes].fill(1.0);
                continue;
            }

            let lit_lt_end = vcltq_f32(v_lit, v_end);
            let active_lit = vandq_u32(active_mask, lit_lt_end);
            let direct_on = s.sun_inscatter_intensity > 0.0
                && if lanes == 4 {
                    vmaxvq_u32(active_lit) != 0
                } else {
                    (movemaskq(active_lit, bit_weights) & lane_mask) != 0
                };
            let mut all_equal = false;
            let (v_tau, v_prior, v_lit_tau) = if direct_on {
                let eq = vceqq_f32(v_lit, v_start);
                all_equal = if lanes == 4 {
                    vminvq_u32(eq) != 0
                } else {
                    (movemaskq(eq, bit_weights) & lane_mask) == lane_mask
                };
                if all_equal {
                    let tau = height_depth_neon(s, v_eye, v_dy, v_start, v_end);
                    (tau, zero, tau)
                } else {
                    height_depth_split_neon(s, v_eye, v_dy, v_start, v_lit, v_end)
                }
            } else {
                let tau = height_depth_neon(s, v_eye, v_dy, v_start, v_end);
                (tau, zero, zero)
            };

            let v_physical_t = expq(vnegq_f32(v_tau));
            let v_raw_t = match s.curve {
                FogFalloffCurve::Exponential => v_physical_t,
                #[cfg(feature = "aerial-perspective")]
                FogFalloffCurve::Aerial => {
                    vfmaq_f32(v_min_t, vdupq_n_f32(1.0 - min_t), v_physical_t)
                }
                FogFalloffCurve::Gaussian => expq(vnegq_f32(vmulq_f32(v_tau, v_tau))),
                FogFalloffCurve::Linear => {
                    let span = vsubq_f32(v_cutoff, v_start);
                    let t = vdivq_f32(vsubq_f32(v_end, v_start), vmaxq_f32(span, one));
                    vsubq_f32(one, clampq(t, zero, one))
                }
            };
            let v_trans = clampq(vmaxq_f32(v_raw_t, v_min_t), zero, one);
            let v_opacity = vsubq_f32(one, v_trans);
            let v_dissolve = vmulq_f32(vmulq_f32(v_opacity, v_opacity), v_sky_dissolve);
            let horizon_t = clampq(vfmaq_f32(half, v_dy, half), zero, one);
            let inv_horizon_t = vsubq_f32(one, horizon_t);
            let inv_dissolve = vsubq_f32(one, v_dissolve);
            let v_scale = vdivq_f32(v_opacity, vmaxq_f32(vsubq_f32(one, v_physical_t), v_eps));

            let v_direct = if direct_on {
                let mid = vmulq_f32(half, vaddq_f32(v_lit, v_end));
                let v_py = vfmaq_f32(v_oy, v_dy, mid);
                let mut sun_tau = v_prior;
                let lo_clamp = vdupq_n_f32(-85.0);
                let hi_clamp = vdupq_n_f32(40.0);
                for layer in &s.layers {
                    if layer.density <= 0.0 {
                        continue;
                    }
                    let f = layer.falloff.max(0.0);
                    let arg = clampq(
                        vmulq_f32(vdupq_n_f32(-f), vsubq_f32(v_py, vdupq_n_f32(layer.height))),
                        lo_clamp,
                        hi_clamp,
                    );
                    let e = expq(arg);
                    let sigma = vmulq_f32(vdupq_n_f32(layer.density), e);
                    let positive = vcgtq_f32(sigma, zero);
                    let tau_layer = if ctx.sun_dir.y <= 0.0 || f <= 0.0 {
                        vbslq_f32(positive, vdupq_n_f32(1e30), zero)
                    } else {
                        let ratio = vmulq_f32(sigma, vdupq_n_f32(1.0 / (f * ctx.sun_dir.y)));
                        vbslq_f32(positive, ratio, zero)
                    };
                    sun_tau = vaddq_f32(sun_tau, tau_layer);
                }
                let v_beam = expq(vnegq_f32(sun_tau));
                // `u * phi1(-u) = 1 - exp(-u)` with degree-4 Maclaurin on `|u| < 1e-2`
                // to avoid cancellation. Reuse `v_physical_t` when `v_lit == v_start`.
                let small_u = vcltq_f32(vabsq_f32(v_lit_tau), vdupq_n_f32(1e-2));
                let mut poly =
                    vfmaq_f32(vdupq_n_f32(1.0 / 6.0), v_lit_tau, vdupq_n_f32(-1.0 / 24.0));
                poly = vfmaq_f32(vdupq_n_f32(-0.5), v_lit_tau, poly);
                poly = vfmaq_f32(one, v_lit_tau, poly);
                let exp_neg_lit = if all_equal {
                    v_physical_t
                } else {
                    expq(vnegq_f32(v_lit_tau))
                };
                let v_lit_scatter = vbslq_f32(
                    small_u,
                    vmulq_f32(v_lit_tau, poly),
                    vsubq_f32(one, exp_neg_lit),
                );
                let v_mu = vfmaq_f32(
                    vfmaq_f32(vmulq_f32(v_dx, v_sun_x), v_dy, v_sun_y),
                    v_dz,
                    v_sun_z,
                );
                let v_phase = eval_phase_neon(&ctx.phase, v_mu);
                let v_pre = vmulq_f32(vmulq_f32(v_sun_int, v_phase), v_lit_scatter);
                let lit_mask = vandq_u32(active_lit, vcgtq_f32(v_beam, zero));
                let intensity = if let Some(sample) = paths.visibility {
                    let mut bits = movemaskq(lit_mask, bit_weights) & lane_mask;
                    let mut vis = [0.0f32; 4];
                    let distance = unpack(mid);
                    while bits != 0 {
                        let j = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let i = base + j;
                        let origin = paths.origins.get(i).copied().unwrap_or(default_origin);
                        let dir = Vec3::new(rays.dir_x[i], rays.dir_y[i], rays.dir_z[i]);
                        vis[j] = sample(origin + dir * distance[j]).clamp(0.0, 1.0);
                    }
                    vmulq_f32(v_pre, vld1q_f32(vis.as_ptr()))
                } else {
                    v_pre
                };
                vbslq_f32(lit_mask, vmulq_f32(intensity, v_beam), zero)
            } else {
                zero
            };

            let shaft_rgb = if base >= paths.shafts.len() {
                None
            } else if let Some(packet) = paths.shafts.get(base..base + 4) {
                let float32x4x3_t(sr, sg, sb) = vld3q_f32(packet.as_ptr().cast());
                Some([sr, sg, sb])
            } else {
                let mut sr = [0.0f32; 4];
                let mut sg = [0.0f32; 4];
                let mut sb = [0.0f32; 4];
                for j in 0..lanes {
                    if let Some(p) = paths.shafts.get(base + j) {
                        sr[j] = p[0];
                        sg[j] = p[1];
                        sb[j] = p[2];
                    }
                }
                Some([
                    vld1q_f32(sr.as_ptr()),
                    vld1q_f32(sg.as_ptr()),
                    vld1q_f32(sb.as_ptr()),
                ])
            };

            let [vr, vg, vb] = [0, 1, 2].map(|channel| {
                let horizon = vfmaq_f32(
                    vmulq_f32(vdupq_n_f32(ground[channel]), inv_horizon_t),
                    vdupq_n_f32(sky[channel]),
                    horizon_t,
                );
                let ambient = vfmaq_f32(
                    vmulq_f32(vdupq_n_f32(ambient_color[channel]), inv_dissolve),
                    horizon,
                    v_dissolve,
                );
                let mut direct = vmulq_f32(vdupq_n_f32(sun[channel]), v_direct);
                if let Some(shafts) = shaft_rgb {
                    direct = vaddq_f32(direct, shafts[channel]);
                }
                let color = vfmaq_f32(vmulq_f32(ambient, v_opacity), direct, v_scale);
                vbslq_f32(active_mask, color, zero)
            });

            let trans = vbslq_f32(active_mask, v_trans, one);
            if lanes == 4 {
                vst1q_f32(out_transmittance[base..base + 4].as_mut_ptr(), trans);
                vst3q_f32(
                    out_inscatter[base..base + 4].as_mut_ptr().cast(),
                    float32x4x3_t(vr, vg, vb),
                );
            } else {
                out_transmittance[base..n].copy_from_slice(&unpack(trans)[..lanes]);
                let r = unpack(vr);
                let g = unpack(vg);
                let b = unpack(vb);
                for (j, rgb) in out_inscatter[base..n].iter_mut().enumerate() {
                    *rgb = [r[j], g[j], b[j]];
                }
            }
        }
    }
}
