//! `x86_64` AVX2+FMA 8-wide height fog path batch built on [`super::x86`] kernels.

use super::media::{HeightFogPaths, SimdHeightFogCtx, SimdRayPacket};
use super::x86::{
    clamp_avx2, eval_phase_avx2, exp_avx2, height_depth_avx2, height_depth_split_avx2,
    phi1_neg_avx2,
};
use crate::volumetric::FogFalloffCurve;
use core::arch::x86_64::{
    _CMP_EQ_OQ, _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ, _mm256_add_ps, _mm256_and_ps, _mm256_blendv_ps,
    _mm256_cmp_ps, _mm256_div_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_movemask_ps,
    _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps, _mm256_sub_ps,
};
use glam::Vec3;

/// 8-wide runtime-dispatched AVX2+FMA dual-layer height fog, Mie phase, sky dissolve
/// and visibility path batch.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are enabled.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn eval_height_fog_paths_avx2(
    ctx: &SimdHeightFogCtx,
    rays: &SimdRayPacket<'_>,
    paths: &HeightFogPaths<'_>,
    out_inscatter: &mut [[f32; 3]],
    out_transmittance: &mut [f32],
) {
    // SAFETY: caller guarantees AVX2+FMA; every load/store below is over a stack
    // array of eight floats or a slice range validated by `n`.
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
        let zero = _mm256_set1_ps(0.0);
        let one = _mm256_set1_ps(1.0);
        let sun = ctx.sun_radiance;
        let ground = ctx.ground_color;
        let sky = ctx.sky_color;
        let ambient_color = s.inscatter_color;

        let unpack = |v| {
            let mut values = [0.; 8];
            _mm256_storeu_ps(values.as_mut_ptr(), v);
            values
        };
        for base in (0..n).step_by(8) {
            let lanes = (n - base).min(8);
            let lane_mask = (1u32 << lanes) - 1;
            let load = |values: &[f32]| {
                if lanes == 8 {
                    _mm256_loadu_ps(values[base..base + 8].as_ptr())
                } else {
                    let mut tail = [0.; 8];
                    tail[..lanes].copy_from_slice(&values[base..n]);
                    _mm256_loadu_ps(tail.as_ptr())
                }
            };
            let v_dx = load(rays.dir_x);
            let v_dy = load(rays.dir_y);
            let v_dz = load(rays.dir_z);
            let v_end = load(rays.dist);

            let (v_start, v_lit) = if base >= paths.exclude.len() {
                (_mm256_set1_ps(default_start), _mm256_set1_ps(default_lit))
            } else {
                let exclude = if let Some(packet) = paths.exclude.get(base..base + 8) {
                    _mm256_loadu_ps(packet.as_ptr())
                } else {
                    let tail: [f32; 8] = std::array::from_fn(|j| {
                        paths
                            .exclude
                            .get(base + j)
                            .copied()
                            .unwrap_or(ctx.exclude_distance)
                    });
                    _mm256_loadu_ps(tail.as_ptr())
                };
                let start = _mm256_max_ps(exclude, _mm256_set1_ps(s.start_distance.max(0.0)));
                let lit = _mm256_max_ps(
                    start,
                    _mm256_set1_ps(ctx.shaft_end.max(s.sun_inscatter_start)),
                );
                (start, lit)
            };

            let v_oy = if base >= paths.origins.len() {
                _mm256_set1_ps(ctx.eye_y)
            } else if let Some(packet) = paths.origins.get(base..base + 8) {
                let heights: [f32; 8] = std::array::from_fn(|j| packet[j].y);
                _mm256_loadu_ps(heights.as_ptr())
            } else {
                let heights: [f32; 8] =
                    std::array::from_fn(|j| paths.origins.get(base + j).map_or(ctx.eye_y, |p| p.y));
                _mm256_loadu_ps(heights.as_ptr())
            };
            let v_eye = core::arch::x86_64::_mm256_min_ps(v_oy, _mm256_set1_ps(max_obs));
            let end_gt_start = _mm256_cmp_ps::<_CMP_GT_OQ>(v_end, v_start);
            let active_mask = if cutoff_all {
                end_gt_start
            } else {
                _mm256_and_ps(
                    end_gt_start,
                    _mm256_cmp_ps::<_CMP_LE_OQ>(v_end, _mm256_set1_ps(s.cutoff_distance)),
                )
            };
            let active_bits = (_mm256_movemask_ps(active_mask) as u32) & lane_mask;
            if active_bits == 0 {
                out_inscatter[base..base + lanes].fill([0.; 3]);
                out_transmittance[base..base + lanes].fill(1.);
                continue;
            }
            let direct_bits = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(v_lit, v_end))
                as u32)
                & active_bits;
            let direct_on = s.sun_inscatter_intensity > 0.0 && direct_bits != 0;
            let (v_tau, v_prior, v_lit_tau) = if direct_on {
                let all_equal = (_mm256_movemask_ps(_mm256_cmp_ps::<_CMP_EQ_OQ>(v_lit, v_start))
                    as u32)
                    & lane_mask
                    == lane_mask;
                if all_equal {
                    let tau = height_depth_avx2(s, v_eye, v_dy, v_start, v_end);
                    (tau, zero, tau)
                } else {
                    height_depth_split_avx2(s, v_eye, v_dy, v_start, v_lit, v_end)
                }
            } else {
                let tau = height_depth_avx2(s, v_eye, v_dy, v_start, v_end);
                (tau, zero, zero)
            };

            let v_physical_t = exp_avx2(_mm256_sub_ps(zero, v_tau));
            let v_raw_t = match s.curve {
                FogFalloffCurve::Exponential => v_physical_t,
                #[cfg(feature = "aerial-perspective")]
                FogFalloffCurve::Aerial => _mm256_add_ps(
                    _mm256_set1_ps(min_t),
                    _mm256_mul_ps(_mm256_set1_ps(1.0 - min_t), v_physical_t),
                ),
                FogFalloffCurve::Gaussian => {
                    exp_avx2(_mm256_sub_ps(zero, _mm256_mul_ps(v_tau, v_tau)))
                }
                FogFalloffCurve::Linear => {
                    let span = _mm256_sub_ps(_mm256_set1_ps(s.cutoff_distance), v_start);
                    let t = _mm256_div_ps(_mm256_sub_ps(v_end, v_start), _mm256_max_ps(span, one));
                    _mm256_sub_ps(one, clamp_avx2(t, zero, one))
                }
            };
            let v_trans = clamp_avx2(_mm256_max_ps(v_raw_t, _mm256_set1_ps(min_t)), zero, one);
            let v_opacity = _mm256_sub_ps(one, v_trans);
            let v_dissolve = _mm256_mul_ps(
                _mm256_mul_ps(v_opacity, v_opacity),
                _mm256_set1_ps(sky_dissolve),
            );
            let horizon_t = clamp_avx2(
                _mm256_add_ps(
                    _mm256_mul_ps(v_dy, _mm256_set1_ps(0.5)),
                    _mm256_set1_ps(0.5),
                ),
                zero,
                one,
            );
            let inv_horizon_t = _mm256_sub_ps(one, horizon_t);
            let inv_dissolve = _mm256_sub_ps(one, v_dissolve);
            let v_scale = _mm256_div_ps(
                v_opacity,
                _mm256_max_ps(_mm256_sub_ps(one, v_physical_t), _mm256_set1_ps(1e-7)),
            );

            let v_direct = if direct_on {
                let mid = _mm256_mul_ps(_mm256_set1_ps(0.5), _mm256_add_ps(v_lit, v_end));
                let v_py = _mm256_add_ps(_mm256_mul_ps(v_dy, mid), v_oy);
                let mut sun_tau = v_prior;
                for layer in &s.layers {
                    if layer.density <= 0.0 {
                        continue;
                    }
                    let f = layer.falloff.max(0.0);
                    let arg = clamp_avx2(
                        _mm256_mul_ps(
                            _mm256_set1_ps(-f),
                            _mm256_sub_ps(v_py, _mm256_set1_ps(layer.height)),
                        ),
                        _mm256_set1_ps(-85.0),
                        _mm256_set1_ps(40.0),
                    );
                    let e = exp_avx2(arg);
                    let sigma = _mm256_mul_ps(_mm256_set1_ps(layer.density), e);
                    let positive = _mm256_cmp_ps::<_CMP_GT_OQ>(sigma, zero);
                    let tau_layer = if ctx.sun_dir.y <= 0.0 || f <= 0.0 {
                        _mm256_blendv_ps(zero, _mm256_set1_ps(1e30), positive)
                    } else {
                        let ratio = _mm256_div_ps(sigma, _mm256_set1_ps(f * ctx.sun_dir.y));
                        _mm256_blendv_ps(zero, ratio, positive)
                    };
                    sun_tau = _mm256_add_ps(sun_tau, tau_layer);
                }
                let v_beam = exp_avx2(_mm256_sub_ps(zero, sun_tau));
                let v_phi = phi1_neg_avx2(v_lit_tau);
                let v_mu = _mm256_add_ps(
                    _mm256_add_ps(
                        _mm256_mul_ps(v_dx, _mm256_set1_ps(ctx.sun_dir.x)),
                        _mm256_mul_ps(v_dy, _mm256_set1_ps(ctx.sun_dir.y)),
                    ),
                    _mm256_mul_ps(v_dz, _mm256_set1_ps(ctx.sun_dir.z)),
                );
                let v_phase = eval_phase_avx2(&ctx.phase, v_mu);
                let v_pre = _mm256_mul_ps(
                    _mm256_mul_ps(_mm256_set1_ps(s.sun_inscatter_intensity), v_phase),
                    _mm256_mul_ps(v_lit_tau, v_phi),
                );
                let lit_mask =
                    _mm256_and_ps(active_mask, _mm256_cmp_ps::<_CMP_LT_OQ>(v_lit, v_end));
                let intensity = if let Some(sample) = paths.visibility {
                    let visible =
                        _mm256_and_ps(lit_mask, _mm256_cmp_ps::<_CMP_GT_OQ>(v_beam, zero));
                    let mut bits = (_mm256_movemask_ps(visible) as u32) & lane_mask;
                    let mut vis = [0.; 8];
                    let distance = unpack(mid);
                    while bits != 0 {
                        let j = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let i = base + j;
                        let origin = paths.origins.get(i).copied().unwrap_or(default_origin);
                        let dir = Vec3::new(rays.dir_x[i], rays.dir_y[i], rays.dir_z[i]);
                        vis[j] = sample(origin + dir * distance[j]).clamp(0., 1.);
                    }
                    _mm256_mul_ps(v_pre, _mm256_loadu_ps(vis.as_ptr()))
                } else {
                    v_pre
                };
                _mm256_and_ps(lit_mask, _mm256_mul_ps(intensity, v_beam))
            } else {
                zero
            };
            let [r, g, b] = [0, 1, 2].map(|channel| {
                let horizon = _mm256_add_ps(
                    _mm256_mul_ps(_mm256_set1_ps(ground[channel]), inv_horizon_t),
                    _mm256_mul_ps(_mm256_set1_ps(sky[channel]), horizon_t),
                );
                let ambient = _mm256_add_ps(
                    _mm256_mul_ps(_mm256_set1_ps(ambient_color[channel]), inv_dissolve),
                    _mm256_mul_ps(horizon, v_dissolve),
                );
                let mut direct = _mm256_mul_ps(_mm256_set1_ps(sun[channel]), v_direct);
                if base < paths.shafts.len() {
                    let shafts: [f32; 8] = if let Some(packet) = paths.shafts.get(base..base + 8) {
                        std::array::from_fn(|j| packet[j][channel])
                    } else {
                        std::array::from_fn(|j| {
                            paths.shafts.get(base + j).map_or(0., |p| p[channel])
                        })
                    };
                    direct = _mm256_add_ps(direct, _mm256_loadu_ps(shafts.as_ptr()));
                }
                let color = _mm256_add_ps(
                    _mm256_mul_ps(ambient, v_opacity),
                    _mm256_mul_ps(direct, v_scale),
                );
                unpack(_mm256_and_ps(color, active_mask))
            });
            let trans = _mm256_blendv_ps(one, v_trans, active_mask);
            if lanes == 8 {
                _mm256_storeu_ps(out_transmittance[base..base + 8].as_mut_ptr(), trans);
                let rgb = &mut out_inscatter[base..base + 8];
                for j in 0..8 {
                    rgb[j] = [r[j], g[j], b[j]];
                }
            } else {
                out_transmittance[base..n].copy_from_slice(&unpack(trans)[..lanes]);
                for (j, rgb) in out_inscatter[base..n].iter_mut().enumerate() {
                    *rgb = [r[j], g[j], b[j]];
                }
            }
        }
    }
}
