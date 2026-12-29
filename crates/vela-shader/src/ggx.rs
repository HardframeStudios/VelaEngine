//! Shared CPU reference for the built-in GLSL environment lighting.

/// Correlated Smith GGX directional albedo (single scatter): `F0 * A + B`.
///
/// Sparse rational fits for the white-reflector loss `1 - (A+B)` and Schlick
/// bias `B`. Fit grid: 81 uniform steps in sqrt(N.V) from sqrt(.001) to 1,
/// 65 in roughness from .08 to 1. The reference integrates the GGX NDF in
/// half-vector slope `tan(theta_h) = alpha * tan(u)` with density sin(2u),
/// stopping at N.L = 0. Weight by `G2 * V.H / (N.V * N.H)` and additionally
/// `(1 - V.H)^5` for B. 48-point Gauss-Legendre on u and each azimuth
/// quadrant; reweighted least squares with positive denominators. Peak
/// absolute fit errors on this grid: < .0021 for A+B and < .0037 for B.
#[inline]
pub fn env_brdf_approx(nv: f32, rough: f32) -> [f32; 2] {
    let m = nv.clamp(0.001, 1.0);
    let r = rough.clamp(0.08, 1.0);
    let [white, raw] = directional_albedo(m, r, m.sqrt());
    let bias = raw.clamp(0.0, white);
    [white - bias, bias]
}

/// The same rational fit runs on CPU scalars and builds TSL expressions.
/// Inputs are N.V, roughness (both clamped to the fit domain), and sqrt(N.V).
pub fn directional_albedo<T>(m: T, r: T, x: T) -> [T; 2]
where
    T: Copy
        + std::ops::Mul<Output = T>
        + std::ops::Div<Output = T>
        + std::ops::Add<Output = T>
        + std::ops::Sub<Output = T>,
    f32: std::ops::Mul<T, Output = T> + std::ops::Add<T, Output = T> + std::ops::Sub<T, Output = T>,
{
    let m2 = m * m;
    let m3 = m2 * m;
    let a = r * r;
    let a2 = a * a;
    let loss_num = m
        * a2
        * (0.0009550482
            + x * (0.04361319 + r * (0.02689388 + 0.09557713 * m2))
            + a2 * (0.07216771 + 0.2860915 * x * r + 0.1683745 * a));
    let loss_den = 0.07274718 * x * m3
        + a2 * (0.2099944 * x * m
            + a * (0.005873079 + x * (0.1696892 + 0.1063894 * r))
            + a2 * (0.1869936 * m2 + a * (0.02473659 + 0.2234005 * m)));
    let white = 1.0 - loss_num / loss_den;

    let bias_num = m3 * (0.8764366 + m * (-2.12494 + 1.301505 * m))
        + a * m * (-0.0003370932 + m * (0.8049827 - 1.610444 * m2))
        + a2 * (-0.0001906787
            + x * (0.02211709 + 3.094427 * m)
            + m * (1.354526 - 1.13695 * m2)
            + a * (0.1426886 - m * (0.1485345 + 2.746858 * m) + 0.06083396 * a2));
    let bias_den = m3 * (0.8290852 + 1.969716 * m + 2.776591 * m3)
        + a * m2 * (1.137767 + 59.86308 * m3)
        + a2 * (m * (1.888024 + 39.70258 * m)
            + a * (0.1716111 + 20.66135 * m + 496.8107 * m3)
            + a2 * (1.734236 + m * (44.44611 + 323.1017 * m) + 2.477593 * a));
    [white, (1.0 - m) * bias_num / bias_den]
}

/// Approximate the fraction of specular energy above the world horizon.
/// Use the projected GGX slope CDF at the reflected elevation, broadening
/// toward the diffuse sky fraction for rough or near-horizontal surfaces.
#[inline]
pub fn specular_sky_weight(ny: f32, ry: f32, rough: f32) -> f32 {
    let a = rough.clamp(0.08, 1.0).powi(2);
    let width = 1.6 * a;
    let lobe = ry / (ry * ry + width * width).sqrt();
    let tilt = (ny * ny).min(1.0);
    let support = tilt * tilt * width * width / (width * width + (1.0 - tilt) * ry * ry);
    let t = support + (1.0 - support) * a * a;
    0.5 + 0.5 * (lobe * (1.0 - t) + ny * t)
}

/// Projected 1D GGX slope CDF `0.5 * (1 + x / sqrt(x^2 + alpha^2))` matching `lighting.glsl::ggx_cdf`.
#[inline]
pub fn ggx_cdf(x: f32, alpha: f32) -> f32 {
    if !x.is_finite() || !alpha.is_finite() {
        return 0.5;
    }
    let a = alpha.max(0.0);
    if a <= 1.0e-6 {
        return if x > 0.0 {
            1.0
        } else if x < 0.0 {
            0.0
        } else {
            0.5
        };
    }
    0.5 + 0.5 * (x / (x * x + a * a).sqrt())
}

/// Projected 1D GGX weight integrated over `[center - half_width, center + half_width]`,
/// matching `lighting.glsl::ggx_interval` with cancellation-free tail evaluation.
#[inline]
pub fn ggx_interval(center: f32, half_width: f32, alpha: f32) -> f32 {
    if !center.is_finite() || !half_width.is_finite() || !alpha.is_finite() || half_width <= 0.0 {
        return 0.0;
    }
    let h = half_width;
    let hi = center + h;
    let lo = center - h;
    let a = alpha.max(0.0);
    let a2 = a * a;
    if a2 <= 1.0e-12 {
        return if hi > 0.0 && lo < 0.0 {
            1.0
        } else if hi == 0.0 || lo == 0.0 {
            0.5
        } else {
            0.0
        };
    }
    let s_hi = (hi * hi + a2).sqrt();
    let s_lo = (lo * lo + a2).sqrt();
    if hi * lo > 0.0 {
        let denom = s_hi * s_lo * (hi.abs() * s_lo + lo.abs() * s_hi);
        ((2.0 * a2 * center.abs() * h) / denom.max(1.0e-30)).clamp(0.0, 1.0)
    } else {
        (0.5 * (hi / s_hi - lo / s_lo)).clamp(0.0, 1.0)
    }
}

/// Projected 2D GGX rectangle integral with independently filtered axes `(alpha[0], alpha[1])`,
/// matching `lighting.glsl::ggx_rect_integral`.
#[inline]
pub fn ggx_rect_integral(center: [f32; 2], half_size: [f32; 2], alpha: [f32; 2]) -> f32 {
    ggx_interval(center[0], half_size[0], alpha[0])
        * ggx_interval(center[1], half_size[1], alpha[1])
}

/// Projected 2D GGX rectangle minus an inner/negative rectangle (e.g. sash rail / mullion bar),
/// matching `lighting.glsl::ggx_rect_subtract`.
#[inline]
pub fn ggx_rect_subtract(
    outer_center: [f32; 2],
    outer_half: [f32; 2],
    inner_center: [f32; 2],
    inner_half: [f32; 2],
    alpha: [f32; 2],
) -> f32 {
    let outer_w = ggx_rect_integral(outer_center, outer_half, alpha);
    let oh = [outer_half[0].max(0.0), outer_half[1].max(0.0)];
    let ih = [inner_half[0].max(0.0), inner_half[1].max(0.0)];
    let i_min = [
        (outer_center[0] - oh[0]).max(inner_center[0] - ih[0]),
        (outer_center[1] - oh[1]).max(inner_center[1] - ih[1]),
    ];
    let i_max = [
        (outer_center[0] + oh[0]).min(inner_center[0] + ih[0]),
        (outer_center[1] + oh[1]).min(inner_center[1] + ih[1]),
    ];
    let cut_half = [
        ((i_max[0] - i_min[0]) * 0.5).max(0.0),
        ((i_max[1] - i_min[1]) * 0.5).max(0.0),
    ];
    if cut_half[0] <= 0.0 || cut_half[1] <= 0.0 {
        return outer_w;
    }
    let cut_center = [(i_min[0] + i_max[0]) * 0.5, (i_min[1] + i_max[1]) * 0.5];
    (outer_w - ggx_rect_integral(cut_center, cut_half, alpha)).max(0.0)
}

/// Anti-aliased signed half-plane coverage `[0, 1]`, matching `lighting.glsl::signed_coverage`.
#[inline]
pub fn signed_coverage(signed_dist: f32, filter_width: f32) -> f32 {
    let fw = filter_width.max(1.0e-6);
    (0.5 + signed_dist / fw).clamp(0.0, 1.0)
}

/// Exact 1D box-filtered coverage of `[lo_edge, hi_edge]`, matching `lighting.glsl::signed_interval_coverage`.
#[inline]
pub fn signed_interval_coverage(
    signed_dist: f32,
    lo_edge: f32,
    hi_edge: f32,
    filter_width: f32,
) -> f32 {
    let fw = filter_width.max(1.0e-6);
    let half_fw = 0.5 * fw;
    let lo = lo_edge.max(signed_dist - half_fw);
    let hi = hi_edge.min(signed_dist + half_fw);
    (hi - lo).max(0.0) / fw
}

/// Symmetric subpixel rim/grout coverage, matching `lighting.glsl::signed_rim_coverage`.
#[inline]
pub fn signed_rim_coverage(signed_dist: f32, half_width: f32, filter_width: f32) -> f32 {
    let h = half_width.max(0.0);
    signed_interval_coverage(signed_dist, -h, h, filter_width)
}
