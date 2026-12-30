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

/// 1D GGX weight of `[center - half_width, center + half_width]` minus the clamped overlap with
/// `[cut_center - cut_half_width, cut_center + cut_half_width]`, matching `lighting.glsl`.
#[inline]
pub fn ggx_interval_subtract(
    center: f32,
    half_width: f32,
    cut_center: f32,
    cut_half_width: f32,
    alpha: f32,
) -> f32 {
    let outer_w = ggx_interval(center, half_width, alpha);
    if !cut_center.is_finite()
        || !cut_half_width.is_finite()
        || half_width <= 0.0
        || cut_half_width <= 0.0
        || outer_w <= 0.0
    {
        return outer_w;
    }
    let lo = (center - half_width).max(cut_center - cut_half_width);
    let hi = (center + half_width).min(cut_center + cut_half_width);
    if hi <= lo {
        return outer_w;
    }
    let cut_w = ggx_interval(0.5 * (lo + hi), 0.5 * (hi - lo), alpha);
    (outer_w - cut_w).max(0.0)
}

/// Separable projected rectangle GGX weight with independently filtered U/V axes.
#[inline]
pub fn ggx_rect(center: [f32; 2], half_extent: [f32; 2], alpha: [f32; 2]) -> f32 {
    ggx_interval(center[0], half_extent[0], alpha[0])
        * ggx_interval(center[1], half_extent[1], alpha[1])
}

/// Projected rectangle GGX weight minus the clamped overlap with an inner cutout rectangle.
#[inline]
pub fn ggx_rect_cutout(
    center: [f32; 2],
    half_extent: [f32; 2],
    cut_center: [f32; 2],
    cut_half_extent: [f32; 2],
    alpha: [f32; 2],
) -> f32 {
    let outer_w = ggx_rect(center, half_extent, alpha);
    if outer_w <= 0.0 || cut_half_extent[0] <= 0.0 || cut_half_extent[1] <= 0.0 {
        return outer_w;
    }
    let lo_x = (center[0] - half_extent[0]).max(cut_center[0] - cut_half_extent[0]);
    let hi_x = (center[0] + half_extent[0]).min(cut_center[0] + cut_half_extent[0]);
    let lo_y = (center[1] - half_extent[1]).max(cut_center[1] - cut_half_extent[1]);
    let hi_y = (center[1] + half_extent[1]).min(cut_center[1] + cut_half_extent[1]);
    if hi_x <= lo_x || hi_y <= lo_y {
        return outer_w;
    }
    let cut_w = ggx_rect(
        [0.5 * (lo_x + hi_x), 0.5 * (lo_y + hi_y)],
        [0.5 * (hi_x - lo_x), 0.5 * (hi_y - lo_y)],
        alpha,
    );
    (outer_w - cut_w).max(0.0)
}

/// Projected rectangle minus optional vertical (`rail_u = [center, half_width]`) and horizontal
/// (`rail_v = [center, half_width]`) sash rails without double-counting their crossing.
#[inline]
pub fn ggx_rect_sash(
    center: [f32; 2],
    half_extent: [f32; 2],
    rail_u: [f32; 2],
    rail_v: [f32; 2],
    alpha: [f32; 2],
) -> f32 {
    ggx_interval_subtract(center[0], half_extent[0], rail_u[0], rail_u[1], alpha[0])
        * ggx_interval_subtract(center[1], half_extent[1], rail_v[0], rail_v[1], alpha[1])
}

/// Box-filtered signed edge coverage (`signed_dist > 0` inside, `0` at boundary -> `0.5`).
#[inline]
pub fn signed_edge_coverage_width(signed_dist: f32, filter_width: f32) -> f32 {
    if !signed_dist.is_finite() || !filter_width.is_finite() {
        return 0.0;
    }
    (0.5 + signed_dist / filter_width.max(1.0e-5)).clamp(0.0, 1.0)
}

/// Energy-preserving subpixel band/rim coverage centered on `signed_dist == 0`.
#[inline]
pub fn signed_band_coverage_width(signed_dist: f32, half_width: f32, filter_width: f32) -> f32 {
    if !signed_dist.is_finite()
        || !half_width.is_finite()
        || !filter_width.is_finite()
        || half_width <= 0.0
    {
        return 0.0;
    }
    let w = filter_width.max(1.0e-5);
    (signed_edge_coverage_width(half_width - signed_dist, w)
        - signed_edge_coverage_width(-half_width - signed_dist, w))
    .clamp(0.0, 1.0)
}
