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
