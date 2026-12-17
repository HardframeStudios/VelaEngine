//! f64 radiative-transfer reference for exponential height fog (single scattering).
//!
//! Medium: sigma_t(y) = sum_i d_i * exp(-f_i * (y - h_i)), albedo 1 (sigma_s = sigma_t), as the
//! engine's height layers. Ray x(t) = eye + t * dir, unit dir.

#[derive(Clone, Copy, Debug)]
pub struct Layer {
    pub density: f64,
    pub height: f64,
    pub falloff: f64,
}

/// The two layers `FogSettings::dual_layer_valley(d, h, f, _)` builds.
pub fn valley(d: f64, h: f64, f: f64) -> [Layer; 2] {
    [
        Layer {
            density: d,
            height: h,
            falloff: f,
        },
        Layer {
            density: d * 0.18,
            height: h + 24.0,
            falloff: f * 0.25,
        },
    ]
}

pub fn sigma(layers: &[Layer], y: f64) -> f64 {
    layers
        .iter()
        .filter(|l| l.density > 0.0)
        .map(|l| l.density * (-l.falloff * (y - l.height)).exp())
        .sum()
}

/// phi1(-u) = (1 - e^-u) / u in f64.
pub fn phi1(u: f64) -> f64 {
    if u.abs() < 1e-8 { 1.0 - 0.5 * u } else { -(-u).exp_m1() / u }
}

/// Exact optical depth over t in [t0, t1] along a ray starting at height `y0` with vertical
/// direction component `dy`.
pub fn tau(layers: &[Layer], y0: f64, dy: f64, t0: f64, t1: f64) -> f64 {
    if t1 <= t0 {
        return 0.0;
    }
    let dt = t1 - t0;
    layers
        .iter()
        .filter(|l| l.density > 0.0)
        .map(|l| {
            let s0 = l.density * (-l.falloff * (y0 + dy * t0 - l.height)).exp();
            s0 * dt * phi1(l.falloff * dy * dt)
        })
        .sum()
}

/// Optical depth from height `y` to the sun along a direction with vertical cosine `mu_s > 0`
/// through layers that extend to +infinity: sum_i sigma_i(y) / (f_i * mu_s).
pub fn tau_sun(layers: &[Layer], y: f64, mu_s: f64) -> f64 {
    layers
        .iter()
        .filter(|l| l.density > 0.0)
        .map(|l| {
            let s = l.density * (-l.falloff * (y - l.height)).exp();
            if l.falloff > 0.0 && mu_s > 0.0 {
                s / (l.falloff * mu_s)
            } else {
                f64::INFINITY
            }
        })
        .sum()
}

/// Single-scattering integral L = int_0^len T(0,t) sigma_s(t) J(t) dt with J = `source(t)`
/// (radiance scattered toward the eye per unit sigma_s), and T(0, len).
/// Midpoint rule over `n` steps with exact per-step transmittance; converged by the caller.
pub fn single_scatter(
    layers: &[Layer],
    y0: f64,
    dy: f64,
    len: f64,
    n: usize,
    source: impl Fn(f64, f64) -> f64,
) -> (f64, f64) {
    let dt = len / n as f64;
    let mut t_acc = 1.0f64;
    let mut l_acc = 0.0f64;
    for i in 0..n {
        let ta = i as f64 * dt;
        let tm = ta + 0.5 * dt;
        let y = y0 + dy * tm;
        let s = sigma(layers, y);
        let step_tau = tau(layers, y0, dy, ta, ta + dt);
        // Exact for a homogeneous step: T * J * (1 - e^-tau).
        l_acc += t_acc * source(tm, y) * (-(-step_tau).exp_m1()) * if s > 0.0 { 1.0 } else { 0.0 };
        t_acc *= (-step_tau).exp();
    }
    (l_acc, t_acc)
}
