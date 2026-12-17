//! VF-1 (octave shadow leak), VF-2 (no sun-path transmittance), VF-8 (octave phase norm).

use crate::refmodel::{Layer, single_scatter, sigma, tau_sun, valley};
use vela_lighting::volumetric::{PhaseModel, PrecomputedPhase};

/// Transcription of `froxel_scatter.glsl:448-466` (sun term of one froxel).
pub struct Octaves {
    pub count: u32,
    pub atten: f32,
    pub contrib: f32,
    pub ecc: f32,
}

pub const PRESET5_OCT: Octaves = Octaves {
    count: 2,
    atten: 0.5,
    contrib: 0.5,
    ecc: 0.65,
};

fn octave_phase(p: &PrecomputedPhase, ecc: f32) -> PrecomputedPhase {
    // GLSL: pa = vec4(phase_a.x, phase_a.y * oct_ecc, phase_a.z * oct_ecc, phase_a.w); phase_b kept.
    PrecomputedPhase {
        g1: p.g1 * ecc,
        g2: p.g2 * ecc,
        ..*p
    }
}

pub fn engine_sun_phase_sum(vis: f32, sigma_t: f32, mu: f32, p: &PrecomputedPhase, o: &Octaves) -> f32 {
    let (mut contrib, mut ecc, mut att, mut sum) = (1.0f32, 1.0f32, 1.0f32, 0.0f32);
    let approx_tau = (sigma_t * 6.0).max(0.0);
    for _ in 0..o.count {
        let ph = octave_phase(p, ecc).evaluate_scalar(mu);
        let e = (-approx_tau * att).exp();
        let shadow_oct = e + (1.0 - e) * vis; // mix(e, 1.0, vis)
        sum += contrib * ph * shadow_oct;
        contrib *= o.contrib;
        ecc *= o.ecc;
        att *= o.atten;
    }
    sum
}

/// Wrenninge (Oz, 2015) octave i: b^i * p(mu, c^i g) * (V * T_sun)^(a^i). V = opaque visibility.
pub fn wrenninge_sun_phase_sum(vis: f32, t_sun: f32, mu: f32, p: &PrecomputedPhase, o: &Octaves) -> f32 {
    let (mut contrib, mut ecc, mut att, mut sum) = (1.0f32, 1.0f32, 1.0f32, 0.0f32);
    for _ in 0..o.count {
        let ph = octave_phase(p, ecc).evaluate_scalar(mu);
        sum += contrib * ph * (vis * t_sun).powf(att);
        contrib *= o.contrib;
        ecc *= o.ecc;
        att *= o.atten;
    }
    sum
}

pub fn sun_mu_y() -> f64 {
    // examples/volumetrics_sim/scene.rs:165 sun_dir = (-0.62, 0.34, -0.71).normalize()
    let (x, y, z) = (-0.62f64, 0.34f64, -0.71f64);
    y / (x * x + y * y + z * z).sqrt()
}

pub fn run_leak() {
    println!("== VF-1 octave shadow leak: froxel_scatter.glsl:461 shadow_oct = mix(exp(-6 sigma a^i), 1, vis)");
    let layers = valley(0.018, 1.8, 0.095); // preset 5
    let phase = PrecomputedPhase::from_model(PhaseModel::JendersieDeonMie {
        droplet_diameter_um: 12.0,
    });
    println!(" preset 5: dual_layer_valley(0.018, 1.8, 0.095, 12um), octaves 2, a=0.5 b=0.5 c=0.65");
    println!(" y[m] | sigma_t | mu   | engine lit | engine shadowed | shadowed/lit | Wrenninge shadowed (V=0)");
    for y in [0.5f64, 1.8, 5.2, 10.0] {
        let s = sigma(&layers, y) as f32;
        for mu in [-0.5f32, 0.0, 0.5, 0.9] {
            let lit = engine_sun_phase_sum(1.0, s, mu, &phase, &PRESET5_OCT);
            let sh = engine_sun_phase_sum(0.0, s, mu, &phase, &PRESET5_OCT);
            let wr = wrenninge_sun_phase_sum(0.0, 1.0, mu, &phase, &PRESET5_OCT);
            println!(
                " {y:5.1} | {s:.5} | {mu:4.1} | {lit:10.5} | {sh:15.5} | {:12.3} | {wr:.1}",
                sh / lit
            );
        }
    }
}

pub fn run_suntrans() {
    println!("== VF-2 sun-path transmittance T_sun(x) missing from every sun in-scatter term");
    let mu_s = sun_mu_y();
    println!(" sun elevation sin = {mu_s:.4} (volumetrics scene)");
    let cases: [(&str, [Layer; 2]); 4] = [
        ("preset 2 valley(0.022,1.5,0.11)", valley(0.022, 1.5, 0.11)),
        ("preset 4 valley(0.012,1.2,0.10)", valley(0.012, 1.2, 0.10)),
        ("preset 5 valley(0.018,1.8,0.095)", valley(0.018, 1.8, 0.095)),
        ("preset 6 valley(0.016,1.6,0.095)", valley(0.016, 1.6, 0.095)),
    ];
    for (name, layers) in &cases {
        println!(" {name}");
        println!("   y[m] | tau_sun | T_sun  | engine/RTE sun single-scatter (horizontal 60 m ray)");
        for y in [0.5f64, 2.0, 5.2, 10.0, 20.0] {
            let ts = tau_sun(layers, y, mu_s);
            // Horizontal ray: T_sun is constant along it, so the ratio is exactly 1 / T_sun.
            let (eng, _) = single_scatter(layers, y, 0.0, 60.0, 4096, |_, _| 1.0);
            let (rte, _) = single_scatter(layers, y, 0.0, 60.0, 4096, |_, yy| {
                (-tau_sun(layers, yy, mu_s)).exp()
            });
            println!("   {y:4.1} | {ts:7.3} | {:.3}  | {:.2}x", (-ts).exp(), eng / rte);
        }
        // A camera ray at the scene eye (y = 5.2) looking 8 deg down over 100 m.
        let dy = -(8.0f64.to_radians().sin());
        let (eng, _) = single_scatter(layers, 5.2, dy, 100.0, 8192, |_, _| 1.0);
        let (rte, _) = single_scatter(layers, 5.2, dy, 100.0, 8192, |_, yy| {
            (-tau_sun(layers, yy, mu_s)).exp()
        });
        println!("   eye 5.2 m, 8 deg down, 100 m: engine/RTE = {:.2}x", eng / rte);
    }
}

/// int p dOmega over the sphere, f64, mu = 1 - 2 s^4 mapping (sol_142c427dc687).
pub fn sphere_integral(p: &PrecomputedPhase) -> f64 {
    let n = 1 << 16;
    let mut acc = 0.0f64;
    for i in 0..n {
        let s = (i as f64 + 0.5) / n as f64;
        for (sign, base) in [(1.0f64, 1.0f64), (-1.0, -1.0)] {
            // forward half: mu = 1 - s^4 * ... ; cover [-1, 1] with both peaks resolved.
            let mu = base - sign * s.powi(4);
            let w = 4.0 * s.powi(3) / n as f64;
            acc += f64::from(p.evaluate_scalar(mu as f32)) * w;
        }
    }
    acc * 2.0 * std::f64::consts::PI
}

pub fn run_msnorm() {
    println!("== VF-8 octave phase normalisation: g scaled by c^i, phase_b (norm, weight) kept");
    let models = [
        ("Isotropic", PhaseModel::Isotropic),
        ("Rayleigh", PhaseModel::Rayleigh),
        ("Schlick g=0.65", PhaseModel::Schlick { g: 0.65 }),
        ("HG g=0.56", PhaseModel::HenyeyGreenstein { g: 0.56 }),
        ("CornetteShanks g=0.75", PhaseModel::CornetteShanks { g: 0.75 }),
        (
            "DualLobe 0.8/-0.3 w0.2",
            PhaseModel::DualLobeHg {
                g_forward: 0.8,
                g_backward: 0.3,
                weight_back: 0.2,
            },
        ),
        ("JD-Mie 2um", PhaseModel::JendersieDeonMie { droplet_diameter_um: 2.0 }),
        ("JD-Mie 12um", PhaseModel::JendersieDeonMie { droplet_diameter_um: 12.0 }),
        ("JD-Mie 30um", PhaseModel::JendersieDeonMie { droplet_diameter_um: 30.0 }),
    ];
    println!(" model                  | octave0 | octave1 (c=0.65) | octave2 | octave3");
    for (name, m) in models {
        let p = PrecomputedPhase::from_model(m);
        let mut row = String::with_capacity(96);
        let mut ecc = 1.0f32;
        for _ in 0..4 {
            row.push_str(&format!(" {:.4}  |", sphere_integral(&octave_phase(&p, ecc))));
            ecc *= 0.65;
        }
        println!(" {name:22} |{row}");
    }
}

/// VF-10: god-ray pass (god_rays.glsl:110-180, composite forward_lit.glsl:376-379) adds a second
/// homogeneous medium's sun in-scatter, never its extinction, on top of height/froxel fog.
pub fn run_godrays() {
    println!("== VF-10 god rays: second medium, in-scatter added, extinction (gr_val.a) dropped");
    let mu_s_unused = sun_mu_y();
    let _ = mu_s_unused;
    // Preset 4 (arm 3): valley(0.012, 1.2, 0.10), sun_inscatter_intensity 0.9 (arm 3 keeps
    // dual_layer_valley's 1.35? no: arm 3 does not override -> 1.35), god rays ext 0.014, intensity 1.25.
    for (name, layers, sun_i, sun_start, ext, gi, len) in [
        ("preset 4 (height fog + god rays)", valley(0.012, 1.2, 0.10), 1.35f64, 3.0f64, 0.014f64, 1.25f64, 60.0f64),
        ("preset 6 (froxel + god rays)", valley(0.016, 1.6, 0.095), 1.35, 3.0, 0.012, 0.85, 60.0),
        ("garden (height fog + god rays)", valley(0.009, 1.4, 0.098), 0.045, 15.0, 0.02, 1.0, 38.0),
    ] {
        let y = 5.2f64;
        let tau_h = crate::refmodel::tau(&layers, y, 0.0, 0.0, len);
        // forward_lit.glsl:334-337 sun_gate (unshadowed sun term of the analytic height fog).
        let gate = 1.0 - (-tau_h * ((len - sun_start) / len).clamp(0.0, 1.0)).exp();
        let height_sun = sun_i * gate;
        // god_rays.glsl: accum_lit = int T_g vis dt, inscatter = R * accum_lit * ext * phase * intensity.
        let gr_lit = gi * (1.0 - (-ext * len).exp());
        let t_g = (-ext * len).exp();
        println!(
            " {name}: per (R*phase): height-fog sun {height_sun:.3} (no shadow), god rays {gr_lit:.3} (shadowed); fully shadowed/lit = {:.2}; god-ray medium T over {len} m = {t_g:.3} never applied to the background",
            height_sun / (height_sun + gr_lit)
        );
    }
    // Preset 6 froxel vs god rays sun source per metre at y = 5.2 (lit froxel, octave 0 only).
    let s = sigma(&valley(0.016, 1.6, 0.095), 5.2);
    println!(
        " preset 6 sun source per metre (x R*phase): froxel sigma_s*1.35 = {:.4}, god rays ext*0.85 = {:.4} -> +{:.0}% on top of the froxel term over [0, 120 m]",
        s * 1.35,
        0.012 * 0.85,
        100.0 * 0.012 * 0.85 / (s * 1.35)
    );
}

/// NaN/Inf sweep over the CPU entry points with extreme parameters.
pub fn run_nan() {
    use glam::{Affine3A, Vec3};
    use vela_lighting::volumetric::{LocalFogVolume, eval_local_fog_optical_depth_scalar, phi1_neg_scalar};
    println!("== NaN/Inf sweep");
    let mut bad = 0u32;
    let mut total = 0u32;
    for u in [-1e30f32, -1e4, -90.0, -1e-30, 0.0, 1e-30, 1e-3, 90.0, 1e4, 1e30, f32::INFINITY] {
        let v = phi1_neg_scalar(u);
        total += 1;
        if !v.is_finite() {
            bad += 1;
            println!("  phi1_neg_scalar({u:e}) = {v}");
        }
    }
    for g in [-1.0f32, -0.999, 0.0, 0.999, 1.0, 5.0, f32::NAN] {
        for m in [
            PhaseModel::HenyeyGreenstein { g },
            PhaseModel::Schlick { g },
            PhaseModel::CornetteShanks { g },
            PhaseModel::JendersieDeonMie { droplet_diameter_um: g * 100.0 },
        ] {
            let p = PrecomputedPhase::from_model(m);
            for mu in [-1.0f32, 0.0, 1.0] {
                total += 1;
                let v = p.evaluate_scalar(mu);
                if !v.is_finite() || v < 0.0 {
                    bad += 1;
                    println!("  {m:?} mu {mu}: {v}");
                }
            }
        }
    }
    for scale in [Vec3::ZERO, Vec3::splat(1e-6), Vec3::new(1e6, 1e-6, 1.0)] {
        let world = Affine3A::from_scale(scale);
        let inv = world.inverse();
        for vol in [LocalFogVolume::sphere_quadratic(1e6, Vec3::ONE), LocalFogVolume::box_height(1e6, 50.0, Vec3::ONE)] {
            total += 2;
            let scalar = std::panic::catch_unwind(|| {
                eval_local_fog_optical_depth_scalar(&vol, &inv, 1.0, Vec3::new(0.0, 0.0, -5.0), Vec3::Z, 10.0)
            });
            let quad = vela_lighting::simd_fog::LocalFogRayQuad {
                origin: Vec3::new(0.0, 0.0, -5.0),
                dir_x: [0.0; 4],
                dir_y: [0.0; 4],
                dir_z: [1.0; 4],
                max_t: [10.0; 4],
            };
            let simd = std::panic::catch_unwind(|| vela_lighting::simd_fog::eval_local_fog_x4_simd(&vol, &inv, 1.0, &quad));
            match scalar {
                Ok(v) if v.is_finite() => {}
                Ok(v) => {
                    bad += 1;
                    println!("  LFV scalar {:?} scale {scale}: tau = {v}", vol.shape);
                }
                Err(_) => {
                    bad += 1;
                    println!("  LFV scalar {:?} scale {scale}: PANIC", vol.shape);
                }
            }
            match simd {
                Ok(v) if v.iter().all(|x| x.is_finite()) => {}
                Ok(v) => {
                    bad += 1;
                    println!("  LFV simd {:?} scale {scale}: tau = {v:?}", vol.shape);
                }
                Err(_) => {
                    bad += 1;
                    println!("  LFV simd {:?} scale {scale}: PANIC", vol.shape);
                }
            }
        }
    }
    println!(" {bad} non-finite / negative of {total} evaluations");
}
