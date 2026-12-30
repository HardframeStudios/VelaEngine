//! Audit PoC: local-light distance falloff vs inverse power law.
//! Mirrors the PointLight -> LocalLight conversion of `src/lighting_extract.rs:848-854`
//! and evaluates the shared attenuation (`cluster.rs:217-224` == `forward_lit.glsl:709-716`).
//! cargo test --release -j 6 --test audit_light_falloff -- --nocapture
#![cfg(feature = "lighting")]

use vela::glam::Vec3;
use vela::lighting::cluster::{LocalLight, evaluate_local_attenuation};
use vela::lights::PointLight;

fn engine_atten(pt: &PointLight, d: f32) -> f32 {
    // Conversion of src/lighting_extract.rs:904-908 @2aecab7.
    let ll = LocalLight::point(pt.color * pt.intensity.max(0.0), pt.effective_radius())
        .with_decay(pt.decay);
    let (_, a) = evaluate_local_attenuation(&ll, Vec3::ZERO, Vec3::NEG_Y, Vec3::new(d, 0.0, 0.0));
    a
}

/// three.js `getDistanceAttenuation` (physically correct mode): 1/max(d^decay, 0.01) * (1-(d/r)^4)^2.
fn reference(decay: f32, r: f32, d: f32) -> f32 {
    let win = (1.0 - (d / r).powi(4)).clamp(0.0, 1.0);
    win * win / d.powf(decay).max(0.01)
}

#[test]
fn falloff_table() {
    for decay in [0.0_f32, 1.0, 1.999, 2.0, 2.001, 3.0] {
        let pt = PointLight::new(Vec3::ONE, 1.0, 10.0).with_decay(decay);
        let r = pt.effective_radius();
        let mut line = format!("decay {decay:5.3} r {r:4.1} |");
        for d in [0.1_f32, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0] {
            let e = engine_atten(&pt, d);
            let f = reference(decay, r, d);
            line.push_str(&format!(
                " d={d}: {e:.4} vs {f:.4} ({:.2}x)",
                e / f.max(1e-12)
            ));
        }
        println!("{line}");
    }
    let at2 = PointLight::new(Vec3::ONE, 1.0, 10.0).with_decay(2.0);
    let near2 = PointLight::new(Vec3::ONE, 1.0, 10.0).with_decay(2.001);
    println!(
        "decay 2.000 vs 2.001 at d=0.25: {:.4} vs {:.4}; at d=4: {:.4} vs {:.4}",
        engine_atten(&at2, 0.25),
        engine_atten(&near2, 0.25),
        engine_atten(&at2, 4.0),
        engine_atten(&near2, 4.0)
    );
}

/// Prior L-12 re-check: z-slice parameters for N = 64, S = 0.5 (formerly 2^128 -> inf) and the default N = 32, S = 4.
#[test]
fn z_slices_prior_l12() {
    use vela::lighting::cluster::z_slice_from_depth;
    for (n, s) in [(64u32, 0.5f32), (32, 4.0)] {
        let zp = vela::lighting::cluster::LightGridConfig {
            z_slices: n,
            log_z_scale: s,
            ..Default::default()
        }
        .z_params_for_camera(0.055, 2000.0);
        let near = z_slice_from_depth(zp, 0.055, n);
        let mut line = format!(
            "N {n} S {s}: params ({:.3e}, {}, {}) finite {} | slice(near 0.055 m) {near}",
            zp.x,
            zp.y,
            zp.z,
            zp.is_finite()
        );
        for d in [1.0_f32, 10.0, 100.0, 799.0] {
            line.push_str(&format!(" | {d} m -> {}", z_slice_from_depth(zp, d, n)));
        }
        println!("{line}");
    }
}
