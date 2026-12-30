//! Audit PoC: directional albedo of the engine BRDF (`vela::lighting::software::eval_brdf_split`,
//! the CPU mirror of `common.glsl::eval_pbr_split`, identical D clamp `max(PI*denom^2, 1e-7)`).
//! Stratified GGX-NDF importance sampling, 1024x1024 samples, f32 BRDF, f64 accumulation.
//! cargo test --release -j 6 --test audit_brdf_energy -- --nocapture
#![cfg(all(feature = "lighting", feature = "software"))]

use std::f64::consts::PI;
use vela::glam::Vec3;
use vela::lighting::software::{SurfacePoint, eval_brdf_split};

const STRATA: usize = 1024;

/// Returns (diffuse albedo, specular albedo) for radiance 1 from every direction.
fn albedo(base: Vec3, metallic: f32, rough: f32, nv: f32) -> (f64, f64) {
    let v = Vec3::new((1.0 - nv * nv).sqrt(), 0.0, nv);
    let s = SurfacePoint {
        position: Vec3::ZERO,
        normal: Vec3::Z,
        view_dir: v,
        base_color: base,
        metallic,
        roughness: rough,
        emission: Vec3::ZERO,
    };
    let a2 = f64::from(rough.clamp(0.08, 1.0)).powi(4);
    let (mut spec, mut diff) = (0.0_f64, 0.0_f64);
    for i in 0..STRATA {
        for j in 0..STRATA {
            let u1 = (i as f64 + 0.5) / STRATA as f64;
            let u2 = (j as f64 + 0.5) / STRATA as f64;
            // specular: GGX NDF sampling of h, pdf_l = D(h) nh / (4 vh) with the analytic (unclamped) D
            let ct = ((1.0 - u1) / (1.0 + (a2 - 1.0) * u1)).sqrt();
            let st = (1.0 - ct * ct).max(0.0).sqrt();
            let phi = 2.0 * PI * u2;
            let h = Vec3::new((st * phi.cos()) as f32, (st * phi.sin()) as f32, ct as f32);
            let vh = f64::from(v.dot(h));
            if vh > 0.0 {
                let l = 2.0 * v.dot(h) * h - v;
                if l.z > 0.0 {
                    let d = a2 / (PI * (ct * ct * (a2 - 1.0) + 1.0).powi(2));
                    let pdf = d * ct / (4.0 * vh);
                    let (_, sp) = eval_brdf_split(&s, l.normalize_or_zero());
                    spec += f64::from(sp.x) / pdf;
                }
            }
            // diffuse: cosine sampling, pdf = cos / PI
            let r = u1.sqrt();
            let l = Vec3::new(
                (r * phi.cos()) as f32,
                (r * phi.sin()) as f32,
                (1.0 - u1).sqrt() as f32,
            );
            if l.z > 1e-6 {
                let (df, _) = eval_brdf_split(&s, l);
                diff += f64::from(df.x) / (f64::from(l.z) / PI);
            }
        }
    }
    let n = (STRATA * STRATA) as f64;
    (diff / n, spec / n)
}

#[test]
fn metal_furnace_low_roughness() {
    for rough in [0.08_f32, 0.1, 0.11, 0.1155, 0.12, 0.2] {
        let (_, e) = albedo(Vec3::ONE, 1.0, rough, 1.0);
        println!(
            "white metal f0=1 rough {rough:.4} n.v=1: E_spec {e:.4} (single-scatter GGX limit ~0.99+)"
        );
    }
}

#[test]
fn dielectric_furnace_total() {
    for rough in [0.15_f32, 0.3, 0.5, 0.9] {
        for nv in [1.0_f32, 0.5, 0.2, 0.05] {
            let (d, s) = albedo(Vec3::ONE, 0.0, rough, nv);
            println!(
                "white dielectric rough {rough:.2} n.v {nv:.2}: diffuse {d:.4} + spec {s:.4} = {:.4}",
                d + s
            );
        }
    }
}
