//! Directional-energy checks for the CPU mirror of the Forward+ shaders.
#![cfg(all(feature = "lighting", feature = "software"))]

use std::f64::consts::{FRAC_PI_2, PI};
use vela::{
    glam::{DVec3, Vec3},
    lighting::{
        SunLight,
        software::{
            SurfaceBrdf, SurfacePoint, env_brdf_approx, eval_brdf_split, shade_surface_split,
            specular_sky_weight, sun_disk_radiance,
        },
    },
};

fn white(roughness: f32, nv: f32, metallic: f32) -> SurfacePoint {
    SurfacePoint {
        position: Vec3::ZERO,
        normal: Vec3::Z,
        view_dir: Vec3::new((1.0 - nv * nv).sqrt(), 0.0, nv),
        base_color: Vec3::ONE,
        metallic,
        roughness,
        emission: Vec3::ZERO,
    }
}

#[test]
fn dfg_matches_correlated_ggx_quadrature() {
    // 192-point Gauss-Legendre on half-vector slope angle and each azimuth
    // quadrant, before compensation. Columns: roughness, N.V, A+B, B.
    for (rough, nv, white, bias) in [
        (0.08, 1.0, 0.9999588, 0.0),
        (0.08, 0.001, 0.9689418, 0.8608163),
        (0.08, 0.05, 0.9902353, 0.7559821),
        (0.15, 0.05, 0.920831, 0.6371507),
        (0.3, 0.2, 0.9140263, 0.225435),
        (0.5, 0.2, 0.84816, 0.0982645),
        (0.65, 0.49, 0.7441378, 0.0135686),
        (0.75, 0.05, 0.9049255, 0.0651187),
        (1.0, 0.05, 0.8477739, 0.0320896),
        (1.0, 0.2, 0.6416481, 0.0140276),
        (1.0, 1.0, 0.3068528, 3.36e-5),
    ] {
        let ab = env_brdf_approx(nv, rough);
        assert!((ab.x + ab.y - white).abs() < 0.003, "{rough} {nv}: {ab}");
        assert!((ab.y - bias).abs() < 0.005, "{rough} {nv}: {ab}");
        let dielectric = 0.04 * white + 0.96 * bias;
        assert!(((0.04 * ab.x + ab.y) / dielectric - 1.0).abs() < 0.015);
    }
}

// Integrate the actual direct specular BRDF with the analytic GGX PDF
// D(h) * N.H / (4 V.H). Slope angle u has density sin(2u); midpoint
// quadrature in u resolves the long tail better than uniform CDF steps.
fn integrated_specular(surface: &SurfacePoint) -> f64 {
    const SAMPLES: u32 = 96;
    let brdf = SurfaceBrdf::new(surface);
    let v = surface.view_dir.as_dvec3().normalize();
    let alpha = f64::from(surface.roughness).powi(2);
    let mut total = 0.0;
    for i in 0..SAMPLES {
        let u = (f64::from(i) + 0.5) * FRAC_PI_2 / f64::from(SAMPLES);
        let slope = alpha * u.tan();
        let nh = (1.0 + slope * slope).sqrt().recip();
        let d = alpha * alpha / (PI * (1.0 + nh * nh * (alpha * alpha - 1.0)).powi(2));
        for j in 0..SAMPLES {
            let phi = (f64::from(j) + 0.5) * PI / f64::from(SAMPLES);
            let (s, c) = phi.sin_cos();
            let h = DVec3::new(slope * c, slope * s, 1.0) * nh;
            let vh = v.dot(h);
            let l = 2.0 * vh * h - v;
            if l.z > 0.0 {
                let specular = brdf.evaluate(l.as_vec3()).1;
                total += f64::from(specular.x) * (2.0 * u).sin() * 4.0 * vh / (d * nh);
            }
        }
    }
    total * FRAC_PI_2 / f64::from(SAMPLES * SAMPLES)
}

#[test]
fn direct_and_indirect_white_furnace() {
    let sun = SunLight {
        sky: Vec3::ONE,
        ground: Vec3::ONE,
        ..SunLight::default()
    };
    for (rough, nv) in [
        (0.08, 1.0),
        (0.1, 1.0),
        (0.15, 0.05),
        (0.3, 0.2),
        (0.75, 0.05),
        (1.0, 1.0),
    ] {
        for metal in [0.0, 1.0] {
            let surface = white(rough, nv, metal);
            let split = shade_surface_split(&surface, &sun, surface.normal, &[]);
            let indirect = split.indirect_diffuse + split.indirect_specular;
            assert!(indirect.abs_diff_eq(Vec3::ONE, 1e-6));
            // Lambertian diffuse integrates to pi times its normal-incidence value.
            let diffuse = PI * f64::from(eval_brdf_split(&surface, surface.normal).0.x);
            let specular = integrated_specular(&surface);
            assert!(
                (diffuse + specular - 1.0).abs() < 0.01,
                "{rough} {nv} {metal}: {diffuse}+{specular}"
            );
            assert!((specular - f64::from(split.indirect_specular.x)).abs() < 0.01);
        }
    }
}

#[test]
fn sky_weight_respects_horizon_and_gloss() {
    assert!(specular_sky_weight(0.8, -0.3, 0.08) < 0.01);
    let sun = SunLight {
        sky: Vec3::ONE,
        ground: Vec3::ZERO,
        ..SunLight::default()
    };
    for (rough, expected_wall) in [(0.08, 0.999), (0.3, 0.884), (0.6, 0.632), (1.0, 0.504)] {
        let mut floor = white(rough, 0.1, 1.0);
        floor.normal = Vec3::Y;
        floor.view_dir = Vec3::new(0.99_f32.sqrt(), 0.1, 0.0);
        let split = shade_surface_split(&floor, &sun, Vec3::X, &[]);
        assert!(split.indirect_specular.abs_diff_eq(Vec3::ONE, 1e-6));
        assert_eq!(specular_sky_weight(-1.0, -0.1, rough), 0.0);
        let wall = specular_sky_weight(0.0, 0.174, rough);
        assert!((wall - expected_wall).abs() < 0.025);
        assert!((wall + specular_sky_weight(0.0, -0.174, rough) - 1.0).abs() < 1e-6);
    }
}

#[test]
fn visible_solar_disk_delivers_the_direct_irradiance() {
    let sun = SunLight {
        direction: Vec3::Z,
        ..SunLight::default()
    };
    assert_eq!(sun_disk_radiance(&sun, Vec3::Z, 0.0), Vec3::ZERO);
    for radius in [0.00465_f32, 0.021, 0.25] {
        // Equal-area annuli in the projected disk, including the full limb.
        let area_step = 1.2 * radius.sin().powi(2) / 120.0;
        let mut flux = Vec3::ZERO;
        for annulus in 0..120 {
            let s2 = (annulus as f32 + 0.5) * area_step;
            let ray = Vec3::new(s2.sqrt(), 0.0, (1.0 - s2).sqrt());
            flux += sun_disk_radiance(&sun, ray, radius) * (std::f32::consts::PI * area_step);
        }
        assert!(flux.abs_diff_eq(sun.radiance, 1e-4));
        assert_eq!(sun_disk_radiance(&sun, Vec3::NEG_Z, radius), Vec3::ZERO);
    }
}

#[test]
fn ggx_interval_matches_f64_reference_in_tails_and_preserves_invariants() {
    use vela::lighting::software::{ggx_cdf, ggx_interval};

    let f64_interval = |center: f64, half_width: f64, alpha: f64| -> f64 {
        let a = center - half_width;
        let b = center + half_width;
        let a2 = alpha * alpha;
        let sa = (a * a + a2).sqrt();
        let sb = (b * b + a2).sqrt();
        if a * b >= 0.0 {
            let num = 2.0 * a2 * center.abs() * half_width;
            let den = sa * sb * (a.abs() * sb + b.abs() * sa);
            (num / den).clamp(0.0, 1.0)
        } else {
            (0.5 * (b / sb - a / sa)).clamp(0.0, 1.0)
        }
    };

    // 1. Symmetry, zero half-width, NaN safety, and mirror limit.
    assert_eq!(ggx_interval(0.3, 0.0, 0.1), 0.0);
    assert_eq!(ggx_interval(f32::NAN, 0.2, 0.1), 0.0);
    assert_eq!(ggx_interval(0.0, 0.1, 0.0), 1.0);
    assert_eq!(ggx_interval(0.5, 0.1, 0.0), 0.0);
    assert!((ggx_interval(0.4, 0.15, 0.2) - ggx_interval(-0.4, 0.15, 0.2)).abs() < 1e-6);

    // 2. Partition additivity: [a, m] + [m, b] == [a, b].
    let a = -0.35_f32;
    let m = 0.25_f32;
    let b = 0.90_f32;
    for alpha in [0.02_f32, 0.1, 0.35, 0.8] {
        let left = ggx_interval(0.5 * (a + m), 0.5 * (m - a), alpha);
        let right = ggx_interval(0.5 * (m + b), 0.5 * (b - m), alpha);
        let full = ggx_interval(0.5 * (a + b), 0.5 * (b - a), alpha);
        assert!(
            (left + right - full).abs() < 1e-5,
            "partition additivity failed for alpha={alpha}: {left} + {right} != {full}"
        );
    }

    // 3. Cancellation-free tail accuracy vs f64 (far from peak with small roughness).
    for &(center, hw, alpha) in &[
        (10.0_f32, 0.05_f32, 0.02_f32),
        (5.0, 0.01, 0.01),
        (2.0, 0.005, 0.005),
        (-8.0, 0.1, 0.03),
    ] {
        let got = ggx_interval(center, hw, alpha);
        let ref64 = f64_interval(f64::from(center), f64::from(hw), f64::from(alpha)) as f32;
        let rel_err = (got - ref64).abs() / ref64.max(1e-20);
        assert!(
            rel_err < 1e-5,
            "ggx_interval({center}, {hw}, {alpha}) = {got}, f64 = {ref64}, rel_err = {rel_err}"
        );
    }

    // 4. ggx_cdf monotonicity & mirror consistency.
    assert!((ggx_cdf(0.0, 0.2) - 0.5).abs() < 1e-6);
    assert!(ggx_cdf(-1.0, 0.2) < 0.5 && ggx_cdf(1.0, 0.2) > 0.5);
}
