//! VF-3 (froxel/analytic hand-off overlap) and VF-4/VF-5 (local fog volume optical depth).

use crate::refmodel::{tau, valley};
use glam::{Affine3A, Quat, Vec3};
use vela_lighting::volumetric::{LocalFogVolume, eval_local_fog_optical_depth_scalar};

/// `forward_lit.glsl:301-342`: analytic height fog over radial [exclude_d, ray_dist], with
/// `exclude_d = froxel max_distance` (radial), plus `sample_froxel_volume(uv, min(view_depth, D))`
/// which integrates the froxel column over AXIAL depth [0, D] = radial [0, k D], k = 1/cos.
pub fn run_handoff() {
    println!("== VF-3 froxel near field (axial depth) vs analytic far field (radial distance) overlap");
    let layers = valley(0.018, 1.8, 0.095); // preset 5, froxel max_distance 120
    let d = 120.0f64;
    let eye_y = 5.2f64;
    // Camera: vfov 55 deg, 16:9 (scene.rs:161, WIDTH x HEIGHT 1280x720).
    let ty = (27.5f64).to_radians().tan();
    let tx = ty * 1280.0 / 720.0;
    let k_corner = (1.0 + tx * tx + ty * ty).sqrt();
    let k_edge = (1.0 + tx * tx).sqrt();
    println!(" 1/cos at screen centre 1.000, left/right edge {k_edge:.4}, corner {k_corner:.4}");
    // Thin haze: Koschmieder visibility 2 km (sigma = 3.912 / 2000), homogeneous.
    let haze = [crate::refmodel::Layer { density: 3.912 / 2000.0, height: 0.0, falloff: 0.0 }];
    println!(" thin haze sigma 0.00196 (2 km visibility), horizontal:");
    for k in [1.2f64, k_edge, k_corner] {
        let tau_ref = tau(&haze, eye_y, 0.0, 0.0, 450.0);
        let over = tau(&haze, eye_y, 0.0, d, k * d);
        println!("   1/cos {k:.4}: tau_ref(450 m) {tau_ref:.4}, overlap {over:.4}, T_engine/T_ref {:.3}", (-over).exp());
    }
    println!(" preset 5 layers:");
    println!(" ray elev | 1/cos  | dist[m] | tau_ref | tau_engine | overlap tau | T_engine/T_ref");
    for elev_deg in [0.0f64, -3.0, 5.0] {
        let dy = elev_deg.to_radians().sin();
        for k in [1.0f64, 1.1, 1.2, k_edge, k_corner] {
            for len in [200.0f64, 450.0] {
                let tau_ref = tau(&layers, eye_y, dy, 0.0, len);
                // Froxel column: radial [0, k D] (clamped to len for a surface); analytic: [D, len].
                let froxel = tau(&layers, eye_y, dy, 0.0, (k * d).min(len));
                let analytic = tau(&layers, eye_y, dy, d, len);
                let eng = froxel + analytic;
                println!(
                    " {elev_deg:5.1}    | {k:.4} | {len:7.1} | {tau_ref:7.4} | {eng:10.4} | {:11.4} | {:.3}",
                    eng - tau_ref,
                    (-(eng - tau_ref)).exp()
                );
            }
        }
    }
}

fn riemann_point_density(
    point_density: impl Fn(Vec3) -> f64,
    origin: Vec3,
    dir: Vec3,
    max_t: f32,
    steps: usize,
) -> f64 {
    let dt = f64::from(max_t) / steps as f64;
    (0..steps)
        .map(|i| {
            let t = (i as f64 + 0.5) * dt;
            point_density(origin + dir * t as f32) * dt
        })
        .sum()
}

/// `fog_common.glsl:210-231` eval_lfv_point_density (the froxel voxelisation), f64.
fn point_density(vol: &LocalFogVolume, inv_world: &Affine3A, p: Vec3) -> f64 {
    let uf = inv_world.transform_point3(p);
    let u = (f64::from(uf.x), f64::from(uf.y), f64::from(uf.z));
    let r2 = u.0 * u.0 + u.1 * u.1 + u.2 * u.2;
    match vol.shape as u32 {
        0 => {
            if r2 >= 1.0 {
                return 0.0;
            }
            let dr = 0.75 * f64::from(vol.radial_density) * (1.0 - r2);
            let dh = f64::from(vol.height_density)
                * (-f64::from(vol.height_falloff) * (u.1 - f64::from(vol.height_offset))).exp();
            dr + dh
        }
        1 => {
            if r2 >= 1.0 {
                0.0
            } else {
                f64::from(vol.radial_density) * (-r2 * 9.0).exp()
            }
        }
        _ => {
            if u.0.abs() > 1.0 || u.1.abs() > 1.0 || u.2.abs() > 1.0 {
                return 0.0;
            }
            let base = if vol.height_density > 0.0 {
                vol.height_density
            } else {
                vol.radial_density
            };
            f64::from(base) * (-f64::from(vol.height_falloff) * (u.1 - f64::from(vol.height_offset))).exp()
        }
    }
}

pub fn run_lfv() {
    println!("== VF-4 LFV analytic optical depth vs the same medium's point density (froxel path)");
    // scene.rs:305-324: (centre, scale, shape); sphere-quadratic gets height_density 0.04.
    let vols: [(Vec3, Vec3, LocalFogVolume); 3] = [
        (Vec3::new(-4.5, 2.2, 4.0), Vec3::new(6.5, 4.0, 6.5), {
            let mut v = LocalFogVolume::sphere_quadratic(0.11, Vec3::ONE);
            v.height_density = 0.04;
            v
        }),
        (Vec3::new(5.5, 2.6, -4.0), Vec3::new(7.0, 4.5, 7.0), LocalFogVolume::sphere_gaussian(0.14, Vec3::ONE)),
        (Vec3::new(0.0, 2.4, -14.0), Vec3::new(8.5, 4.2, 6.0), LocalFogVolume::box_height(0.12, 1.4, Vec3::ONE)),
    ];
    println!(" shape            | ray            | tau_engine | tau_point_density | ratio | uniform_scale*|M^-1 d|");
    for (c, s, vol) in &vols {
        let world = Affine3A::from_scale_rotation_translation(*s, Quat::IDENTITY, *c);
        let inv = world.inverse();
        let us = s.x.max(s.y).max(s.z);
        for (label, dir) in [
            ("horizontal +x", Vec3::X),
            ("vertical -y", Vec3::NEG_Y),
            ("diag", Vec3::new(1.0, -0.6, 0.4).normalize()),
        ] {
            let origin = *c - dir * 30.0;
            let eng = eval_local_fog_optical_depth_scalar(vol, &inv, us, origin, dir, 60.0);
            let refv = riemann_point_density(|p| point_density(vol, &inv, p), origin, dir, 60.0, 1 << 16);
            let dlen = inv.transform_vector3(dir).length();
            println!(
                " {:16} | {label:14} | {eng:10.4} | {refv:17.4} | {:5.3} | {:.3}",
                format!("{:?}", vol.shape),
                f64::from(eng) / refv,
                us * dlen
            );
        }
    }
    // Isolate the radial+height combination at uniform scale (no anisotropy).
    println!(" -- SphereQuadratic radial+height, uniform scale 6.5 (combination only):");
    let mut v = LocalFogVolume::sphere_quadratic(0.11, Vec3::ONE);
    v.height_density = 0.04;
    for (rd, hd) in [(0.11f32, 0.04f32), (0.11, 0.0), (0.0, 0.04), (0.3, 0.2)] {
        v.radial_density = rd;
        v.height_density = hd;
        let world = Affine3A::from_scale_rotation_translation(Vec3::splat(6.5), Quat::IDENTITY, Vec3::ZERO);
        let inv = world.inverse();
        let origin = Vec3::new(-30.0, -0.3, 0.0);
        let eng = eval_local_fog_optical_depth_scalar(&v, &inv, 6.5, origin, Vec3::X, 60.0);
        let refv = riemann_point_density(|p| point_density(&v, &inv, p), origin, Vec3::X, 60.0, 1 << 16);
        println!(
            "   radial {rd:.2} height {hd:.2}: tau_engine {eng:.4}  tau_ref {refv:.4}  T_engine/T_ref {:.3}",
            (-(f64::from(eng) - refv)).exp()
        );
    }
    println!("== VF-5 voxelised LFV counted twice on pixels with ray_dist > froxel max (forward_lit.glsl:360)");
    // Sky pixel: ray_dist = sky_max_distance (450) > 120, so the analytic path runs over [0, 450]
    // AND the froxel column (voxelised density, view depth capped at 120) is composited on top.
    for (i, (c, s, vol)) in vols.iter().enumerate() {
        let world = Affine3A::from_scale_rotation_translation(*s, Quat::IDENTITY, *c);
        let inv = world.inverse();
        let eye = Vec3::new(0.0, 5.2, 28.0);
        let dir = (*c - eye).normalize();
        let ana = f64::from(eval_local_fog_optical_depth_scalar(vol, &inv, s.max_element(), eye, dir, 450.0));
        let vox = riemann_point_density(|p| point_density(vol, &inv, p), eye, dir, 120.0, 1 << 16);
        println!(
            "   camera -> volume {i} ({:?}) centre, sky behind: analytic {ana:.4} + froxel {vox:.4} = {:.4} vs medium {vox:.4}; extra T factor {:.3}",
            vol.shape,
            ana + vox,
            (-ana).exp()
        );
    }
}
