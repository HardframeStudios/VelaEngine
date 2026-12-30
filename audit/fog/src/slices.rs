//! VF-6 (integrated froxel lookup half a slice too deep) and depth-slicing convergence.

use crate::refmodel::{Layer, single_scatter, valley};
use glam::{Affine3A, Mat4, Vec3, Vec4};
use vela_lighting::{
    CameraSliceInput, SunLight,
    simd_fog_cull::SoftwareFroxelGrid,
    volumetric::{
        FogSettings, FroxelFogConfig, HeightFogLayer, PhaseModel, PrecomputedPhase,
        froxel_depth_from_slice, froxel_slice_from_depth,
    },
};

pub const W: u32 = 1280;
pub const H: u32 = 720;

pub fn camera() -> CameraSliceInput {
    // examples/volumetrics_sim/scene.rs:157-161
    let eye = Vec3::new(0.0, 5.2, 28.0);
    let fwd = (Vec3::new(0.0, 4.2, -16.0) - eye).normalize();
    let right = fwd.cross(Vec3::Y).normalize();
    let up = right.cross(fwd);
    // Camera-to-world: columns right, up, -forward; view = inverse.
    let world = Affine3A::from_cols(right.into(), up.into(), (-fwd).into(), eye.into());
    let view = world.inverse();
    // vela::view::Camera::projection_matrix (reverse-Z, view.rs:104-111).
    let (n, f) = (0.2f32, 600.0f32);
    let y = 1.0 / (55f32.to_radians() * 0.5).tan();
    let aspect = W as f32 / H as f32;
    let proj = Mat4::from_cols(
        Vec4::X * (y / aspect),
        Vec4::Y * y,
        Vec4::new(0.0, 0.0, n / (f - n), -1.0),
        Vec4::new(0.0, 0.0, n * (f / (f - n)), 0.0),
    );
    CameraSliceInput::from_matrices(view, proj, eye, 0.2, 600.0, false)
}

/// World direction of grid column (ix, iy) exactly as `SoftwareFroxelGrid::scatter_from_settings`.
pub fn column_dir(cam: &CameraSliceInput, nx: usize, ny: usize, ix: usize, iy: usize) -> Vec3 {
    let inv_proj = cam.projection.inverse();
    let inv_view = cam.view.inverse();
    let v_ndc = 1.0 - ((iy as f32 + 0.5) / ny as f32) * 2.0;
    let u_ndc = ((ix as f32 + 0.5) / nx as f32) * 2.0 - 1.0;
    let h = inv_proj * Vec4::new(u_ndc, v_ndc, 0.5, 1.0);
    let vd = (h.truncate() / h.w.max(1e-6)).normalize_or_zero();
    inv_view.transform_vector3(vd).normalize_or_zero()
}

/// Corrected lookup: texel z stores the integral to the FAR edge of slice z, i.e. at slice
/// coordinate z + 1, so the texel coordinate of depth d is slice(d) - 1 (not - 0.5), and
/// slice(d) in [0, 1) interpolates from the camera (L = 0, T = 1).
pub fn sample_fixed(g: &SoftwareFroxelGrid, ix: usize, iy: usize, depth: f32) -> (f32, f32) {
    let cols = g.nx * g.ny;
    let fz = (froxel_slice_from_depth(g.z_params, depth) - 1.0).clamp(-1.0, (g.nz - 1) as f32);
    let fetch = |z: isize| -> (f32, f32) {
        if z < 0 {
            (0.0, 1.0)
        } else {
            let idx = z as usize * cols + iy * g.nx + ix;
            (g.integ_r[idx], g.integ_t[idx])
        }
    };
    let z0 = fz.floor() as isize;
    let t = fz - z0 as f32;
    let a = fetch(z0);
    let b = fetch((z0 + 1).min(g.nz as isize - 1));
    (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
}

fn homogeneous(sigma: f32) -> FogSettings {
    FogSettings {
        layers: [
            HeightFogLayer {
                density: sigma,
                height: 0.0,
                falloff: 0.0,
                albedo: Vec3::ONE,
            },
            HeightFogLayer::default(),
        ],
        inscatter_color: Vec3::ONE,
        sun_inscatter_intensity: 0.0,
        ..FogSettings::default()
    }
}

pub fn run_halfslice() {
    println!("== VF-6 integrated-froxel lookup reads half a slice too deep (forward_lit.glsl:270-275, simd_fog_cull.rs:838)");
    let cam = camera();
    let sun = SunLight {
        radiance: Vec3::ZERO,
        ..SunLight::default()
    };
    let cfg = FroxelFogConfig {
        max_distance: 120.0,
        ..FroxelFogConfig::default()
    };
    let sigma = 0.02f32;
    let mut g = SoftwareFroxelGrid::new();
    g.scatter_from_settings(&cam, &sun, &homogeneous(sigma), &cfg, W, H);
    g.integrate_scalar();
    let (ix, iy) = (g.nx / 2, g.ny / 2);
    let k = g.col_inv_cos[iy * g.nx + ix];
    let uv = ((ix as f32 + 0.5) / g.nx as f32, (iy as f32 + 0.5) / g.ny as f32);
    println!(" homogeneous sigma_t = {sigma}, grid {}x{}x{}, column ({ix},{iy}) 1/cos {k:.4}; exact T = exp(-sigma d k)", g.nx, g.ny, g.nz);
    println!(" depth[m] | slice dz[m] | T exact  | T engine | depth_eff-d [m] | T fixed  | depth_eff-d fixed");
    for d in [0.1f32, 0.3, 1.0, 3.0, 10.0, 30.0, 60.0, 100.0, 119.0] {
        let s = froxel_slice_from_depth(g.z_params, d);
        let dz = froxel_depth_from_slice(g.z_params, s.floor() + 1.0) - froxel_depth_from_slice(g.z_params, s.floor());
        let exact = (-sigma * d * k).exp();
        let (_, te) = g.sample_trilinear(uv.0, uv.1, d);
        let (_, tf) = sample_fixed(&g, ix, iy, d);
        let de = -te.ln() / (sigma * k) - d;
        let df = -tf.ln() / (sigma * k) - d;
        println!(" {d:8.2} | {dz:11.3} | {exact:.6} | {te:.6} | {de:15.3} | {tf:.6} | {df:.3}");
    }
}

fn source_r(p: &PrecomputedPhase, mu: f32) -> f64 {
    // dual_layer_valley: inscatter 0.36 (r), sun_inscatter_intensity 1.35; sun radiance r = 5.2.
    f64::from(0.36 + 5.2 * 1.35 * p.evaluate_scalar(mu))
}

pub fn run_convergence() {
    println!("== Depth slicing convergence vs f64 single-scatter reference (preset 5 height fog, no shadows)");
    let cam = camera();
    let sun_dir = Vec3::new(-0.62, 0.34, -0.71).normalize();
    let sun = SunLight {
        direction: sun_dir,
        radiance: Vec3::new(5.2, 4.472, 3.536),
        sky: Vec3::ZERO,
        ground: Vec3::ZERO,
        source_radius: 1.0,
    };
    let fog = FogSettings::dual_layer_valley(0.018, 1.8, 0.095, 12.0);
    let phase = PrecomputedPhase::from_model(PhaseModel::JendersieDeonMie {
        droplet_diameter_um: 12.0,
    });
    let layers: [Layer; 2] = valley(0.018, 1.8, 0.095);
    let depths = [5.0f32, 20.0, 60.0, 110.0];
    println!(" nz  | S    | lookup | relL@5  relL@20 relL@60 relL@110 | dT@5     dT@20    dT@60    dT@110");
    for (n, s) in [(16u32, 16.0f32), (32, 16.0), (64, 16.0), (128, 16.0), (16, 4.0), (32, 8.0), (128, 32.0)] {
        let cfg = FroxelFogConfig {
            z_slices: n,
            log_z_scale: s,
            max_distance: 120.0,
            ..FroxelFogConfig::default()
        };
        let mut g = SoftwareFroxelGrid::new();
        g.scatter_from_settings(&cam, &sun, &fog, &cfg, W, H);
        g.integrate_scalar();
        // A column in the lower half (looking down into the valley).
        let (ix, iy) = (g.nx / 2, (g.ny * 3) / 4);
        let dir = column_dir(&cam, g.nx, g.ny, ix, iy);
        let k = g.col_inv_cos[iy * g.nx + ix];
        let mu = dir.dot(sun_dir);
        let uv = ((ix as f32 + 0.5) / g.nx as f32, (iy as f32 + 0.5) / g.ny as f32);
        for fixed in [false, true] {
            let mut rl = String::with_capacity(64);
            let mut rt = String::with_capacity(64);
            for &d in &depths {
                let len = f64::from(d * k);
                let (lr, tr) = single_scatter(&layers, f64::from(cam.eye.y), f64::from(dir.y), len, 1 << 15, |_, _| {
                    source_r(&phase, mu)
                });
                let (le, te) = if fixed {
                    sample_fixed(&g, ix, iy, d)
                } else {
                    let (l, t) = g.sample_trilinear(uv.0, uv.1, d);
                    (l.x, t)
                };
                rl.push_str(&format!(" {:+.4}", f64::from(le) / lr - 1.0));
                rt.push_str(&format!(" {:+.5}", f64::from(te) - tr));
            }
            println!(
                " {n:3} | {s:4.0} | {} |{rl} |{rt}",
                if fixed { "fixed " } else { "engine" }
            );
        }
    }
}
