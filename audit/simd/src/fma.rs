//! Cross-architecture parity: the aarch64 NEON bodies use fused `vfmaq/vfmsq`, the x86_64
//! and scalar-tail bodies do not. `f32::mul_add` is the exact IEEE fused operation, so the
//! NEON results are reproduced here bit-for-bit without an ARM machine.
use crate::Rng;
use glam::{Vec3, Vec4};
use std::error::Error;
use vela::software::cloud::ray_sphere_perspective_x4;

/// `ray_sphere_perspective_x4` as its aarch64 body computes one lane.
fn neon_ray(d: Vec3, c: Vec3, r2: f32) -> f32 {
    let b = c.z.mul_add(d.z, c.y.mul_add(d.y, c.x * d.x));
    let ox = (-b).mul_add(d.x, c.x);
    let oy = (-b).mul_add(d.y, c.y);
    let oz = (-b).mul_add(d.z, c.z);
    let o2 = oz.mul_add(oz, oy.mul_add(oy, ox * ox));
    r2 - o2
}

/// `raster_depth_x4` depth of one lane on aarch64.
fn neon_depth(w: Vec3, z: Vec3) -> f32 {
    w.z.mul_add(z.z, w.y.mul_add(z.y, w.x * z.x))
}

pub fn run() -> Result<(), Box<dyn Error>> {
    println!("\n== aarch64 FMA bodies vs x86_64 / scalar tail (exact emulation) ==");
    let mut rng = Rng(0xF3A);
    // 1. Ray-sphere coverage on silhouettes.
    let (mut rays, mut cover_diff, mut near_edge) = (0u64, 0u64, 0u64);
    for _ in 0..200_000 {
        let c = Vec3::new(
            rng.range(-8.0, 8.0),
            rng.range(-5.0, 5.0),
            -rng.range(2.0, 60.0),
        );
        let r = rng.range(0.02, 1.0);
        let r2 = r * r;
        let axis = c.normalize();
        let u = axis.any_orthonormal_vector();
        let v = axis.cross(u);
        let mut rx = [0f32; 4];
        let mut ry = [0f32; 4];
        let mut rz = [0f32; 4];
        let mut ds = [Vec3::ZERO; 4];
        for k in 0..4 {
            // Rays aimed at the silhouette: angle offset within ±0.2 % of the edge.
            let ang = rng.range(0.0, std::f32::consts::TAU);
            let s = (r / c.length()) * rng.range(0.998, 1.002);
            let d = (axis + (u * ang.cos() + v * ang.sin()) * s).normalize();
            ds[k] = d;
            (rx[k], ry[k], rz[k]) = (d.x, d.y, d.z);
        }
        let (_, disc, mask) = ray_sphere_perspective_x4(&rx, &ry, &rz, c, r2);
        for k in 0..4 {
            rays += 1;
            let neon = neon_ray(ds[k], c, r2);
            near_edge += u64::from(disc[k].abs() < 1e-3 * r2);
            cover_diff += u64::from((neon >= 0.0) != (mask >> k & 1 == 1));
        }
    }
    println!(
        "  ray_sphere_perspective_x4: {cover_diff}/{rays} silhouette rays covered differently on aarch64 ({:.3}%); {near_edge} within 0.1% of r²",
        100.0 * cover_diff as f64 / rays as f64
    );

    // 2. Depth test of coplanar / near-coplanar triangles (z-fighting decided per arch).
    let (mut tests, mut flips) = (0u64, 0u64);
    for _ in 0..2_000_000 {
        let w = {
            let a = rng.unit();
            let b = rng.unit() * (1.0 - a);
            Vec3::new(a, b, 1.0 - a - b)
        };
        let z = Vec3::new(
            rng.range(0.0, 1.0),
            rng.range(0.0, 1.0),
            rng.range(0.0, 1.0),
        );
        let x86 = (w.x * z.x + w.y * z.y) + w.z * z.z;
        let arm = neon_depth(w, z);
        // A second, coplanar triangle wrote `x86` first: does `d > old` agree?
        tests += 1;
        flips += u64::from(arm > x86);
    }
    println!(
        "  raster_depth_x4 vs coplanar depth already in the buffer: {flips}/{tests} depth tests flip on aarch64"
    );

    // 3. extract_cloud_neon_identity vs sphere_in_frustum on spheres tangent to a plane.
    let (mut sph, mut cls) = (0u64, 0u64);
    for _ in 0..1_000_000 {
        let n = Vec3::new(
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
            rng.range(-1.0, 1.0),
        )
        .normalize_or(Vec3::X);
        let p = Vec4::new(n.x, n.y, n.z, rng.range(-50.0, 50.0));
        let r = rng.range(0.01, 1.0);
        let t = Vec3::new(
            rng.range(-50.0, 50.0),
            rng.range(-50.0, 50.0),
            rng.range(-50.0, 50.0),
        );
        let c = t - n * (n.dot(t) + p.w + r) + n * rng.range(-1e-5, 1e-5);
        let scalar = n.dot(c) + p.w + r >= 0.0;
        let arm =
            n.z.mul_add(c.z, n.y.mul_add(c.y, n.x.mul_add(c.x, p.w + r))) >= 0.0;
        sph += 1;
        cls += u64::from(scalar != arm);
    }
    println!(
        "  extract_cloud (NEON fma) vs sphere_in_frustum on tangent spheres: {cls}/{sph} classified differently"
    );
    Ok(())
}
