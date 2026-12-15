//! Low-detail woodland surrounding the detailed plots of the near field.
use super::{
    flora::{Shape, radial},
    world::{Rng, SIDE, SIZE},
};
use anyhow::Result;
use std::f32::consts::TAU;
use vela::prelude::*;

// Each plot owns the eight equivalent cells in a 3x3 tiling. Only the slots
// crossing a boundary are moved, so the distant canopy stays put when walking.
pub const NEIGHBOURS: [[i32; 2]; 8] = [
    [-1, -1],
    [-1, 0],
    [-1, 1],
    [0, -1],
    [0, 1],
    [1, -1],
    [1, 0],
    [1, 1],
];
pub fn place(scene: &mut Scene, ids: &[Object; 8], cell: [i32; 2]) -> Result<()> {
    for (&id, offset) in ids.iter().zip(NEIGHBOURS) {
        let x = cell[0] + SIDE * offset[0];
        let z = cell[1] + SIDE * offset[1];
        scene.transform_mut(id)?.position = Vec3::new(x as f32 * SIZE, 0., z as f32 * SIZE);
    }
    Ok(())
}

pub fn groves(cluster: Option<u32>) -> Result<Vec<Mesh>> {
    let mut seed = Rng(0x926eef);
    let mut meshes = Vec::with_capacity(24);
    for i in 0..24 {
        let mut group = Shape::new(5600);
        for j in 0..10 {
            let p = Vec3::new(seed.f32() * SIZE, -1.2, seed.f32() * SIZE);
            let h = seed.range(8., 18.);
            group.tube(p, p + Vec3::Y * h, 0.27, 0.05, 5);
            let fir = j % 3 == 0;
            for k in 0..32 {
                let t = k as f32 / 32.;
                let d = radial(k as f32 * 2.4);
                let r = if fir {
                    3.1 * (1.1 - t)
                } else {
                    2.8 * (1. - t * t).sqrt()
                };
                let a = p + Vec3::Y * h * (0.31 + 0.69 * t);
                let b = a + d * seed.range(0.52, 1.) * r + Vec3::Y * if fir { -0.45 } else { 1.4 };
                group.tube(a, b, 0.082, 0.01, 3);
                for _ in 0..5 {
                    let v = radial(seed.f32() * TAU);
                    let width = if fir { 0.44 } else { 0.59 };
                    let delta = v * seed.range(0.64, 1.42) + Vec3::Y * seed.range(-0.74, 0.7);
                    group.leaf(a.lerp(b, seed.range(0.12, 1.)), delta, width);
                }
            }
        }
        let col = [
            [0.037, 0.097, 0.031],
            [0.076, 0.14, 0.026],
            [0.056, 0.121, 0.041],
            [0.095, 0.163, 0.03],
        ][i % 4];
        let mut mesh = group.mesh(col, None)?.with_shadows(false).as_static();
        if let Some(size) = cluster
            && mesh.geometry.indices().len() / 3 > size as usize
        {
            mesh = mesh.with_virtual_geometry(size)?;
        }
        meshes.push(mesh);
    }
    Ok(meshes)
}

// Smooth lattice noise in the horizontal plane keeps the panoramic seam continuous.
pub fn noise(x: f32, z: f32) -> f32 {
    let sample = |i: i32, j: i32| {
        let mut h = (i as u32).wrapping_mul(0x9e3779b9) ^ (j as u32).wrapping_mul(0x85ebca6b);
        h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
        (h ^ (h >> 15)) as f32 / u32::MAX as f32
    };
    let smooth = |t: f32| t * t * (3. - 2. * t);
    let u = smooth(x - x.floor());
    let v = smooth(z - z.floor());
    let (a, b) = (x.floor() as i32, z.floor() as i32);
    let row = |k| sample(a, k) * (1. - u) + sample(a + 1, k) * u;
    row(b) * (1. - v) + row(b + 1) * v
}
pub fn ridge_height(a: f32, t: f32) -> f32 {
    let p = radial(a) * (152. + t * 81.);
    let mut relief = 0.;
    let mut f = 0.024;
    for amp in [19., 10., 5., 2.8, 1.6, 0.9] {
        relief += amp * (noise(p.x * f, p.z * f) - 0.5);
        f *= 2.13;
    }
    let peak = 34. + 9. * (a * 3.).sin() + 6. * (a * 9.).cos();
    -1.35 + peak * t * t * (3. - 2. * t) + relief * t
}
pub fn ridge(cluster: Option<u32>) -> Result<Mesh> {
    let geom = Geometry::surface(1536, 96, |u, t| {
        let angle = u * TAU;
        let r = 152. + t * 81.;
        let h = ridge_height(angle, t);
        let slope = (ridge_height(angle, t + 0.001) - h) / 0.081;
        let along = (ridge_height(angle + 0.001, t) - h) / (r * 0.001);
        let n = (Vec3::Y - radial(angle) * slope - radial(angle + TAU * 0.25) * along).normalize();
        Vertex::new(radial(angle) * r + Vec3::Y * h, n)
    })?;
    let mut mesh = Mesh::new(
        geom,
        Material {
            color: Vec3::new(0.073, 0.112, 0.093),
            emissive: Vec3::new(0.059, 0.098, 0.148),
            roughness: 1.,
            metalness: 0.,
        },
    )
    .with_shadows(false);
    if let Some(size) = cluster
        && mesh.geometry.indices().len() / 3 > size as usize
    {
        mesh = mesh.with_virtual_geometry(size)?;
    }
    Ok(mesh)
}
