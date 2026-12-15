//! Low-detail woodland surrounding the detailed plots of the near field.
use super::{
    flora::radial,
    world::{Plant, Rng, SIZE, ground_grid},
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
/// Tile slots repeat modulo SIDE, so a cell has the same species and tree
/// order in all nine copies. Replay its world seed even outside the near grid.
pub struct Grove {
    pub soil: Object,
    pub trees: Vec<[Object; 3]>,
}

impl Grove {
    pub fn place(&self, scene: &mut Scene, cell: [i32; 2], plants: &[Plant]) -> Result<()> {
        let origin = Vec3::new(cell[0] as f32 * SIZE, 0., cell[1] as f32 * SIZE);
        scene.transform_mut(self.soil)?.position = origin;
        let mut rng = Rng::cell(cell);
        for (tree, plant) in self.trees.iter().zip(plants) {
            let (position, _, rotation, scale) = plant.pose(origin, &mut rng);
            for &id in tree {
                let tr = scene.transform_mut(id)?;
                tr.position = position;
                tr.rotation = rotation;
                tr.scale = scale;
            }
        }
        Ok(())
    }
}

/// Share the actual outer canopy tiers with the inner grid. Trunks retain
/// their lean and height; small limbs, bark markings and wind are near-only.
pub fn proxy(parts: &[Mesh]) -> Result<[Mesh; 3]> {
    let crown = |part: &Mesh| -> Result<Mesh> {
        let mut tiers = part.lods().skip(2);
        let (_, first) = tiers
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing outer canopy"))?;
        let mut mesh = Mesh::new(first.clone(), part.material).as_static();
        for (error, geometry) in tiers {
            mesh.add_level(geometry.clone(), error)?;
        }
        Ok(mesh)
    };
    Ok([
        Mesh::new(parts[0].select(f32::MAX).clone(), parts[0].material).as_static(),
        crown(&parts[1])?,
        crown(&parts[2])?,
    ])
}

pub fn soils(material: Material) -> Result<Vec<Mesh>> {
    (0..4)
        .map(|i| {
            let x = (i % 2) as f32 * SIZE;
            let z = (i / 2) as f32 * SIZE;
            Ok(Mesh::new(ground_grid(x, z, 14)?, material)
                .with_lod(ground_grid(x, z, 7)?, 0.19)?
                .as_static())
        })
        .collect()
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
