//! Low-detail woodland surrounding the detailed plots of the near field.
use super::world::{Plant, Rng, SIZE, ground_grid};
use anyhow::Result;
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
        let mut mesh = Mesh::new(first.clone(), part.material)
            .with_surface_detail(part.surface_detail)
            .as_static();
        for (error, geometry) in tiers {
            mesh.add_level(geometry.clone(), error)?;
        }
        Ok(mesh)
    };
    Ok([
        Mesh::new(parts[0].select(f32::MAX).clone(), parts[0].material)
            .with_surface_detail(parts[0].surface_detail)
            .as_static(),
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
                .with_surface_detail(SurfaceDetail::Soil)
                .with_lod(ground_grid(x, z, 7)?, 0.19)?
                .as_static())
        })
        .collect()
}

/// Smooth lattice noise for rock fractures and woodland clearings.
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
