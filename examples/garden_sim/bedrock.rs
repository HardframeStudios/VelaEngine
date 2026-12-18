//! Shared, continuous surfaces for the virtual geometry pass. Thin disconnected
//! leaf cards stay instanced so simplification cannot erase their silhouettes.
use super::{
    horizon::noise,
    world::{SIZE, ground},
};
use anyhow::Result;
use std::sync::OnceLock;
use vela::prelude::*;

#[derive(Clone)]
pub struct Bedrock {
    pub surfaces: Vec<(Mesh, Mesh)>,
    pub groups: usize,
    pub levels: u16,
}

pub fn granite(x: f32, z: f32, seed: f32) -> f32 {
    let t = (1. - x * x - z * z).max(0.);
    let ridge = noise(3. * x + seed, 3. * z);
    let fracture = (noise(8. * x, 8. * z + seed) - 0.5).abs();
    // Close the downhill side below the steepest bank. A shallow square
    // perimeter would leave a ruler-straight floating edge on a slope.
    let skirt = (1. - t * 5.).max(0.);
    -0.3 - 1.65 * skirt * skirt
        + t.powf(0.47)
            * (1.02 + 0.78 * ridge + 0.31 * fracture + 0.14 * noise(17. * x + seed, 17. * z))
}

pub fn outcrop(seed: f32) -> Result<Geometry> {
    Ok(Geometry::surface(40, 40, |u, v| {
        let x = 2. * u - 1.;
        let z = 1. - 2. * v;
        let y = granite(x, z, seed);
        let dx = granite(x + 0.012, z, seed) - granite(x - 0.012, z, seed);
        let dz = granite(x, z + 0.012, seed) - granite(x, z - 0.012, seed);
        Vertex::new(
            Vec3::new(1.7 * x, y, 1.3 * z),
            Vec3::new(-dx / 1.7, 0.024, -dz / 1.3).normalize(),
        )
    })?)
}

impl Bedrock {
    pub fn build(cluster: Option<u32>) -> Result<Self> {
        // Four soil tiles and four outcrops: eight independent meshes, each its own DAG.
        let geometry = vela::workers::parallel_map(8, vela::workers::cpu_count(), |n| {
            let i = n / 2;
            let geometry = if n % 2 == 0 {
                ground((i % 2) as f32 * SIZE, (i / 2) as f32 * SIZE)?
            } else {
                outcrop(13.7 * i as f32)?
            };
            Ok::<_, anyhow::Error>(match cluster {
                Some(n) => geometry.virtualized(n)?,
                None => geometry,
            })
        });
        let mut surfaces = Vec::with_capacity(4);
        let mut groups = 0;
        let mut levels = 0;
        let mut make = |geometry: Geometry, color: Vec3| -> Mesh {
            if let Some(dag) = geometry.dag() {
                groups += dag.groups.len();
                levels = levels.max(dag.max_lod + 1);
            }
            Mesh::new(
                geometry,
                Material {
                    color,
                    roughness: 1.,
                    metalness: 0.,
                    emissive: Vec3::ZERO,
                },
            )
            .as_static()
        };
        let mut geometry = geometry.into_iter();
        while let (Some(soil), Some(stone)) = (geometry.next(), geometry.next()) {
            // Tally the outcrop before the soil, as the serial build did.
            let rock = make(stone?, Vec3::new(0.24, 0.218, 0.182));
            #[cfg(all(feature = "textured-geometry", feature = "texture-rgba8"))]
            let rock = rock.with_material_id(0);
            surfaces.push((
                make(soil?, Vec3::new(0.191, 0.111, 0.052))
                    .with_surface_detail(SurfaceDetail::Soil),
                rock.with_surface_detail(SurfaceDetail::WeatheredStone),
            ));
        }
        Ok(Self {
            surfaces,
            groups,
            levels,
        })
    }

    /// Keep the common DAG across density changes and benchmark rows.
    pub fn shared(cluster: Option<u32>) -> Result<Self> {
        static DEFAULT: OnceLock<Bedrock> = OnceLock::new();
        if cluster != Some(vela::clusters::CLUSTER_TRIANGLES) {
            return Self::build(cluster);
        }
        if let Some(data) = DEFAULT.get() {
            return Ok(data.clone());
        }
        let data = Self::build(cluster)?;
        Ok(DEFAULT.get_or_init(|| data).clone())
    }
}
