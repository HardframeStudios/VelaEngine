//! Low-detail woodland surrounding the detailed plots of the near field.
use super::{
    flora::{Shape, radial},
    world::{Plant, Plot, Rng, SIZE, ground_grid},
};
use anyhow::Result;
use vela::{lighting::FogSettings, prelude::*};

// Cover half the tile diagonal before retiring individual trees. Finish
// before the nearest row can wrap at 240 m, even on a diagonal approach.
pub const HANDOFF: vela::view::lod::MeshFade = vela::view::lod::MeshFade {
    near_layers: 2,
    far_layers: 4,
    start: 124.,
    end: 194.,
    overlap: 36.,
};

pub const BLUR: vela::lighting::MipBlur = vela::lighting::MipBlur {
    start: 32.,
    end: 285.,
    max_lod: 1.7,
};

/// Keep the residual canopy contrast until the last stretch of recycled plots.
pub fn atmosphere() -> FogSettings {
    FogSettings {
        curve: FogFalloffCurve::Aerial,
        start_distance: 4.,
        max_opacity: 0.84,
        inscatter_color: Vec3::new(0.179, 0.097, 0.153),
        sky_max_distance: super::world::HORIZON,
        sky_fade_start: super::world::HORIZON * 0.73,
        sun_angular_radius: super::world::SUN_RADIUS,
        sunset: Some(vela::lighting::SunsetClouds {
            offset: Vec2::new(4.3, 1.7),
            coverage: 0.57,
        }),
        sky_dissolve: 0.32,
        sun_inscatter_intensity: 0.165,
        sun_inscatter_start: 15.,
        phase: PhaseModel::HenyeyGreenstein { g: 0.78 },
        ..FogSettings::dual_layer_valley(0.0046, 1.4, 0.078, 12.)
    }
}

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
    let outer = |part: &Mesh, skip| -> Result<Mesh> {
        let mut tiers = part.lods().skip(skip);
        let (_, first) = tiers
            .next()
            .ok_or_else(|| anyhow::anyhow!("missing outer canopy"))?;
        let mut mesh = Mesh::new(first.clone(), part.material)
            .with_surface_detail(part.surface_detail)
            .as_static();
        mesh.layers = HANDOFF.near_layers;
        for (error, geometry) in tiers {
            mesh.add_level(geometry.clone(), error)?;
        }
        Ok(mesh)
    };
    Ok([
        outer(&parts[0], 0)?,
        outer(&parts[1], 2)?,
        outer(&parts[2], 2)?,
    ])
}

pub fn soils(material: Material) -> Result<Vec<Mesh>> {
    (0..4)
        .map(|i| {
            let x = (i % 2) as f32 * SIZE;
            let z = (i / 2) as f32 * SIZE;
            let mut mesh = Mesh::new(ground_grid(x, z, 14)?, material)
                .with_surface_detail(SurfaceDetail::Soil)
                .with_lod(ground_grid(x, z, 7)?, 0.19)?
                .as_static();
            mesh.layers = HANDOFF.near_layers;
            Ok(mesh)
        })
        .collect()
}

// Each outer mesh merges sixteen plots. Both levels share every treetop;
// the coarser cut drops the irregular secondary boughs, not entire trees.
pub const TILE: f32 = 4. * SIZE;
pub const RADIUS: i32 = 19;
pub const WIDTH: i32 = 2 * RADIUS + 1;
pub const TILES: usize = (WIDTH * WIDTH) as usize;

pub fn canopy_mesh(scene: &Scene, plots: &[Plot], variant: usize) -> Result<Mesh> {
    let mut rng = Rng::cell([variant as i32, 31]);
    let mut color = Vec3::ZERO;
    let mut area = 0.;
    let mut full = Shape::new(16 * 7 * 8 + 2);
    let mut coarse = Shape::new(16 * 7 * 4 + 2);
    for shape in [&mut full, &mut coarse] {
        for p in [Vec3::ZERO, Vec3::Z, Vec3::X, Vec3::X + Vec3::Z] {
            shape.vertices.push(Vertex::new(p * TILE, Vec3::Y));
        }
        shape.indices.extend([0, 1, 2, 2, 1, 3]);
    }
    // Offset by whole terrain periods so the deer trail isn't stamped on every tile.
    let off_trail = Vec3::X * (20. * SIZE);
    for (i, plot) in plots.iter().enumerate() {
        let origin = Vec3::new((i % 4) as f32 * SIZE, 0., (i / 4) as f32 * SIZE);
        let mut poses = Rng::cell(plot.cell);
        for plant in plot.plants.iter().take_while(|p| p.sway > 0.) {
            let (p, _, rotation, scale) = plant.pose(origin + off_trail, &mut poses);
            if plant.size < 0.5 {
                continue;
            }
            let foot = p - off_trail;
            let fir = plant.name == "spruce";
            let height = scale.y * if fir { 16. } else { 11.5 };
            let width = scale.x * if fir { 2.35 } else { 3.15 };
            // Integrate the actual two leaf materials in linear space. Weight
            // by projected crown area so a sapling cannot tint a whole tile.
            let crown = |part| {
                scene
                    .get::<Mesh>(part)
                    .map(|m| m.material.color)
                    .ok_or_else(|| anyhow::anyhow!("missing crown material"))
            };
            let albedo = crown(plant.parts[1])?.lerp(crown(plant.parts[2])?, 0.38);
            color += albedo * (width * height);
            area += width * height;
            let tip = foot + Vec3::Y * height;
            for axis in [Vec3::X, Vec3::Z] {
                let side = rotation * axis * width;
                // Model a crown's broad upper surface, not the vertical plane
                // of the crossed triangles. Keep lighting independent of scale.
                let edge = side.normalize();
                let normal = edge.cross(Vec3::Y) + Vec3::Y * 1.3;
                let shoulder = foot + Vec3::Y * height * if fir { 0.35 } else { 0.69 };
                let verts = [
                    Vertex::new(tip, Vec3::Y),
                    Vertex::new(shoulder - side, (normal - edge).normalize()),
                    Vertex::new(shoulder + side, (normal + edge).normalize()),
                    Vertex::new(foot, edge.cross(Vec3::Y)),
                ];
                for shape in [&mut full, &mut coarse] {
                    let j = shape.vertices.len() as u32;
                    shape.vertices.extend(verts);
                    shape.indices.extend([j, j + 1, j + 2, j + 2, j + 1, j + 3]);
                }
                let offset = radial(rng.range(0., std::f32::consts::TAU)) * width * 0.44;
                full.leaf(
                    shoulder + offset,
                    Vec3::Y * (height * 0.28) + side * 0.38,
                    width * 0.76,
                );
            }
        }
    }
    anyhow::ensure!(area > 0., "empty canopy tile");
    let mut mesh = full
        .mesh((color / area).to_array(), None)?
        .with_surface_detail(SurfaceDetail::Foliage)
        .with_lod(Geometry::new(coarse.vertices, coarse.indices)?, 0.57)?
        .with_shadows(false)
        .with_contact_shadows(false)
        .as_static();
    mesh.layers = HANDOFF.far_layers;
    Ok(mesh)
}

pub struct Canopy {
    pub cells: Vec<([i32; 2], Object)>,
    pub center: [i32; 2],
}

impl Canopy {
    pub fn build(scene: &mut Scene, plots: &[Plot]) -> Result<Self> {
        let meshes = plots
            .as_chunks::<16>()
            .0
            .iter()
            .take(6)
            .enumerate()
            .map(|(i, group)| canopy_mesh(scene, group, i))
            .collect::<Result<Vec<_>>>()?;
        let mut cells = Vec::with_capacity(TILES);
        for x in -RADIUS..=RADIUS {
            for z in -RADIUS..=RADIUS {
                let variant = Rng::cell([x, z]).next_u64() as usize % meshes.len();
                let id = scene.add("canopy").with(meshes[variant].clone()).id();
                cells.push(([x, z], id));
            }
        }
        let mut forest = Self {
            cells,
            center: [0, 0],
        };
        forest.place(scene)?;
        Ok(forest)
    }

    /// Wrap only past the fog horizon. Keep stable world coordinates for all
    /// visible trees, including when stepping backwards across a tile boundary.
    pub fn place(&mut self, scene: &mut Scene) -> Result<()> {
        for (cell, id) in &mut self.cells {
            for (coord, center) in cell.iter_mut().zip(self.center) {
                let low = center - RADIUS;
                *coord = low + (*coord - low).rem_euclid(WIDTH);
            }
            let [x, z] = *cell;
            let origin = Vec3::new(x as f32 * TILE, -1., z as f32 * TILE);
            if scene.transform(*id)?.position != origin {
                scene.transform_mut(*id)?.position = origin;
            }
        }
        Ok(())
    }

    pub fn stream(&mut self, scene: &mut Scene, eye: Vec3) -> Result<()> {
        let center = [(eye.x / TILE).floor() as i32, (eye.z / TILE).floor() as i32];
        if center != self.center {
            self.center = center;
            self.place(scene)?;
        }
        Ok(())
    }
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
