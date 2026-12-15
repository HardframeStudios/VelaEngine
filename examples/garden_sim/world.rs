//! A fixed pool of forest plots, seeded by world coordinates.
use super::{flora::*, horizon};
use anyhow::Result;
use std::f32::consts::{PI, TAU};
use vela::{
    lighting::{LocalLight, SunLight},
    prelude::*,
};

pub struct WorldPreset {
    pub name: &'static str,
    pub patches: usize,
}
pub const PRESETS: [WorldPreset; 3] = [
    WorldPreset {
        name: "Glade",
        patches: 48,
    },
    WorldPreset {
        name: "Grove",
        patches: 108,
    },
    WorldPreset {
        name: "Wildwood",
        patches: 184,
    },
];
pub struct WorldStats {
    pub static_meshes: usize,
    pub movable_meshes: usize,
    pub local_lights: usize,
}

pub struct GardenWorld {
    pub dag_groups: usize,
    pub dag_levels: u16,
    /// Shared canopy geometry keys, including the tiers used by outer plots.
    pub crown_tiers: vela::store::KeyMap<u16>,
    pub virtualized: bool,
    pub scene: Scene,
    pub camera: Object,
    pub sun: SunLight,
    /// The scene object carrying the `DirectionalLight` that mirrors `sun`.
    pub sun_object: Object,
    pub sun_azimuth: f32,
    pub sun_elevation: f32,
    pub time: f32,
    pub preset_index: usize,
    pub stats: WorldStats,
    pub plots: Vec<Plot>,
    pub ridge: Object,
    pub center: [i32; 2],
}

impl GardenWorld {
    /// Count tiers actually selected by the camera, not just built into assets.
    pub fn crown_levels(&self, view: &RenderList) -> u32 {
        view.batches()
            .iter()
            .filter_map(|b| self.crown_tiers.get(&b.geometry.key()))
            .fold(0_u16, |mask, tier| mask | tier)
            .count_ones()
    }
}

pub struct Rng(pub u64);

impl Rng {
    pub fn cell([x, z]: [i32; 2]) -> Self {
        Self(
            (x as u64).wrapping_mul(0x9e3779b97f4a7c15)
                ^ (z as u64).wrapping_mul(0xbf58476d1ce4e5b9)
                ^ 0xcafe8877,
        )
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    pub fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16777216.0)
    }
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.f32()
    }
}

pub fn maybe_cluster(geom: Geometry, cluster_triangles: Option<u32>) -> Result<Geometry> {
    match cluster_triangles {
        Some(max_tris) if geom.indices().len() / 3 > max_tris as usize => {
            Ok(geom.clustered(max_tris)?)
        }
        _ => Ok(geom),
    }
}

pub fn build_world(preset_index: usize, light_count: usize) -> Result<GardenWorld> {
    build_world_with(preset_index, light_count, None)
}

/// Move the scene's sun object to where `sun` shines from.
pub fn place_sun(scene: &mut Scene, sun_object: Object, sun: &SunLight) {
    if let Ok(transform) = scene.transform_mut(sun_object) {
        transform.position = sun.direction;
    }
    if let Some(dir_light) = scene.get_mut::<DirectionalLight>(sun_object) {
        dir_light.color = sun.radiance;
        dir_light.intensity = 1.0;
        dir_light.source_radius = sun.source_radius;
    }
}

pub fn sun_from_angles(azimuth: f32, elevation: f32) -> SunLight {
    let el = elevation.clamp(0.12, 1.42);
    let (se, ce) = el.sin_cos();
    let (sa, ca) = azimuth.sin_cos();
    SunLight {
        direction: Vec3::new(ce * ca, se, ce * sa).normalize(),
        radiance: Vec3::new(4.5, 3.85, 3.15),
        sky: Vec3::new(0.39, 0.55, 0.81),
        ground: Vec3::new(0.21, 0.17, 0.11),
        source_radius: 1.0,
    }
}

pub const SIZE: f32 = 12.;
pub const SIDE: i32 = 14;
pub const START: Vec3 = Vec3::new(0., 1.68, 0.);
pub fn height(x: f32, z: f32) -> f32 {
    let a = PI / SIZE;
    0.61 * (a * x).sin() * (a * z).cos()
        + 0.24 * (a * (x + z)).sin()
        + 0.054 * (a * 4. * x).sin() * (a * 3. * z).cos()
}
pub fn ground(x: f32, z: f32) -> Result<Geometry> {
    ground_grid(x, z, 56)
}
pub fn ground_grid(x: f32, z: f32, subdivisions: u32) -> Result<Geometry> {
    Ok(Geometry::surface(subdivisions, subdivisions, |u, v| {
        let dx = u * SIZE;
        let dz = (1. - v) * SIZE;
        let (a, b) = (x + dx, z + dz);
        let y = height(a, b);
        let n = Vec3::new(y - height(a + 0.03, b), 0.03, y - height(a, b + 0.03)).normalize();
        Vertex::new(Vec3::new(dx, y, dz), n)
    })?)
}
pub struct Plant {
    pub parts: Vec<Object>,
    pub name: &'static str,
    pub size: f32,
    pub sway: f32,
    pub yaw: Quat,
    pub phase: f32,
}
impl Plant {
    pub fn pose(&self, origin: Vec3, rng: &mut Rng) -> (Vec3, f32, Quat, Vec3) {
        let mut p = origin + Vec3::new(rng.f32() * SIZE, 0., rng.f32() * SIZE);
        // Keep a winding deer trail through the undergrowth.
        let offset = p.x - 1.6 * (p.z * 0.32).sin();
        let width = if self.sway > 0. { 1.65 } else { 0.57 };
        if offset.abs() < width {
            p.x += offset.signum() * width;
        }
        p.y = height(p.x, p.z);
        let phase = p.x * 0.37 + p.z * 0.21 + rng.f32();
        let yaw = Quat::from_rotation_y(rng.f32() * TAU);
        let scale = Vec3::new(1., rng.range(0.82, 1.19), 1.) * rng.range(0.52, 1.36) * self.size;
        (p, phase, yaw, scale)
    }
}
pub struct Plot {
    pub tile: Object,
    pub rock: Object,
    pub distant: [horizon::Grove; 8],
    pub litter: Object,
    pub cell: [i32; 2],
    pub plants: Vec<Plant>,
}
impl Plot {
    pub fn add(
        &mut self,
        scene: &mut Scene,
        name: &'static str,
        meshes: &[Mesh],
        size: f32,
        sway: f32,
    ) {
        let mut parts = Vec::with_capacity(meshes.len());
        for mesh in meshes {
            parts.push(scene.add(name).with(mesh.clone()).id());
        }
        self.plants.push(Plant {
            parts,
            name,
            size,
            sway,
            yaw: Quat::IDENTITY,
            phase: 0.,
        });
    }
    pub fn place(&mut self, scene: &mut Scene, cell: [i32; 2]) -> Result<()> {
        self.cell = cell;
        let [x, z] = cell;
        for (grove, [dx, dz]) in self.distant.iter().zip(horizon::NEIGHBOURS) {
            grove.place(scene, [x + dx * SIDE, z + dz * SIDE], &self.plants)?;
        }
        let origin = Vec3::new(x as f32 * SIZE, 0., z as f32 * SIZE);
        scene.transform_mut(self.tile)?.position = origin;
        scene.transform_mut(self.litter)?.position = origin;
        let mut rng = Rng::cell(cell);
        let mut rock_seed = Rng(rng.0 ^ 0x92be);
        let mut rock = origin + Vec3::new(rock_seed.range(2., 10.), 0., rock_seed.range(2., 10.));
        let scale = rock_seed.range(0.42, 1.32);
        let trail = 1.6 * (rock.z * 0.32).sin();
        if (rock.x - trail).abs() < 3.2 {
            rock.x = trail + (rock.x - trail).signum() * 3.2;
        }
        rock.y = height(rock.x, rock.z);
        let tr = scene.transform_mut(self.rock)?;
        tr.position = rock;
        tr.scale = Vec3::new(1.0, rock_seed.range(0.5, 1.15), rock_seed.range(0.67, 1.3)) * scale;
        tr.rotation = Quat::from_rotation_y(rock_seed.f32() * TAU);
        // Stones come last. Keep their clusters clear of fungi and ant nests,
        // without changing the seed sequence for the rest of the plot.
        let mut protected = [(Vec3::ZERO, 0.); 4];
        let mut used = 0;
        for plant in &mut self.plants {
            let (mut p, phase, yaw, scale) = plant.pose(origin, &mut rng);
            plant.phase = phase;
            plant.yaw = yaw;
            if matches!(plant.name, "stems" | "anthill") && used < protected.len() {
                protected[used] = (p, scale.x * if plant.name == "stems" { 0.58 } else { 0.82 });
                used += 1;
            }
            if plant.name == "stones" {
                let mut candidates = Rng(rng.0 ^ 0x51ac);
                for _ in 0..12 {
                    if protected[..used].iter().all(|&(other, r)| {
                        let delta = p - other;
                        delta.x * delta.x + delta.z * delta.z > (r + scale.x * 0.8).powi(2)
                    }) {
                        break;
                    }
                    p = origin
                        + Vec3::new(
                            candidates.range(1., SIZE - 1.),
                            0.,
                            candidates.range(1., SIZE - 1.),
                        );
                }
                p.y = height(p.x, p.z);
            }
            for &id in &plant.parts {
                let tr = scene.transform_mut(id)?;
                tr.position = p;
                tr.rotation = plant.yaw;
                tr.scale = scale;
            }
        }
        Ok(())
    }
}
#[derive(Clone, Copy)]
pub struct FarSoil;
pub fn stream(world: &mut GardenWorld, eye: Vec3) -> Result<bool> {
    let ridge = Vec3::new(eye.x, 0., eye.z);
    if world.scene.transform(world.ridge)?.position != ridge {
        world.scene.transform_mut(world.ridge)?.position = ridge;
    }
    let center = [(eye.x / SIZE).floor() as i32, (eye.z / SIZE).floor() as i32];
    if center == world.center {
        return Ok(false);
    }
    world.scene.animate::<FarSoil>(|_, tr, _| {
        tr.position.x = center[0] as f32 * SIZE;
        tr.position.z = center[1] as f32 * SIZE;
    });
    for plot in &mut world.plots {
        let mut cell = plot.cell;
        for i in 0..2 {
            let low = center[i] - SIDE / 2;
            cell[i] = low + (cell[i] - low).rem_euclid(SIDE);
        }
        if cell != plot.cell {
            plot.place(&mut world.scene, cell)?;
        }
    }
    world.center = center;
    Ok(true)
}
/// Keep the material and mesh handles stable between benchmark rows, including
/// the RNG state following tree generation so the undergrowth stays identical.
pub fn tree_library(rng: &mut Rng, cluster: Option<u32>) -> Result<Vec<Vec<Mesh>>> {
    static TREES: std::sync::OnceLock<(Vec<Vec<Mesh>>, u64)> = std::sync::OnceLock::new();
    let cache = cluster == Some(vela::clusters::CLUSTER_TRIANGLES);
    if cache && let Some((trees, next)) = TREES.get() {
        rng.0 = *next;
        return Ok(trees.clone());
    }
    let mut trees = Vec::with_capacity(12);
    for i in 0..12 {
        trees.push(tree(i, rng, cluster)?);
    }
    if cache {
        TREES.get_or_init(|| (trees.clone(), rng.0));
    }
    Ok(trees)
}
pub fn build_world_with(
    preset_index: usize,
    light_count: usize,
    cluster: Option<u32>,
) -> Result<GardenWorld> {
    let preset_index = preset_index.min(2);
    let patches = PRESETS[preset_index].patches;
    let mut scene = Scene::new();
    let count = (SIDE * SIDE) as usize;
    const TREES: usize = 9;
    const OUTER_MESHES: usize = horizon::NEIGHBOURS.len() * (1 + TREES * 3);
    scene.reserve(count * (patches + 88 + OUTER_MESHES) + light_count + 6);
    let mut rng = Rng(0xbad5eed);
    let virtual_cluster = cluster;
    let bedrock = super::bedrock::Bedrock::shared(cluster)?;
    let trees = tree_library(&mut rng, cluster)?;
    let mut crown_tiers = vela::store::KeyMap::with_capacity_and_hasher(
        trees.len() * 2 * (1 + SHADE_ERRORS.len()),
        Default::default(),
    );
    let mut dag_groups = bedrock.groups;
    let mut dag_levels = bedrock.levels;
    for tree in &trees {
        for part in &tree[1..3] {
            crown_tiers.insert(part.geometry.key(), 1);
            for (i, (_, geometry)) in part.lods().enumerate() {
                crown_tiers.insert(geometry.key(), 2 << i);
            }
        }
        for part in tree {
            if let Some(dag) = part.geometry.dag() {
                dag_groups += dag.groups.len();
                dag_levels = dag_levels.max(dag.max_lod + 1);
            }
        }
    }
    let cluster = None;
    let mut grass_types = Vec::with_capacity(6);
    for (i, col) in [
        [0.08, 0.17, 0.017],
        [0.22, 0.32, 0.043],
        [0.36, 0.28, 0.083],
        [0.11, 0.25, 0.036],
        [0.066, 0.21, 0.039],
        [0.17, 0.32, 0.027],
    ]
    .into_iter()
    .enumerate()
    {
        let cards = if i >= 4 { Cards::Fern } else { Cards::Leaf };
        grass_types.push(
            grass(&mut rng, i >= 4)
                .card_mesh(col, cards, Layer::Ground)?
                .as_static(),
        );
    }
    let debris = debris(&mut rng, cluster)?;
    // Leaf litter follows the same four terrain quadrants as the ground.
    let mut litter = Vec::with_capacity(4);
    let mut seeds = Rng(0x71ee);
    for i in 0..4 {
        let mut shape = Shape::new(7200);
        let x = (i % 2) as f32 * SIZE;
        let z = (i / 2) as f32 * SIZE;
        for _ in 0..1800 {
            let a = seeds.f32() * SIZE;
            let b = seeds.f32() * SIZE;
            let dir = radial(seeds.f32() * TAU) * seeds.range(0.06, 0.17);
            let start = height(x + a, z + b);
            let end = height(x + a + dir.x, z + b + dir.z);
            shape.leaf(
                Vec3::new(a, start + 0.009, b),
                dir + Vec3::Y * (end - start),
                seeds.range(0.017, 0.052),
            );
        }
        litter.push(
            shape
                .card_mesh([0.31, 0.132, 0.026], Cards::Leaf, Layer::Ground)?
                .as_static(),
        );
    }
    let proxies = trees
        .iter()
        .map(|tree| horizon::proxy(tree))
        .collect::<Result<Vec<_>>>()?;
    let soils = horizon::soils(bedrock.surfaces[0].0.material)?;
    let mut plots = Vec::with_capacity(count);
    let mut stats = WorldStats {
        static_meshes: 0,
        movable_meshes: 0,
        local_lights: light_count,
    };
    for x in -SIDE / 2..SIDE / 2 {
        for z in -SIDE / 2..SIDE / 2 {
            let quadrant = (x.rem_euclid(2) + 2 * z.rem_euclid(2)) as usize;
            let (floor, stone) = &bedrock.surfaces[quadrant];
            let leaves = scene
                .add("fallen leaves")
                .with(litter[quadrant].clone())
                .id();
            let tile = scene.add("humus").with(floor.clone()).id();
            let mut plot = Plot {
                tile,
                rock: scene.add("granite").with(stone.clone()).id(),
                distant: std::array::from_fn(|_| horizon::Grove {
                    soil: scene.add("outer soil").with(soils[quadrant].clone()).id(),
                    trees: Vec::with_capacity(TREES),
                }),
                litter: leaves,
                cell: [x, z],
                plants: Vec::with_capacity(patches + 46),
            };
            // Keep wind-animated rows adjacent. Interleaving static proxies
            // would make the instance uploader coalesce them into dirty runs.
            let mut kinds = [0; TREES];
            for (i, slot) in kinds.iter_mut().enumerate() {
                let kind = rng.next_u64() as usize % trees.len();
                *slot = kind;
                let size = if i < 2 { 0.31 } else { 1. };
                plot.add(
                    &mut scene,
                    ["spruce", "birch", "oak"][kind % 3],
                    &trees[kind],
                    size,
                    rng.range(0.006, 0.017),
                );
                stats.movable_meshes += trees[kind].len();
            }
            for grove in &mut plot.distant {
                for kind in kinds {
                    grove.trees.push(std::array::from_fn(|part| {
                        scene
                            .add("distant tree")
                            .with(proxies[kind][part].clone())
                            .id()
                    }));
                }
            }
            for i in 0..patches {
                let grass = &grass_types[rng.next_u64() as usize % if i % 7 == 0 { 6 } else { 4 }];
                plot.add(&mut scene, "herbs", std::slice::from_ref(grass), 1., 0.);
            }
            for (i, (name, mesh)) in debris.iter().enumerate() {
                let copies = match i {
                    0 | 1 => 1,
                    2 => usize::from(rng.f32() < 0.18),
                    3 => 3,
                    4 | 8 => 0,
                    7 => 3,
                    9 => 4,
                    5 => 8,
                    _ => 10,
                };
                for _ in 0..copies {
                    plot.add(&mut scene, name, std::slice::from_ref(mesh), 1., 0.);
                    if matches!(i, 3 | 7)
                        && let Some(group) = plot.plants.last_mut()
                    {
                        group.parts.reserve(1);
                        group.parts.push(
                            scene
                                .add(debris[i + 1].0)
                                .with(debris[i + 1].1.clone())
                                .id(),
                        );
                    }
                }
            }
            stats.static_meshes += 3
                + OUTER_MESHES
                + plot
                    .plants
                    .iter()
                    .filter(|p| p.sway == 0.)
                    .map(|p| p.parts.len())
                    .sum::<usize>();
            plot.place(&mut scene, [x, z])?;
            plots.push(plot);
        }
    }
    for _ in 0..light_count {
        let p = Vec3::new(
            rng.range(-54., 54.),
            rng.range(0.3, 3.),
            rng.range(-54., 54.),
        );
        scene
            .add("firefly")
            .at(p.x, p.y, p.z)
            .with(LocalLight::point(Vec3::new(0.24, 0.32, 0.036), 1.25))
            .with(Firefly(p));
    }
    let ridge_mesh = horizon::ridge(virtual_cluster)?;
    if let Some(dag) = ridge_mesh.geometry.dag() {
        dag_groups += dag.groups.len();
        dag_levels = dag_levels.max(dag.max_lod + 1);
    }
    let ridge = scene.add("mountains").with(ridge_mesh).id();
    stats.movable_meshes += 1;
    let floor = Mesh::new(
        Geometry::box_geometry(500., 0.2, 500.)?,
        Material {
            color: Vec3::new(0.049, 0.082, 0.02),
            roughness: 1.,
            metalness: 0.,
            emissive: Vec3::ZERO,
        },
    )
    .with_shadows(false);
    scene
        .add("far soil")
        .at(0., -1.3, 0.)
        .with(floor)
        .with(FarSoil);
    stats.movable_meshes += 1;
    let camera = scene
        .add("camera")
        .at(0., START.y, 0.)
        .with(Camera::perspective(68., 0.055, 265.))
        .id();
    let sun_azimuth = -0.92;
    let sun_elevation = 0.82;
    let sun = sun_from_angles(sun_azimuth, sun_elevation);
    scene.background = sun.sky;
    let sun_object = scene
        .add("sun")
        .with(DirectionalLight::new(sun.radiance, 1.).with_source_radius(sun.source_radius))
        .id();
    scene
        .add("sky")
        .with(HemisphereLight::new(sun.sky, sun.ground, 1.));
    place_sun(&mut scene, sun_object, &sun);
    scene.update_world();
    Ok(GardenWorld {
        dag_groups,
        dag_levels,
        crown_tiers,
        virtualized: bedrock.groups > 0,
        scene,
        camera,
        sun,
        sun_object,
        sun_azimuth,
        sun_elevation,
        time: 0.,
        preset_index,
        stats,
        plots,
        ridge,
        center: [0, 0],
    })
}
#[derive(Clone, Copy)]
pub struct Firefly(pub Vec3);
pub fn step_world(world: &mut GardenWorld, dt: f32, move_sun: bool) {
    world.time += dt;
    let t = world.time;
    for plot in &world.plots {
        for tree in plot.plants.iter().take_while(|p| p.sway > 0.) {
            let a = t * 1.72 + tree.phase;
            let bend = tree.sway
                * (a.sin() + 0.43 * (a * 2.35).sin() + 0.57 * (t * 0.72 + tree.phase * 0.35).cos());
            for (i, &id) in tree.parts.iter().enumerate() {
                if let Ok(tr) = world.scene.transform_mut(id) {
                    tr.rotation = Quat::from_rotation_z(
                        bend * (1. + if i < 3 { i as f32 * 0.13 } else { 0. }),
                    ) * Quat::from_rotation_x(0.45 * tree.sway * (a * 1.43).cos())
                        * tree.yaw;
                }
            }
        }
    }
    let [x, z] = world.center;
    world.scene.animate::<Firefly>(|_, tr, m| {
        let p = m.0;
        let wrap = |v: f32, c: i32| {
            let base = c as f32 * SIZE;
            (v - base + 54.).rem_euclid(108.) + base - 54.
        };
        tr.position = Vec3::new(
            wrap(p.x, x) + (t + p.z).sin(),
            p.y + 0.28 * (t + p.x).cos(),
            wrap(p.z, z) + (t + p.y).sin(),
        );
    });
    if move_sun {
        world.sun_azimuth = (world.sun_azimuth + dt * 0.18) % TAU;
        world.sun = sun_from_angles(world.sun_azimuth, world.sun_elevation);
        place_sun(&mut world.scene, world.sun_object, &world.sun);
    }
}
