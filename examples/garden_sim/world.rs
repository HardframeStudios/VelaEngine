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
    pub canopy: horizon::Canopy,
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
    build_world_with(
        preset_index,
        light_count,
        None,
        Camera::default().lod_pixels,
    )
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
    let el = elevation.clamp(0.015, 1.42);
    let (se, ce) = el.sin_cos();
    let (sa, ca) = azimuth.sin_cos();
    SunLight {
        direction: Vec3::new(ce * ca, se, ce * sa).normalize(),
        radiance: Vec3::new(9.3, 3.35, 1.12),
        sky: Vec3::new(0.246, 0.188, 0.33),
        ground: Vec3::new(0.113, 0.065, 0.058),
        source_radius: SUN_RADIUS,
    }
}

pub const SIZE: f32 = 12.;
pub const SIDE: i32 = 14;
pub const START: Vec3 = Vec3::new(0., 1.46, 0.);
pub const START_PITCH: f32 = -0.024;
pub const SUN_AZIMUTH: f32 = -1.51;
pub const SUN_ELEVATION: f32 = 0.062;
pub const SUN_RADIUS: f32 = 0.014;
pub const SHAFT_INTENSITY: f32 = 0.47;
/// Keep the low sun in frame during the recorded flight over the canopy.
pub fn flight_pitch(altitude: f32) -> f32 {
    START_PITCH + altitude * 0.0016
}
/// The outermost tile row can wrap only beyond the end of the sky fade.
pub const HORIZON: f32 = horizon::RADIUS as f32 * horizon::TILE;
pub fn height(x: f32, z: f32) -> f32 {
    let a = PI / SIZE;
    let trail = trail_center(z);
    let bank = (1.04 - (a * (x - trail)).cos()).sqrt() - 0.2;
    bank * (0.85 + 0.38 * (a * (x + z)).sin())
        + 0.46 * (a * x).sin() * (a * z).cos()
        + 0.18 * (a * (x + z)).sin()
        + 0.072 * (a * 4. * x).sin() * (a * 3. * z).cos()
}
pub fn trail_center(z: f32) -> f32 {
    let a = PI * z / SIZE;
    (2. * a).sin() - 0.62 * a.sin() + 0.48 * ((a * 3.).cos() - 1.)
}
pub fn ground(x: f32, z: f32) -> Result<Geometry> {
    ground_grid(x, z, 56)
}
pub fn ground_grid(x: f32, z: f32, subdivisions: u32) -> Result<Geometry> {
    // A coarse edge can fall between samples on the adjacent finer grid.
    // Turn the extra perimeter row down into a skirt so no sky leaks through.
    let skirt = (1..56).contains(&subdivisions);
    let steps = subdivisions + if skirt { 2 } else { 0 };
    Ok(Geometry::surface(steps, steps, |u, v| {
        let coord = |t: f32| {
            let f = if skirt {
                (t * steps as f32 - 1.) / subdivisions as f32
            } else {
                t
            };
            f.clamp(0., 1.) * SIZE
        };
        let dx = coord(u);
        let dz = coord(1. - v);
        let (a, b) = (x + dx, z + dz);
        let y = height(a, b);
        let n = Vec3::new(y - height(a + 0.03, b), 0.03, y - height(a, b + 0.03)).normalize();
        let border = skirt && (u == 0. || v == 0. || u == 1. || v == 1.);
        Vertex::new(Vec3::new(dx, if border { y - 0.18 } else { y }, dz), n)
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
        let offset = p.x - trail_center(p.z);
        let width = match self.name {
            "herbs" => 1.43 + 0.23 * (p.z * 1.5).sin(),
            "stones" | "sticks" => 0.,
            "stems" | "stump" | "snag" => 1.37,
            _ if self.sway > 0. => 1.65,
            _ => 0.57,
        };
        if offset.abs() < width {
            p.x += offset.signum() * width;
        }
        p.y = height(p.x, p.z);
        let phase = p.x * 0.37 + p.z * 0.21 + rng.f32();
        let yaw = Quat::from_rotation_y(rng.f32() * TAU);
        let mut scale =
            Vec3::new(1., rng.range(0.82, 1.19), 1.) * rng.range(0.52, 1.36) * self.size;
        if self.sway > 0. {
            // A strip of younger growth lets low light reach the path. World
            // coordinates keep its irregular margins fixed across plot swaps.
            let across = p.x + p.z * (SUN_AZIMUTH + PI * 0.5).tan();
            let bank = horizon::noise(p.x * 0.22, p.z * 0.13);
            let edge = ((across.abs() + 2.9 * bank - 5.) / 3.).clamp(0., 1.);
            let reach = ((p.z + 182.) / 52.).clamp(0., 1.) * (-p.z / 4.).clamp(0., 1.);
            // As the sunbeam climbs above the forest floor, allow taller
            // trees beneath it instead of cutting a straight corridor.
            let clearance = ((-p.z - 12.) * 0.002).clamp(0., 0.32);
            scale *= 1. - (1. - edge) * reach * (0.93 + 0.058 * bank - clearance);
        } else if self.name == "herbs" {
            let wet = horizon::noise(p.x * 0.54, p.z * 0.54);
            scale.y *= 0.51 + wet * 0.94;
            scale.x *= 1.12;
            scale.z *= 1.12;
        } else if self.name == "stems" {
            scale *= 0.43;
        }
        (p, phase, yaw, scale)
    }
}
pub struct Plot {
    pub tile: Object,
    pub rock: Object,
    pub distant: [horizon::Grove; 8],
    pub litter: Object,
    pub verge: Option<[Object; 6]>,
    pub cell: [i32; 2],
    pub plants: Vec<Plant>,
    pub wind_active: bool,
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
        self.wind_active = false;
        let [x, z] = cell;
        for (grove, [dx, dz]) in self.distant.iter().zip(horizon::NEIGHBOURS) {
            grove.place(scene, [x + dx * SIDE, z + dz * SIDE], &self.plants)?;
        }
        let origin = Vec3::new(x as f32 * SIZE, 0., z as f32 * SIZE);
        scene.transform_mut(self.tile)?.position = origin;
        scene.transform_mut(self.litter)?.position = origin;
        // Only one column owns the path. Wrapping that column in X must not
        // carry the verge away from the world-space valley it follows.
        if let Some(verge) = self.verge {
            for id in verge {
                scene.transform_mut(id)?.position = Vec3::Z * origin.z;
            }
        }
        let mut rng = Rng::cell(cell);
        let mut rock_seed = Rng(rng.0 ^ 0x92be);
        let mut rock = origin + Vec3::new(rock_seed.range(2., 10.), 0., rock_seed.range(2., 10.));
        let size = rock_seed.range(0.39, 1.18);
        let trail = trail_center(rock.z);
        // Displace outcrops out of the trail without lining them up in rows.
        let margin = 2.5 + 2.2 * horizon::noise(rock.x * 0.7, rock.z * 0.31);
        if (rock.x - trail).abs() < margin {
            rock.x = trail + (rock.x - trail).signum() * margin;
        }
        rock.y = height(rock.x, rock.z);
        let scale = size * (0.53 + 0.47 * ((rock.x - trail).abs() - 2.).clamp(0., 1.));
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
pub fn stream(world: &mut GardenWorld, eye: Vec3) -> Result<bool> {
    world.canopy.stream(&mut world.scene, eye)?;
    let center = [(eye.x / SIZE).floor() as i32, (eye.z / SIZE).floor() as i32];
    if center == world.center {
        return Ok(false);
    }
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
    // Grow the trees in order, then build their virtual geometry side by side: 28
    // small DAGs took 180 of the 210 ms here on one thread.
    let shapes: Vec<_> = (0..12)
        .map(|i| std::sync::Mutex::new(Some(super::flora::tree_shapes(i, rng))))
        .collect();
    let built = vela::workers::parallel_map(shapes.len(), vela::workers::cpu_count(), |i| {
        shapes[i]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
            .map(|shapes| shapes.build(cluster))
    });
    let mut trees = Vec::with_capacity(built.len());
    for tree in built.into_iter().flatten() {
        trees.push(tree?);
    }
    if cache {
        TREES.get_or_init(|| (trees.clone(), rng.0));
    }
    Ok(trees)
}
/// Grounded objects for the optional ambient transport head. One little-endian
/// (x, z, footprint radius, height) record per patch, rock or tree trunk.
/// The crown is separate: the weather graph already predicts its sky coverage.
pub fn dump_occluders(path: &str, scale: usize) -> Result<()> {
    use std::io::Write;
    let world = build_world(scale, 0)?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    for plot in &world.plots {
        let roots = plot.plants.iter().filter_map(|plant| plant.parts.first());
        for &id in std::iter::once(&plot.rock).chain(roots) {
            let Some(mesh) = world.scene.get::<Mesh>(id) else {
                anyhow::bail!("missing occluder mesh");
            };
            let t = world.scene.transform(id)?;
            let bounds = mesh.geometry.bounds();
            let center = t.position + t.rotation * (t.scale * bounds.center);
            let half = t.scale * bounds.half_size;
            let radius = (half.x * half.z).sqrt();
            let top = center.y + half.y - height(center.x, center.z);
            let record = [center.x, center.z, radius, top].map(f32::to_le_bytes);
            file.write_all(record.as_flattened())?;
        }
    }
    file.flush()?;
    Ok(())
}

/// Static crown footprint in world metres. Use the same tree geometry and
/// seeded placements as the demo, not a second generator in the NPU lab.
pub fn dump_crowns(path: &str, scale: usize) -> Result<()> {
    use std::io::Write;
    let world = build_world(scale, 0)?;
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    for plot in &world.plots {
        for tree in plot.plants.iter().take_while(|p| p.sway > 0.) {
            let Some(&id) = tree.parts.get(1) else {
                anyhow::bail!("missing crown");
            };
            let Some(mesh) = world.scene.get::<Mesh>(id) else {
                anyhow::bail!("missing crown mesh");
            };
            let t = world.scene.transform(id)?;
            let bounds = mesh.geometry.bounds();
            let center = t.position + t.rotation * (t.scale * bounds.center);
            let half = t.scale * bounds.half_size;
            let radius = (half.x * half.z).sqrt();
            writeln!(
                file,
                "{} {} {} {} {}",
                center.x, center.z, radius, t.position.x, t.position.z
            )?;
        }
    }
    file.flush()?;
    Ok(())
}

pub fn build_world_with(
    preset_index: usize,
    light_count: usize,
    cluster: Option<u32>,
    lod_pixels: f32,
) -> Result<GardenWorld> {
    let preset_index = preset_index.min(2);
    let patches = PRESETS[preset_index].patches;
    let mut scene = Scene::new();
    let count = (SIDE * SIDE) as usize;
    const TREES: usize = 9;
    const OUTER_MESHES: usize = horizon::NEIGHBOURS.len() * (1 + TREES * 3);
    scene.reserve(count * (patches + 88 + OUTER_MESHES) + horizon::TILES + light_count + 6);
    let mut rng = Rng(0xbad5eed);
    let bedrock = super::bedrock::Bedrock::shared(cluster)?;
    let trees = tree_library(&mut rng, cluster)?;
    let mut crown_tiers = vela::store::KeyMap::with_capacity_and_hasher(
        trees.len() * 2 * (1 + SHADE_ERRORS.len()),
        Default::default(),
    );
    let mut dag_groups = bedrock.groups;
    let mut dag_levels = bedrock.levels;
    for tree in &trees {
        for part in tree.iter().skip(1).take(2) {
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
        [0.062, 0.13, 0.021],
        [0.18, 0.26, 0.051],
        [0.32, 0.25, 0.078],
        [0.089, 0.19, 0.032],
        [0.051, 0.149, 0.033],
        [0.14, 0.23, 0.024],
    ]
    .into_iter()
    .enumerate()
    {
        let cards = if i >= 4 { Cards::Fern } else { Cards::Grass };
        grass_types.push(
            grass(&mut rng, i >= 4)
                .card_mesh(col, cards, Layer::Ground)?
                .with_surface_detail(SurfaceDetail::Foliage)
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
                .with_shadows(false)
                .as_static(),
        );
    }
    let proxies = trees
        .iter()
        .map(|tree| horizon::proxy(tree))
        .collect::<Result<Vec<_>>>()?;
    let soils = horizon::soils(bedrock.surfaces[0].0.material)?;
    let verges = [super::trail::section(0)?, super::trail::section(1)?];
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
                verge: (x == 0).then(|| {
                    let parts = &verges[z.rem_euclid(2) as usize];
                    let names = [
                        "scree",
                        "gravel",
                        "bracken",
                        "stipe",
                        "bentgrass",
                        "panicles",
                    ];
                    std::array::from_fn(|i| scene.add(names[i]).with(parts[i].clone()).id())
                }),
                cell: [x, z],
                plants: Vec::with_capacity(patches + 46),
                wind_active: false,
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
                    rng.range(0.003, 0.01),
                );
                // Only the two sprays sway. Cache the heavy trunk, roots and
                // scaffold in the static shadow layer until the plot moves.
                stats.movable_meshes += 2;
                stats.static_meshes += trees[kind].len() - 2;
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
                + plot.verge.as_ref().map_or(0, |v| v.len())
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
    if light_count > 0 {
        let firefly = Mesh::new(
            Geometry::sphere_geometry(0.023, 6, 4)?,
            Material {
                emissive: Vec3::new(3.8, 5.2, 0.52),
                ..Default::default()
            },
        )
        .with_shadows(false)
        .with_contact_shadows(false);
        stats.movable_meshes += light_count;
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
                .with(firefly.clone())
                .with(Firefly(p));
        }
    }
    let canopy = horizon::Canopy::build(&mut scene, &plots)?;
    stats.static_meshes += horizon::TILES;
    let camera = scene
        .add("camera")
        .at(0., START.y, 0.)
        .with(Camera {
            lod_pixels,
            ..Camera::perspective(61., 0.055, HORIZON)
        })
        .id();
    let sun_azimuth = SUN_AZIMUTH;
    let sun_elevation = SUN_ELEVATION;
    let sun = sun_from_angles(sun_azimuth, sun_elevation);
    scene.background = Vec3::new(0.31, 0.44, 0.70);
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
        canopy,
        center: [0, 0],
    })
}
#[derive(Clone, Copy)]
pub struct Firefly(pub Vec3);
pub fn step_world(world: &mut GardenWorld, dt: f32, move_sun: bool) {
    world.time += dt;
    let t = world.time;
    let eye = world
        .scene
        .transform(world.camera)
        .map_or(START, |tr| tr.position);
    for plot in &mut world.plots {
        // Fade wind before handing off to the stationary horizon proxies.
        // Settle each tree once, then leave its retained instance rows clean.
        let [x, z] = plot.cell;
        let dx = (x as f32 + 0.5) * SIZE - eye.x;
        let dz = (z as f32 + 0.5) * SIZE - eye.z;
        let weight = ((55. - dx.hypot(dz)) / 28.).clamp(0., 1.);
        if weight == 0. && !plot.wind_active {
            continue;
        }
        plot.wind_active = weight > 0.;
        for tree in plot.plants.iter().take_while(|p| p.sway > 0.) {
            let a = t * 1.72 + tree.phase;
            let sway = tree.sway * weight;
            let bend = sway
                * (a.sin() + 0.43 * (a * 2.35).sin() + 0.57 * (t * 0.72 + tree.phase * 0.35).cos());
            let tilt = Quat::from_rotation_x(0.45 * sway * (a * 1.43).cos()) * tree.yaw;
            for (&id, gain) in tree.parts.iter().skip(1).zip([1., 1.26]) {
                if let Ok(tr) = world.scene.transform_mut(id) {
                    tr.rotation = Quat::from_rotation_z(bend * gain) * tilt;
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
