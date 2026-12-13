//! cargo run --release --features devtools --example atom
//! Complete first-principles Time-Dependent Kohn-Sham (TDDFT) & Nuclear N-body atom simulation:
//! - Persistent multi-core worker pool saturating all hardware CPU threads
//! - 64³ (262,144-voxel) symplectic 3D Kohn-Sham Schrödinger PDE (-1/2 ∇² + V_KS) in Hartree atomic units
//! - Startup Coulombic SCF + Gram-Schmidt Pauli exclusion + 64³ Hartree-Poisson + Dirac-Slater exchange
//! - 14,336 live, individually simulated 3D Electron Scene objects (De Broglie–Bohm + Nelson + Metropolis)
//! - 84-nucleon (Krypton-84: 36p + 48n) Yukawa strong-force + Coulomb + Hellmann-Feynman N-body core
pub mod common;
#[path = "devtools/host.rs"]
pub mod host;
#[path = "atom_sim/pool.rs"]
pub mod pool;
#[path = "atom_sim/tddft.rs"]
pub mod tddft;

use common::{Garden, Spin};
use pool::*;
use std::{
    f32::consts::{PI, TAU},
    num::NonZero,
    thread,
    time::Duration,
};
use tddft::*;
use vela::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct Electron {
    pub index: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Nucleon {
    pub is_proton: bool,
    pub index: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct AtomRig;

#[inline]
pub fn push_octahedron(vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>, radius: f32) {
    const FACES: [[u32; 3]; 8] = [
        [0, 2, 4],
        [1, 4, 2],
        [1, 2, 5],
        [0, 5, 2],
        [0, 4, 3],
        [1, 3, 4],
        [1, 5, 3],
        [0, 3, 5],
    ];
    let base = vertices.len() as u32;
    for dir in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y, Vec3::Z, -Vec3::Z] {
        vertices.push(Vertex::new(dir * radius, dir));
    }
    for [a, b, c] in FACES {
        indices.extend([base + a, base + b, base + c]);
    }
}

#[inline]
pub fn push_tetrahedron(vertices: &mut Vec<Vertex>, indices: &mut Vec<u32>, radius: f32) {
    const S: f32 = 0.577_350_26;
    const CORNERS: [Vec3; 4] = [
        Vec3::new(S, S, S),
        Vec3::new(S, -S, -S),
        Vec3::new(-S, S, -S),
        Vec3::new(-S, -S, S),
    ];
    const FACES: [[u32; 3]; 4] = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
    let base = vertices.len() as u32;
    for dir in CORNERS {
        vertices.push(Vertex::new(dir * radius, dir));
    }
    for [a, b, c] in FACES {
        indices.extend([base + a, base + b, base + c]);
    }
}

#[inline]
pub fn electron_material(positive: bool, norm_density: f32) -> (Vec3, Vec3) {
    let d = norm_density.clamp(0.0, 1.0);
    let core = d.sqrt();
    if positive {
        let color = Vec3::new(0.06, 0.30, 0.90).lerp(Vec3::new(0.42, 0.90, 1.00), core);
        let emission = Vec3::new(0.008, 0.028, 0.095).lerp(Vec3::new(0.11, 0.30, 0.56), d);
        (color, emission)
    } else {
        let color = Vec3::new(0.18, 0.62, 0.16).lerp(Vec3::new(0.80, 1.00, 0.26), core);
        let emission = Vec3::new(0.010, 0.038, 0.010).lerp(Vec3::new(0.16, 0.32, 0.05), d);
        (color, emission)
    }
}

/// System 5 (Update 0): Synchronizes all 14,420+ live simulated Scene objects every frame.
pub fn step_scene_sync(world: &mut World) {
    let t = world.time.elapsed().as_secs_f32();
    let dt = world.time.delta_seconds().clamp(0.0, 0.1);
    let alpha = world.time.alpha().clamp(0.0, 1.0);

    world.scene.animate::<Spin>(|_, tr, s| {
        tr.rotation = (tr.rotation * Quat::from_rotation_y(s.0 * dt)).normalize();
    });
    world.scene.animate::<AtomRig>(|_, tr, _| {
        let yaw = 0.34 * (t * 0.38).sin();
        let pitch = 0.08 + 0.09 * (t * 0.25).cos();
        let roll = 0.04 * (t * 0.29).sin();
        tr.rotation = (Quat::from_rotation_y(yaw)
            * Quat::from_rotation_x(pitch)
            * Quat::from_rotation_z(roll))
        .normalize();
    });

    let World {
        scene, resources, ..
    } = world;
    let Some(atom) = resources.get::<TddftAtom>() else {
        return;
    };

    for b in &atom.nucleons {
        let pos = if b.prev_pos.distance_squared(b.pos) < 0.01 {
            b.prev_pos.lerp(b.pos, alpha)
        } else {
            b.pos
        };
        if let Ok(tr) = scene.transform_mut(b.object) {
            tr.position = pos;
        }
    }

    for shard in &atom.electron_shards {
        for e in shard {
            let pos = if e.prev_world.distance_squared(e.world_pos) < 0.14 {
                e.prev_world.lerp(e.world_pos, alpha)
            } else {
                e.world_pos
            };
            let d = e.density;
            let shimmer = 0.90 + 0.16 * (t * 5.4 + e.phase).sin();
            let radius = (0.020 + 0.021 * d.sqrt()) * shimmer;
            if let Ok(tr) = scene.transform_mut(e.object) {
                tr.position = pos;
                tr.scale = Vec3::splat(radius);
            }
            if let Some(mesh) = scene.get_mut::<Mesh>(e.object) {
                let (color, emission) = electron_material(e.gauge_psi >= 0.0, d);
                mesh.material.color = color;
                mesh.material.emission = emission * shimmer;
                mesh.layers = if e.shadow_caster && d > 0.14 { 1 } else { 2 };
            }
        }
    }
}

pub struct TddftAtomPlugin;
impl Plugin for TddftAtomPlugin {
    fn build(self, app: &mut App) {
        app.add_system_at(Stage::FixedUpdate, -30, step_yukawa_nucleus);
        app.add_system_at(Stage::FixedUpdate, -20, step_kohn_sham_fields);
        app.add_system_at(Stage::FixedUpdate, -10, step_schrodinger_fdtd);
        app.add_system_at(Stage::FixedUpdate, 0, step_quantum_electrons);
        app.add_system_at(Stage::Update, 0, step_scene_sync);
    }
}

fn main() -> anyhow::Result<()> {
    let mut app = App::with_schedule(Schedule::new(
        Duration::from_secs_f64(1.0 / 60.0),
        Duration::from_millis(250),
        6,
    ));
    let light = Light {
        direction: Vec3::new(-0.46, 0.76, 0.46).normalize(),
        radiance: Vec3::new(4.9, 4.8, 4.6),
        sky: Vec3::new(0.14, 0.22, 0.40),
        ground: Vec3::new(0.03, 0.05, 0.09),
    };

    let threads = thread::available_parallelism()
        .map(NonZero::get)
        .unwrap_or(4)
        .clamp(1, 32);
    let mut atom_state = TddftAtom::new(threads);
    let workers = atom_state.pool.count;
    atom_state.converge_scf();

    let (camera, sun) = {
        let scene = &mut app.world.scene;
        scene.reserve(ELECTRON_COUNT + NUCLEON_COUNT + 16);

        let camera = scene
            .add("camera")
            .at(0.18, 1.05, 8.85)
            .look_at(Vec3::ZERO)
            .with(Camera::perspective(40_f32.to_radians(), 0.1, 80.0))
            .id();

        let sun_pos = light.direction * 10.0;
        let mut sun_cam = Camera::orthographic(6.8, 0.5, 20.0);
        sun_cam.layers = 1;
        let sun = scene
            .add("sun")
            .at(sun_pos.x, sun_pos.y, sun_pos.z)
            .look_at(Vec3::ZERO)
            .with(sun_cam)
            .id();

        let rig = scene.add("atom").with(AtomRig).id();

        let nucleus = scene.child(rig, "nucleus")?.with(Spin(0.26)).id();
        let fine_nuc = Geometry::sphere(1.0, 14)?;
        let coarse_nuc = Geometry::sphere(1.0, 7)?;
        let mut core_glow = Mesh::new(
            Geometry::sphere(1.0, 12)?,
            Material {
                color: Vec3::new(1.0, 0.30, 0.08),
                emission: Vec3::new(1.10, 0.25, 0.05),
                roughness: 0.35,
                metallic: 0.1,
            },
        );
        core_glow.layers = 2;
        scene
            .child(nucleus, "nuclear-core")?
            .scale(Vec3::splat(0.048))
            .with(core_glow);

        let mut rng = Rng::new(0xA704_2026_1370_5309);
        let golden = PI * (3.0 - 5.0_f32.sqrt());
        for i in 0..NUCLEON_COUNT {
            let shell = ((i as f32 + 0.5) / NUCLEON_COUNT as f32).cbrt();
            let y = 1.0 - (2.0 * ((i * 11) % NUCLEON_COUNT) as f32 + 1.0) / NUCLEON_COUNT as f32;
            let r_xy = (1.0 - y * y).max(0.0).sqrt();
            let (s, c) = (golden * i as f32).sin_cos();
            let pos = Vec3::new(r_xy * c, y, r_xy * s) * (0.042 + 0.102 * shell);
            let is_proton = i < PROTON_COUNT;
            let (name, color, emission, metallic) = if is_proton {
                (
                    "proton",
                    Vec3::new(0.98, 0.16, 0.05),
                    Vec3::new(0.56, 0.08, 0.02),
                    0.15,
                )
            } else {
                (
                    "neutron",
                    Vec3::new(0.42, 0.68, 1.00),
                    Vec3::new(0.08, 0.16, 0.36),
                    0.34,
                )
            };
            let mesh = Mesh::new(
                fine_nuc.clone(),
                Material {
                    color,
                    emission,
                    roughness: 0.25,
                    metallic,
                },
            )
            .with_lod(coarse_nuc.clone(), 0.06)?;
            let id = scene
                .child(nucleus, name)?
                .at(pos.x, pos.y, pos.z)
                .scale(Vec3::splat(0.033))
                .with(mesh)
                .with(Nucleon {
                    is_proton,
                    index: i,
                })
                .id();
            atom_state.nucleons.push(NucleonBody {
                object: id,
                prev_pos: pos,
                pos,
                vel: rng.unit_dir() * 0.08,
                force: Vec3::ZERO,
                is_proton,
            });
        }

        let cloud = scene.child(rig, "electron-cloud")?.id();
        let (mut ov, mut oi) = (Vec::with_capacity(6), Vec::with_capacity(24));
        push_octahedron(&mut ov, &mut oi, 1.0);
        let oct_geo = Geometry::new(ov, oi)?;
        let (mut tv, mut ti) = (Vec::with_capacity(4), Vec::with_capacity(12));
        push_tetrahedron(&mut tv, &mut ti, 1.15);
        let tet_geo = Geometry::new(tv, ti)?;

        let dx = (2.0 * BOHR_HALF) / (GRID - 1) as f32;
        let inv_dx = 1.0 / dx;
        let inv_peak = 1.0 / atom_state.vis_peak.max(1e-9);

        for i in 0..ELECTRON_COUNT {
            let mut pos_bohr = Vec3::new(0.0, 8.0, -8.0);
            for _ in 0..512 {
                let cand_r = 0.55 + (BOHR_MAX - 0.55) * rng.f32().powf(0.58);
                let cand = rng.unit_dir() * cand_r;
                if in_cutaway(cand) {
                    continue;
                }
                let nd = (sample_scalar_trilinear(cand, inv_dx, &atom_state.vis_rho) * inv_peak)
                    .clamp(0.0, 1.0);
                if nd > 0.024 && rng.f32() <= nd.powf(0.62) {
                    pos_bohr = cand;
                    break;
                }
            }
            let d = (sample_scalar_trilinear(pos_bohr, inv_dx, &atom_state.vis_rho) * inv_peak)
                .clamp(0.0, 1.0);
            let gp = sample_scalar_trilinear(pos_bohr, inv_dx, &atom_state.gauge_field);
            let world_pos = bohr_to_world(pos_bohr);
            let (color, emission) = electron_material(gp >= 0.0, d);
            let shadow_caster = (i & 1) == 0;
            let mut mesh = Mesh::new(
                oct_geo.clone(),
                Material {
                    color,
                    emission,
                    roughness: 0.42,
                    metallic: 0.05,
                },
            )
            .with_lod(tet_geo.clone(), 0.42)?;
            mesh.layers = if shadow_caster && d > 0.14 { 1 } else { 2 };
            let radius = 0.020 + 0.021 * d.sqrt();
            let id = scene
                .child(cloud, "electron")?
                .at(world_pos.x, world_pos.y, world_pos.z)
                .scale(Vec3::splat(radius))
                .rotate(Quat::from_rotation_y(rng.f32() * TAU))
                .with(mesh)
                .with(Electron { index: i })
                .id();
            let sub_seed = rng.next_u64() ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            atom_state.electron_shards[i % workers].push(ElectronState {
                object: id,
                prev_world: world_pos,
                pos_bohr,
                world_pos,
                vel_bohr: Vec3::ZERO,
                density: d,
                gauge_psi: gp,
                phase: rng.f32() * TAU,
                rng: Rng::new(sub_seed),
                shadow_caster,
            });
        }

        (camera, sun)
    };

    app.world.resources.insert(atom_state);
    app.add_plugin(TddftAtomPlugin);

    let garden = Garden {
        app,
        camera,
        sun,
        light,
        view: RenderList::new(),
        shadows: RenderList::new(),
    };
    host::run("Atom · First-Principles TDDFT & Nuclear Simulation", garden)
}
