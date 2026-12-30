//! A single procedural rig. The mover is not the pelvis; feet can drive the
//! controller without sending head bob or the suit hose motion into it.
use super::super::skin_errors::SkinErrors;
use anyhow::Result;
use std::{f32::consts::TAU, sync::Arc};
use vela::{
    animation::{
        AnimationLod, BonePalette, Channel, Influence, Interpolation, Joint, Local, Locomotion,
        SurfacePoint,
    },
    gpu::{skinning::*, wgpu as w},
    physics::{Capsule, Character, SpatialWorld},
    prelude::*,
};

pub struct Runner {
    pub graph: Locomotion,
    pub controller: Character,
    pub parts: Vec<(Object, GpuSkin)>,
    pub skin: Skin,
    pub palette: BonePalette,
    pub errors: SkinErrors,
    pub speed: f32,
    pub distance: f32,
}
const HIPS: f32 = 0.94;
fn rig() -> Result<Arc<Skeleton>> {
    let mut joints = Vec::with_capacity(18);
    let mut add = |name: &str, parent, x, y, z| {
        joints.push(Joint {
            name: name.into(),
            parent,
            rest: Local {
                translation: Vec3::new(x, y, z),
                ..Default::default()
            },
        })
    };
    add("mover", None, 0., 0., 0.);
    add("hips", Some(0), 0., HIPS, 0.);
    add("spine", Some(1), 0., 0.07, 0.);
    add("helmet", Some(2), 0., 0.55, 0.);
    for (i, z) in [(4, -1.), (9, 1.)] {
        add("thigh", Some(1), 0., 0., z * 0.112);
        add("shin", Some(i), 0., -0.425, 0.);
        add("foot", Some(i + 1), 0., -0.42, 0.);
        add("upper arm", Some(2), 0., 0.34, z * 0.245);
        add("forearm", Some(i + 3), 0., -0.32, 0.);
    }
    for i in 14..18 {
        add(
            "oxygen hose",
            Some(if i == 14 { 2 } else { i - 1 }),
            if i == 14 { -0.273 } else { 0.115 },
            if i == 14 { 0.146 } else { 0. },
            if i == 14 { 0.167 } else { 0. },
        );
    }
    let mut s = Skeleton::new(joints)?;
    s.weights = vec![0.];
    Ok(Arc::new(s))
}
// Author planted contacts at clip creation, not per frame. During stance
// the ankle travels exactly opposite the mover. During recovery the toe
// sweeps through an arc. Two planar links give the baked local rotations.
fn gait(phase: f32, drive: f32, stride: f32) -> [f32; 4] {
    let run = drive > 0.5;
    let stance = if run { 0.25 } else { 0.5 };
    let cycle = (phase / TAU + 0.25).rem_euclid(1.) - 0.5;
    let bob = if run {
        0.887 + 0.047 * (2. * phase).cos()
    } else {
        0.897 - 0.084 * drive * (2. * phase).cos()
    };
    let height = if drive == 0. {
        0.929 + 0.008 * (phase * 2.).cos()
    } else {
        bob
    };
    let half = stance * 0.5;
    let (x, lift, tilt) = if cycle.abs() <= half {
        (-stride * cycle, 0., 0.)
    } else {
        let u = (cycle - half).rem_euclid(1.) / (1. - stance);
        let a = std::f32::consts::PI * u;
        let arc = a.sin();
        let x = -stride * half * a.cos() - drive * 0.16 * (2. * a).sin();
        let lift = drive * arc * (if run { 0.36 + 0.13 * a.cos() } else { 0.14 });
        (x, lift, -drive * arc * (0.48 + 0.54 * a.cos()))
    };
    let down = height - 0.11 - lift;
    let length = x.hypot(down);
    let (a, b) = (0.425, 0.42);
    let knee = -((length * length - a * a - b * b) / (2. * a * b))
        .clamp(-1., 1.)
        .acos();
    let hip = x.atan2(down) - (b * knee.sin()).atan2(a + b * knee.cos());
    [height, hip, knee, tilt - hip - knee]
}
fn clip(
    name: &str,
    duration: f32,
    speed: f32,
    drive: f32,
    jump: bool,
) -> Result<Arc<AnimationClip>> {
    let times: [f32; 49] = std::array::from_fn(|i| i as f32 * duration / 48.);
    let mut tracks = Vec::with_capacity(19);
    for index in 0..19 {
        let keys = times.map(|t| {
            let phase = TAU * t / duration;
            if index == 0 {
                return Vec4::X * (speed * t);
            }
            if index == 18 {
                return Vec4::X * (phase * 2.).sin();
            }
            let left = index < 9;
            let f = if left { phase } else { phase + TAU / 2. };
            let wave = f.cos();
            let lean = drive * 0.27;
            // Reach the apex around 1.05 s, then extend to meet the ground.
            let tuck = (phase * 0.5).sin();
            let [height, hip, knee, ankle] = if jump {
                let hip = if left {
                    0.47 + 0.98 * tuck
                } else {
                    -0.17 - 0.35 * tuck
                };
                let knee = -0.36 - 0.99 * tuck;
                [HIPS, hip, knee, -(hip + knee) * 0.79 - 0.25 * drive]
            } else {
                gait(f, drive, speed * duration)
            };
            if index == 1 {
                return Vec4::Y * height;
            }
            let upper = if jump {
                if left {
                    -0.86 - 0.54 * tuck
                } else {
                    0.16 + 0.59 * tuck
                }
            } else {
                -drive * (0.36 + wave * 1.10)
            };
            let angle = match index {
                2 => -lean + 0.028 * phase.sin(),
                3 => lean * 0.55,
                4 | 9 => hip,
                5 | 10 => knee,
                6 | 11 => ankle,
                7 | 12 => upper,
                8 | 13 => 0.17 + drive * (1.12 + 0.31 * wave),
                14 => 0.11 * drive * (2. * phase).sin(),
                _ => 0.057 * (2. * phase - (index - 14) as f32 * 1.35).sin(),
            };
            let rotation = Quat::from_rotation_z(angle);
            Vec4::from_array(rotation.to_array())
        });
        let (channel, joint) = match index {
            0 | 1 => (Channel::Translation, index),
            18 => (Channel::Weight, 0),
            _ => (Channel::Rotation, index),
        };
        tracks.push(AnimationTrack::compress(
            channel,
            joint,
            Interpolation::Linear,
            &times,
            &keys,
        )?);
    }
    Ok(Arc::new(AnimationClip::new(name, tracks)))
}
// Merge the suit by finish. The pressurized hose blends adjacent joints,
// with a signed morph providing expansion and contraction of its bellows.
type Piece = (u16, [f32; 3], [f32; 3]);
fn shell(
    rest: &Pose,
    pieces: &[Piece],
    hose: bool,
) -> Result<(Geometry, Vec<Influence>, MorphTargets)> {
    let orb = Geometry::sphere_geometry(1., 20, 14)?;
    let pack = Geometry::box_geometry(2., 2., 2.)?;
    let n = orb.vertices().len() * pieces.len() + if hose { 65 * 11 } else { 0 };
    let mut vertices = Vec::with_capacity(n);
    let mut influences = Vec::with_capacity(n);
    let mut indices =
        Vec::with_capacity(orb.indices().len() * pieces.len() + if hose { 64 * 10 * 6 } else { 0 });
    let mut deltas = vec![
        SurfacePoint {
            position: Vec3::ZERO,
            normal: Vec3::ZERO
        };
        n
    ];
    let mut uvs = Vec::with_capacity(n);
    for &(joint, offset, size) in pieces {
        let orb = if joint == 2 && offset[0] < -0.20 {
            &pack
        } else {
            &orb
        };
        uvs.extend_from_slice(orb.uvs().ok_or(vela::animation::AnimationError::Mesh)?);
        let base = vertices.len() as u32;
        let center = rest.world[joint as usize].transform_point3(offset.into());
        let scale = Vec3::from(size);
        for v in orb.vertices() {
            let p = Vec3::from(v.position);
            vertices.push(Vertex::new(center + p * scale, (p / scale).normalize()));
            influences.push(Influence {
                joints: [joint, 0, 0, 0],
                weights: [1., 0., 0., 0.],
            });
        }
        indices.extend(orb.indices().iter().map(|i| base + i));
    }
    if hose {
        let origin = rest.world[14].transform_point3(Vec3::ZERO);
        let ribbon = Geometry::surface(10, 64, |u, v| {
            let (s, c) = (u * TAU).sin_cos();
            let radius = 0.028 + 0.004 * (v * 32. * TAU).cos();
            Vertex::new(
                origin
                    + Vec3::new(
                        0.46 * v,
                        radius * c - 0.155 * (v * TAU * 0.5).sin(),
                        radius * s + 0.063 * (v * TAU * 0.5).sin(),
                    ),
                Vec3::new(0., c, s),
            )
        })?;
        uvs.extend_from_slice(ribbon.uvs().ok_or(vela::animation::AnimationError::Mesh)?);
        let base = vertices.len() as u32;
        for v in ribbon.vertices() {
            let x = (v.position[0] - origin.x) / 0.115;
            let joint = x.clamp(0., 2.) as u16;
            let t = (x - joint as f32).clamp(0., 1.);
            deltas[vertices.len()].position = Vec3::from(v.normal) * 0.004 * (x * 2.).cos();
            vertices.push(*v);
            influences.push(Influence {
                joints: [14 + joint, 15 + joint, 0, 0],
                weights: [1. - t, t, 0., 0.],
            });
        }
        indices.extend(ribbon.indices().iter().map(|i| base + i));
    }
    let n = vertices.len();
    deltas.truncate(n);
    Ok((
        Geometry::new(vertices, indices)?.with_uvs(uvs)?,
        influences,
        MorphTargets {
            vertices: n,
            deltas,
        },
    ))
}
impl Runner {
    pub fn new(scene: &mut Scene, device: &w::Device) -> Result<Self> {
        let skeleton = rig()?;
        let rest = Pose::new(skeleton.clone());
        let skin = Skin::bind(&rest, (0..18).collect(), Mat4::IDENTITY)?;
        let mut graph = Locomotion::new(
            skeleton,
            [
                clip("Idle", 2., 0., 0., false)?,
                clip("Walk", 1.04, 1.44, 0.44, false)?,
                clip("Run", 0.68, 4.5, 1., false)?,
                clip("Jump", 2.1, 4.5, 0.86, true)?,
            ],
        )?;
        graph.mixer.extract_root(0)?;
        let mut armor = Vec::with_capacity(24);
        let mut dark = Vec::with_capacity(24);
        let mut crimson = Vec::with_capacity(14);
        armor.extend([
            (2, [0., 0.247, 0.], [0.194, 0.237, 0.25]),
            (3, [-0.015, 0.106, 0.], [0.236, 0.239, 0.232]),
            (1, [0., 0.02, 0.], [0.165, 0.146, 0.213]),
            (2, [-0.284, 0.263, 0.], [0.106, 0.225, 0.182]),
            (2, [-0.32, 0.49, -0.12], [0.008, 0.163, 0.008]),
            (2, [0.165, 0.27, 0.], [0.068, 0.093, 0.16]),
        ]);
        dark.extend([
            (1, [0., 0.123, 0.], [0.172, 0.084, 0.209]),
            (3, [0.08, 0.106, 0.], [0.192, 0.182, 0.239]),
            (2, [-0.185, 0.232, 0.], [0.083, 0.222, 0.174]),
            (2, [-0.289, 0.066, 0.], [0.111, 0.05, 0.187]),
            (2, [0., 0.479, 0.], [0.192, 0.058, 0.208]),
        ]);
        crimson.extend([
            (2, [-0.286, 0.362, 0.], [0.109, 0.033, 0.185]),
            (2, [0., 0.445, 0.], [0.197, 0.047, 0.218]),
            (2, [-0.325, 0.645, -0.12], [0.015, 0.017, 0.015]),
        ]);
        for (i, z) in [(4, -1.), (9, 1.)] {
            armor.extend([
                (i, [0., -0.185, 0.], [0.137, 0.246, 0.112]),
                (i + 1, [0., -0.175, 0.], [0.113, 0.197, 0.097]),
                (i + 2, [0.042, -0.015, 0.], [0.171, 0.091, 0.101]),
                (i + 3, [0., -0.101, 0.], [0.124, 0.193, 0.112]),
                (i + 4, [0., -0.131, 0.], [0.096, 0.158, 0.093]),
                (i + 4, [0., -0.331, 0.], [0.078, 0.099, 0.067]),
                (3, [-0.072, 0.08, 0.213 * z], [0.079, 0.084, 0.029]),
            ]);
            dark.extend([
                (i, [0., -0.38, 0.], [0.11, 0.12, 0.099]),
                (i + 1, [0., -0.346, 0.], [0.101, 0.119, 0.091]),
                (i + 2, [0.048, -0.078, 0.], [0.175, 0.04, 0.107]),
                (i + 3, [0., -0.263, 0.], [0.086, 0.116, 0.082]),
                (i + 4, [0., -0.268, 0.], [0.081, 0.044, 0.078]),
            ]);
            crimson.extend([
                (3, [-0.071, 0.082, 0.239 * z], [0.05, 0.049, 0.009]),
                (i, [0., -0.219, 0.], [0.14, 0.042, 0.115]),
                (i + 3, [0., -0.092, 0.], [0.127, 0.041, 0.115]),
                (i + 4, [0., -0.215, 0.], [0.092, 0.028, 0.092]),
            ]);
        }
        let gold = [(3, [0.108, 0.108, 0.], [0.182, 0.166, 0.231])];
        let pipeline = Arc::new(SkinningPipeline::new(device));
        let mut parts = Vec::with_capacity(4);
        for (name, pieces, material, flex) in [
            (
                "Krechet • pressure suit",
                armor.as_slice(),
                Material {
                    roughness: 0.69,
                    metalness: 0.2,
                    ..0xf6f1e5u32.into()
                },
                false,
            ),
            (
                "graphite",
                dark.as_slice(),
                Material {
                    roughness: 0.21,
                    metalness: 0.52,
                    ..0x292939u32.into()
                },
                true,
            ),
            (
                "visor",
                gold.as_slice(),
                Material {
                    roughness: 0.17,
                    metalness: 0.44,
                    emissive: Vec3::splat(0.64),
                    ..0xfff7e3u32.into()
                },
                false,
            ),
            (
                "mission red",
                crimson.as_slice(),
                Material {
                    emissive: Vec3::new(0.31, 0.003, 0.004),
                    ..0xe70f16u32.into()
                },
                false,
            ),
        ] {
            let (g, influences, morphs) = shell(&rest, pieces, flex)?;
            let gpu = GpuSkin::new(
                device,
                pipeline.clone(),
                SkinSource {
                    geometry: &g,
                    bounds: g.bounds(),
                    influences: &influences,
                    bones: 18,
                    morphs: flex.then_some(&morphs),
                },
            )?;
            let mut mesh = Mesh::new(gpu.geometry.clone(), material);
            if name == "visor" {
                mesh.material_id = Some(2);
            }
            let id = scene.add(name).with(mesh).id();
            parts.push((id, gpu));
        }
        let mut body = Character::new(Capsule {
            center: Vec3::Y * 0.94,
            half_segment: 0.66,
            radius: 0.28,
        });
        body.gravity = 1.62;
        body.jump_speed = 1.71;
        body.ground = Some(Vec3::Y);
        Ok(Self {
            graph,
            controller: body,
            parts,
            skin,
            palette: BonePalette::new(18),
            errors: SkinErrors::default(),
            speed: 0.,
            distance: 0.,
        })
    }
    pub fn tick(&mut self, world: &SpatialWorld, speed: f32, jump: bool, dt: f32) -> Result<()> {
        let grounded = self.controller.ground.is_some();
        self.graph
            .update(dt, speed, grounded && !jump, AnimationLod::default())?;
        let mut motion = self
            .graph
            .mixer
            .root
            .as_ref()
            .map_or(Vec3::ZERO, |r| r.delta.translation);
        if !grounded || jump {
            motion.x = self.speed * dt;
            // Keep landing fades continuous after a standing or walking jump.
            if let Some(root) = &mut self.graph.mixer.root {
                root.velocity.linear.x = self.speed;
            }
        }
        let moved = self.controller.step(world, motion, jump, dt);
        self.speed = moved.x / dt;
        self.distance += moved.x;
        Ok(())
    }
    pub fn prepare(&mut self, scene: &mut Scene) -> Result<()> {
        let pose = &self.graph.mixer.pose;
        let mut posed = (self.palette).update(&self.skin, Some(pose), Mat4::IDENTITY);
        for (id, gpu) in &mut self.parts {
            scene.transform_mut(*id)?.position = self.controller.feet();
            posed = posed.and_then(|()| {
                gpu.prepare(scene, &[*id], &self.palette, &pose.weights[..gpu.targets])
                    .map(|_| ())
            });
        }
        self.errors.note("the cosmonaut", posed);
        Ok(())
    }
}
