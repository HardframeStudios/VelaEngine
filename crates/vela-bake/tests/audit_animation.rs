//! Audit PoC: envelopes and glTF animation import. Run:
//! cargo test --release -j 6 -p vela-bake --features animation --test audit_animation -- --nocapture --test-threads 1
#![cfg(feature = "animation")]
use anyhow::{Context, Result};
use base64::{Engine, engine::general_purpose::STANDARD};
use std::{fmt::Write, sync::Arc};
use vela::{
    animation::{archive::*, *},
    glam::{Mat4, Quat, Vec3, Vec4},
};
use vela_bake::animation::{envelope, import};

pub struct Rng(pub u64);
impl Rng {
    pub fn bits(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn unit(&mut self) -> f32 {
        (self.bits() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.unit()
    }
    pub fn vec(&mut self, a: f32, b: f32) -> Vec3 {
        Vec3::new(self.range(a, b), self.range(a, b), self.range(a, b))
    }
    pub fn quat(&mut self) -> Quat {
        loop {
            let v = self.vec(-1., 1.).extend(self.range(-1., 1.));
            if (0.01..1.).contains(&v.length_squared()) {
                return Quat::from_vec4(v.normalize());
            }
        }
    }
    pub fn scale(&mut self) -> Vec3 {
        let s = self.vec(0.3, 2.);
        let sign = |r: f32| if r < 0.2 { -1. } else { 1. };
        s * Vec3::new(sign(self.unit()), sign(self.unit()), sign(self.unit()))
    }
}

pub fn random_asset(rng: &mut Rng, unnormalized: bool) -> Result<AnimationAsset> {
    let joints = 1 + (rng.bits() % 8) as usize;
    let mut list = Vec::with_capacity(joints);
    for i in 0..joints {
        let q = rng.quat();
        list.push(Joint {
            name: String::new(),
            parent: (i > 0 && rng.unit() < 0.9).then(|| (rng.bits() % i.max(1) as u64) as u32),
            rest: Local {
                translation: rng.vec(-2., 2.),
                rotation: if unnormalized {
                    Quat::from_vec4(Vec4::from(q) * 1.000_09)
                } else {
                    q
                },
                scale: rng.scale(),
            },
        });
    }
    let targets = (rng.bits() % 3) as usize;
    let mut skeleton = Skeleton::new(list)?;
    skeleton.weights = (0..targets).map(|_| rng.range(-0.5, 1.5)).collect();
    let clip_count = 1 + rng.bits() % 3;
    let mut clips = Vec::with_capacity(clip_count as usize);
    for _ in 0..clip_count {
        let mut tracks = Vec::with_capacity(3 * joints + targets);
        for (j, channel) in (0..joints as u32)
            .flat_map(|j| [Channel::Translation, Channel::Rotation, Channel::Scale].map(|c| (j, c)))
            .chain((0..targets as u32).map(|j| (j, Channel::Weight)))
        {
            if rng.unit() < 0.4 {
                continue;
            }
            let mode = [
                Interpolation::Step,
                Interpolation::Linear,
                Interpolation::Cubic,
            ][(rng.bits() % 3) as usize];
            let n = 1 + (rng.bits() % 5) as usize;
            let mut times = Vec::with_capacity(n);
            let mut keys = Vec::with_capacity(3 * n);
            let mut t = rng.range(0., 0.4);
            for _ in 0..n {
                times.push(t);
                t += rng.range(0.05, 1.);
                let key = match channel {
                    Channel::Translation => rng.vec(-2., 2.).extend(0.),
                    Channel::Rotation => Vec4::from(rng.quat()),
                    Channel::Scale => rng.scale().extend(0.),
                    Channel::Weight => Vec4::X * rng.range(-1., 2.),
                };
                if mode == Interpolation::Cubic {
                    let (a, b) = (rng.vec(-8., 8.).extend(1.), rng.vec(-8., 8.).extend(1.));
                    keys.extend([a, key, b]);
                } else {
                    keys.push(key);
                }
            }
            tracks.push(AnimationTrack::compress(channel, j, mode, &times, &keys)?);
        }
        clips.push(Arc::new(AnimationClip::new("", tracks)));
    }
    let skinned = rng.unit() < 0.8;
    let bones = 1 + (rng.bits() % joints as u64) as usize;
    let skins = vec![Skin {
        joints: (0..bones)
            .map(|_| (rng.bits() % joints as u64) as u32)
            .collect(),
        inverse_bind: (0..bones)
            .map(|_| {
                Mat4::from_scale_rotation_translation(rng.scale(), rng.quat(), rng.vec(-1., 1.))
            })
            .collect(),
    }];
    let n = 3 + (rng.bits() % 6) as usize;
    let influences = (0..n)
        .map(|_| {
            Influence {
                joints: std::array::from_fn(|_| (rng.bits() % bones as u64) as u16),
                weights: [
                    rng.unit() + 1e-3,
                    rng.unit(),
                    0.,
                    if rng.unit() < 0.5 { 0. } else { rng.unit() },
                ],
            }
            .normalized(bones)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let point = |rng: &mut Rng| SurfacePoint {
        position: rng.vec(-1., 1.),
        normal: Vec3::Y,
    };
    Ok(AnimationAsset {
        meshes: vec![Primitive {
            envelope: None,
            node: (rng.bits() % joints as u64) as u32,
            skin: skinned.then_some(0),
            weight_offset: 0,
            vertices: (0..n).map(|_| point(rng)).collect(),
            indices: vec![0, 1, 2],
            influences: if skinned { influences } else { Vec::default() },
            morphs: MorphTargets {
                vertices: n,
                deltas: (0..targets * n).map(|_| point(rng)).collect(),
            },
        }],
        skeleton: Arc::new(skeleton),
        clips,
        skins,
    })
}

/// Vertices of mesh 0 for the pose; `relative` uses the mesh-local palette.
pub fn deformed(a: &AnimationAsset, pose: &Pose, relative: bool) -> Result<Vec<Vec3>> {
    let m = &a.meshes[0];
    let mut out = vec![SurfacePoint::default(); m.vertices.len()];
    m.morphs.apply(m.weights(pose), &m.vertices, &mut out)?;
    let world = pose.world[m.node as usize];
    let Some(s) = m.skin else {
        return Ok(out
            .iter()
            .map(|p| {
                if relative {
                    p.position
                } else {
                    world.transform_point3(p.position)
                }
            })
            .collect());
    };
    let skin = &a.skins[s as usize];
    let mut palette = BonePalette::new(skin.joints.len());
    palette.update(
        skin,
        Some(pose),
        if relative { world } else { Mat4::IDENTITY },
    )?;
    out.iter()
        .zip(&m.influences)
        .map(|(p, v)| Ok(v.deform(*p, &palette.current)?.position))
        .collect()
}

/// The same blend as AnimationMixer::update.
pub fn blend(from: &Pose, to: &mut Pose, t: f32) {
    for (p, a) in to.local.iter_mut().zip(&from.local) {
        p.translation = a.translation.lerp(p.translation, t);
        p.scale = a.scale.lerp(p.scale, t);
        p.rotation = a.rotation.slerp(p.rotation, t);
    }
    for (w, &a) in to.weights.iter_mut().zip(&from.weights) {
        *w = a + (*w - a) * t;
    }
    to.compose();
}

#[test]
fn e1_envelopes_contain_random_rigs() -> Result<()> {
    for unnormalized in [false, true] {
        let mut rng = Rng(0xe1e1_0000_1234_5678);
        let (mut tested, mut outside, mut worst) = (0u64, [0u64; 2], 0f32);
        let (mut rigs, mut relative_rigs) = (0, 0u32);
        for _ in 0..20_000 {
            let mut a = random_asset(&mut rng, unnormalized)?;
            envelope::bake(&mut a)?;
            let [lo, hi] = a.meshes[0].envelope.context("envelope")?;
            // Scales that pass through zero are documented as asset-space only.
            let path: Vec<_> = std::iter::successors(Some(a.meshes[0].node), |&i| {
                a.skeleton.joints[i as usize].parent
            })
            .collect();
            let crossing = path.iter().any(|&j| {
                let mut s = envelope::Interval::point(a.skeleton.joints[j as usize].rest.scale);
                for t in a
                    .clips
                    .iter()
                    .flat_map(|c| &c.tracks)
                    .filter(|t| t.channel == Channel::Scale && t.index == j)
                {
                    s.curve(t);
                }
                (s.lo.cmple(Vec3::ZERO) & s.hi.cmpge(Vec3::ZERO)).any()
            });
            relative_rigs += u32::from(!crossing);
            rigs += 1;
            let mut pose = Pose::new(a.skeleton.clone());
            let mut held = Pose::new(a.skeleton.clone());
            for i in 0..24 {
                let clip = &a.clips[(rng.bits() as usize) % a.clips.len()];
                clip.sample(rng.range(0., clip.duration.max(0.1)), &mut pose)?;
                if i % 2 == 1 {
                    blend(&held, &mut pose, rng.unit());
                }
                if i % 4 >= 2 {
                    held.local.copy_from_slice(&pose.local);
                    held.weights.copy_from_slice(&pose.weights);
                }
                for relative in [false, true] {
                    if relative && crossing {
                        continue;
                    }
                    for p in deformed(&a, &pose, relative)? {
                        tested += 1;
                        let gap = (lo - p).max(p - hi).max_element();
                        if gap > 0. {
                            outside[usize::from(relative)] += 1;
                            worst = worst.max(gap);
                        }
                    }
                }
            }
        }
        println!(
            "E1 rest |q| {}: {rigs} rigs ({relative_rigs} also mesh-relative), {tested} vertices, outside asset-space {} / mesh-space {}, worst {worst:.2e} m",
            if unnormalized { "1.00009" } else { "1" },
            outside[0],
            outside[1]
        );
    }
    Ok(())
}

pub fn humanoid(keyed: bool, offset: Vec3, sway: f32) -> Result<AnimationAsset> {
    // hips, spine, chest, head, then arm (3 + finger 3) and leg (3) on each side.
    let mut joints: Vec<(Option<u32>, Vec3)> = vec![
        (None, offset + Vec3::Y * 0.95),
        (Some(0), Vec3::Y * 0.2),
        (Some(1), Vec3::Y * 0.25),
        (Some(2), Vec3::Y * 0.25),
    ];
    for side in [-1f32, 1.] {
        let b = joints.len() as u32;
        joints.extend([
            (Some(2), Vec3::new(side * 0.2, 0.05, 0.)),
            (Some(b), Vec3::Y * -0.3),
            (Some(b + 1), Vec3::Y * -0.27),
            (Some(b + 2), Vec3::Y * -0.09),
            (Some(b + 3), Vec3::Y * -0.04),
            (Some(b + 4), Vec3::Y * -0.03),
            (Some(0), Vec3::new(side * 0.1, 0., 0.)),
            (Some(b + 6), Vec3::Y * -0.45),
            (Some(b + 7), Vec3::Y * -0.42),
        ]);
    }
    let skeleton = Arc::new(Skeleton::new(
        joints
            .iter()
            .map(|&(parent, translation)| Joint {
                name: String::new(),
                parent,
                rest: Local {
                    translation,
                    ..Default::default()
                },
            })
            .collect(),
    )?);
    let rest = Pose::new(skeleton.clone());
    let skin = Skin::bind(&rest, (0..joints.len() as u32).collect(), Mat4::IDENTITY)?;
    let times: [f32; 9] = std::array::from_fn(|i| i as f32 / 8.);
    let mut tracks = Vec::with_capacity(joints.len());
    for j in 0..joints.len() as u32 {
        let moving = j >= 4;
        if !moving && !keyed {
            continue;
        }
        let keys = times.map(|t| {
            let a = if moving {
                sway * (t * std::f32::consts::TAU + j as f32).sin()
            } else {
                0.
            };
            Vec4::from(Quat::from_rotation_x(a))
        });
        tracks.push(AnimationTrack::compress(
            Channel::Rotation,
            j,
            Interpolation::Linear,
            &times,
            &keys,
        )?);
    }
    let mut vertices = Vec::with_capacity(joints.len() * 8);
    let mut influences = Vec::with_capacity(joints.len() * 8);
    for (j, m) in rest.world.iter().enumerate() {
        for c in 0..8 {
            let s = |bit: i32| if c & bit != 0 { 0.06f32 } else { -0.06 };
            vertices.push(SurfacePoint {
                position: m.w_axis.truncate() + Vec3::new(s(1), s(2), s(4)),
                normal: Vec3::Y,
            });
            influences.push(Influence {
                joints: [j as u16, 0, 0, 0],
                weights: [1., 0., 0., 0.],
            });
        }
    }
    Ok(AnimationAsset {
        meshes: vec![Primitive {
            envelope: None,
            node: 0,
            skin: Some(0),
            weight_offset: 0,
            morphs: MorphTargets {
                vertices: vertices.len(),
                deltas: Vec::default(),
            },
            vertices,
            indices: vec![0, 1, 2],
            influences,
        }],
        clips: vec![Arc::new(AnimationClip::new("walk", tracks))],
        skins: vec![skin],
        skeleton,
    })
}

#[test]
fn e2_envelope_tightness() -> Result<()> {
    for (label, keyed, offset) in [
        ("limbs keyed", false, Vec3::ZERO),
        ("every joint keyed, spine constant", true, Vec3::ZERO),
        (
            "limbs keyed, character authored 50 m from the origin",
            false,
            Vec3::X * 50.,
        ),
        (
            "every joint keyed, character authored 50 m from the origin",
            true,
            Vec3::X * 50.,
        ),
    ] {
        let mut a = humanoid(keyed, offset, 0.6)?;
        envelope::bake(&mut a)?;
        let [lo, hi] = a.meshes[0].envelope.context("envelope")?;
        let (mut min, mut max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        let mut pose = Pose::new(a.skeleton.clone());
        for i in 0..=200 {
            a.clips[0].sample(i as f32 / 200., &mut pose)?;
            for p in deformed(&a, &pose, false)? {
                min = min.min(p);
                max = max.max(p);
            }
        }
        let (e, t) = (hi - lo, max - min);
        println!(
            "E2 {label}: motion {t:.2}, envelope {e:.2}, volume x{:.1}, bounding radius {:.2} vs {:.2}",
            e.element_product() / t.element_product(),
            e.length() / 2.,
            t.length() / 2.
        );
    }
    Ok(())
}

#[derive(Default)]
pub struct Builder {
    pub bytes: Vec<u8>,
    pub views: String,
    pub accessors: String,
    pub count: usize,
}
impl Builder {
    pub fn raw(
        &mut self,
        data: &[u8],
        component: u32,
        kind: &str,
        count: usize,
        extra: &str,
    ) -> Result<usize> {
        let sep = if self.count > 0 { "," } else { "" };
        write!(
            self.views,
            r#"{sep}{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
            self.bytes.len(),
            data.len()
        )?;
        write!(
            self.accessors,
            r#"{sep}{{"bufferView":{},"componentType":{component},"type":"{kind}","count":{count}{extra}}}"#,
            self.count
        )?;
        self.bytes.extend_from_slice(data);
        self.bytes.resize(self.bytes.len().next_multiple_of(4), 0);
        self.count += 1;
        Ok(self.count - 1)
    }
    pub fn floats(&mut self, data: &[f32], kind: &str) -> Result<usize> {
        let lanes = match kind {
            "SCALAR" => 1,
            "VEC3" => 3,
            "VEC4" => 4,
            _ => 16,
        };
        self.raw(
            bytemuck::cast_slice(data),
            5126,
            kind,
            data.len() / lanes,
            if kind == "VEC3" {
                r#","min":[0,0,0],"max":[1,1,1]"#
            } else {
                ""
            },
        )
    }
    pub fn json(&self, rest: &str) -> String {
        format!(
            r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{},"uri":"data:application/octet-stream;base64,{}"}}],"bufferViews":[{}],"accessors":[{}],{rest}}}"#,
            self.bytes.len(),
            STANDARD.encode(&self.bytes),
            self.views,
            self.accessors
        )
    }
}
pub fn outcome(json: &str) -> String {
    match import(json.as_bytes(), None) {
        Ok(_) => "imported".into(),
        Err(e) => format!("rejected: {e:#}"),
    }
}

#[test]
fn g1_rest_transforms() -> Result<()> {
    let b = {
        let mut b = Builder::default();
        b.floats(&[0.], "SCALAR")?;
        b
    };
    for (label, node) in [
        ("rotation 4 digits", r#""rotation":[0.7071,0,0,0.7071]"#),
        ("rotation 3 digits", r#""rotation":[0.707,0,0,0.707]"#),
        ("rotation 2 digits", r#""rotation":[0.71,0,0,0.71]"#),
        (
            "rotation i8-decoded",
            r#""rotation":[0.0,0.38582677,0.0,0.92125984]"#,
        ),
        ("TRS scale 0", r#""scale":[0,0,0]"#),
        (
            "matrix scale 0 (hidden node)",
            r#""matrix":[0,0,0,0,0,0,0,0,0,0,0,0,1,2,3,1]"#,
        ),
        (
            "matrix flat in y",
            r#""matrix":[1,0,0,0,0,0,0,0,0,0,1,0,1,2,3,1]"#,
        ),
        (
            "mirrored matrix",
            r#""matrix":[-1,0,0,0,0,1,0,0,0,0,1,0,1,2,3,1]"#,
        ),
    ] {
        println!(
            "G1 {label}: {}",
            outcome(&b.json(&format!(r#""nodes":[{{{node}}}]"#)))
        );
    }
    // Random matrix nodes must reproduce the authored world transforms.
    let mut rng = Rng(0x6161_0000_0000_0001);
    let mut worst = 0f32;
    let mut failed = 0;
    for _ in 0..3000 {
        let m = Mat4::from_scale_rotation_translation(rng.scale(), rng.quat(), rng.vec(-3., 3.));
        let json = b.json(&format!(
            r#""nodes":[{{"matrix":{:?}}}]"#,
            m.to_cols_array()
        ));
        match import(json.as_bytes(), None) {
            Ok(a) => {
                let d = (Pose::new(a.skeleton.clone()).world[0] - m).to_cols_array();
                worst = worst.max(d.into_iter().fold(0., |x, y| x.max(y.abs())));
            }
            Err(_) => failed += 1,
        }
    }
    println!("G1 3000 random TRS matrices: {failed} rejected, worst element error {worst:.2e}");
    Ok(())
}

pub fn skinned(weights: [[f32; 4]; 3], joints: [[u8; 4]; 3], attributes: &str) -> Result<String> {
    let mut b = Builder::default();
    b.floats(&[0., 0., 0., 1., 0., 0., 0., 1., 0.], "VEC3")?;
    b.raw(joints.as_flattened(), 5121, "VEC4", 3, "")?;
    b.floats(weights.as_flattened(), "VEC4")?;
    Ok(b.json(&format!(
        r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":0,"JOINTS_0":1,"WEIGHTS_0":2{attributes}}}}}]}}],"nodes":[{{}},{{"mesh":0,"skin":0}}],"skins":[{{"joints":[0]}}]"#
    )))
}

#[test]
fn g2_influences() -> Result<()> {
    let one = [1., 0., 0., 0.];
    println!(
        "G2 normal weights: {}",
        outcome(&skinned([one; 3], [[0; 4]; 3], "")?)
    );
    println!(
        "G2 one vertex without weights: {}",
        outcome(&skinned([one, one, [0.; 4]], [[0; 4]; 3], "")?)
    );
    println!(
        "G2 weight-0 slot with a stale joint index: {}",
        outcome(&skinned([one; 3], [[0, 9, 0, 0]; 3], "")?)
    );
    println!(
        "G2 eight influences: {}",
        outcome(&skinned(
            [one; 3],
            [[0; 4]; 3],
            r#","JOINTS_1":1,"WEIGHTS_1":2"#
        )?)
    );
    Ok(())
}

/// glTF 2.0, 3.7.2.2: without NORMAL, flat normals are computed per morph target.
#[test]
fn g3_flat_normals_under_morphs() -> Result<()> {
    let mut b = Builder::default();
    b.floats(&[0., 0., 0., 1., 0., 0., 0., 1., 0.], "VEC3")?;
    // Target folds the triangle from XY into XZ: (0,1,0) -> (0,0,1).
    b.floats(&[0., 0., 0., 0., 0., 0., 0., -1., 1.], "VEC3")?;
    let json = b.json(r#""meshes":[{"weights":[1],"primitives":[{"attributes":{"POSITION":0},"targets":[{"POSITION":1}]}]}],"nodes":[{"mesh":0}]"#);
    let a = import(json.as_bytes(), None)?;
    let m = &a.meshes[0];
    let pose = Pose::new(a.skeleton.clone());
    let mut out = vec![SurfacePoint::default(); m.vertices.len()];
    m.morphs.apply(m.weights(&pose), &m.vertices, &mut out)?;
    let [p, q, r] = [out[0], out[1], out[2]].map(|v| v.position);
    let want = (q - p).cross(r - p).normalize();
    println!(
        "G3 fully morphed flat triangle: normal {:?}, geometric {want:?}, {:.0} deg apart",
        out[0].normal,
        out[0].normal.angle_between(want).to_degrees()
    );
    Ok(())
}

pub fn animated(
    times: &[f32],
    values: &[f32],
    kind: &str,
    mode: &str,
    target: &str,
) -> Result<String> {
    let mut b = Builder::default();
    b.floats(times, "SCALAR")?;
    b.floats(values, kind)?;
    Ok(b.json(&format!(
        r#""nodes":[{{}}],"animations":[{{"samplers":[{{"input":0,"output":1,"interpolation":"{mode}"}}],"channels":[{{"sampler":0,"target":{target}}}]}}]"#
    )))
}

#[test]
fn g4_channels() -> Result<()> {
    let node = r#"{"node":0,"path":"translation"}"#;
    println!(
        "G4 plain: {}",
        outcome(&animated(&[0., 1.], &[0.; 6], "VEC3", "LINEAR", node)?)
    );
    println!(
        "G4 repeated time: {}",
        outcome(&animated(&[0., 1., 1.], &[0.; 9], "VEC3", "LINEAR", node)?)
    );
    println!(
        "G4 negative time: {}",
        outcome(&animated(&[-1., 1.], &[0.; 6], "VEC3", "LINEAR", node)?)
    );
    println!(
        "G4 channel without target.node (spec: ignore): {}",
        outcome(&animated(
            &[0., 1.],
            &[0.; 6],
            "VEC3",
            "LINEAR",
            r#"{"path":"translation"}"#
        )?)
    );
    println!(
        "G4 weights on a node without a mesh: {}",
        outcome(&animated(
            &[0., 1.],
            &[0.; 2],
            "SCALAR",
            "LINEAR",
            r#"{"node":0,"path":"weights"}"#
        )?)
    );
    println!(
        "G4 zero quaternion key: {}",
        outcome(&animated(
            &[0., 1.],
            &[0.; 8],
            "VEC4",
            "LINEAR",
            r#"{"node":0,"path":"rotation"}"#
        )?)
    );
    // First key later than zero.
    let a = import(
        animated(&[5., 6.], &[0., 0., 0., 1., 0., 0.], "VEC3", "LINEAR", node)?.as_bytes(),
        None,
    )?;
    println!("G4 keys at 5..6 s: clip duration {} s", a.clips[0].duration);
    Ok(())
}

/// Siblings: the static importer on the same nodes, and mixed primitives.
#[test]
fn g5_siblings() -> Result<()> {
    let mut b = Builder::default();
    b.floats(&[0., 0., 0., 1., 0., 0., 0., 1., 0.], "VEC3")?;
    for (label, node) in [
        ("rotation 3 digits", r#""rotation":[0.707,0,0,0.707]"#),
        (
            "matrix scale 0",
            r#""matrix":[0,0,0,0,0,0,0,0,0,0,0,0,1,2,3,1]"#,
        ),
    ] {
        let json = b.json(&format!(r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}}}}]}}],"nodes":[{{"mesh":0,{node}}}]"#));
        let r = vela_bake::gltf::import(json.as_bytes(), None);
        if let Ok(bake) = &r {
            println!(
                "G5 static bake, {label}: {:?}",
                bake.encode().map(|b| b.len())
            );
        }
        println!(
            "G5 static importer, {label}: {}",
            match r {
                Ok(a) => format!("imported, rotation {:?}", a.nodes[0].0.rotation),
                Err(e) => format!("rejected: {e:#}"),
            }
        );
        println!("G5 animation importer, {label}: {}", outcome(&json));
    }
    let mixed = b.json(r#""meshes":[{"primitives":[{"attributes":{"POSITION":0},"targets":[{"POSITION":0}]},{"attributes":{"POSITION":0}}]}],"nodes":[{"mesh":0}]"#);
    println!(
        "G5 mesh with one morphed and one plain primitive: {}",
        outcome(&mixed)
    );
    Ok(())
}
