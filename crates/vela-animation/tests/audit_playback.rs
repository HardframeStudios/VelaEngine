//! Audit PoC: sampling, clocks, fades and archive robustness. Run:
//! cargo test --release -j 6 -p vela-animation --features blending,skinning,morph-targets,collision,archive --test audit_playback -- --nocapture --test-threads 1
#![cfg(all(feature = "blending", feature = "archive"))]
use glam::{DQuat, DVec4, Mat4, Quat, Vec3, Vec4};
use std::sync::Arc;
use vela_animation::{archive::*, *};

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
}

/// glTF 2.0 appendix C in f64 from the unquantized keys.
pub fn spec(mode: Interpolation, rotation: bool, times: &[f32], s: &[Vec4], t: f32) -> DVec4 {
    let cubic = mode == Interpolation::Cubic;
    let v = |k: usize, j: usize| {
        let x = s[if cubic { 3 * k + j } else { k }].as_dvec4();
        if rotation && j == 1 { x.normalize() } else { x }
    };
    let hi = times.iter().take_while(|&&k| k <= t).count();
    if hi == 0 {
        return v(0, 1);
    }
    let k = hi - 1;
    if hi == times.len() || mode == Interpolation::Step {
        return v(k, 1);
    }
    let td = f64::from(times[hi]) - f64::from(times[k]);
    let u = (f64::from(t) - f64::from(times[k])) / td;
    if cubic {
        let (u2, u3) = (u * u, u * u * u);
        let r = v(k, 1) * (2. * u3 - 3. * u2 + 1.)
            + v(k, 2) * (td * (u3 - 2. * u2 + u))
            + v(hi, 1) * (-2. * u3 + 3. * u2)
            + v(hi, 0) * (td * (u3 - u2));
        return if rotation { r.normalize() } else { r };
    }
    let (a, b) = (v(k, 1), v(hi, 1));
    if !rotation {
        return a + (b - a) * u;
    }
    let dot = a.dot(b);
    let angle = dot.abs().min(1.).acos();
    if angle < 1e-9 {
        return a;
    }
    (a * (angle * (1. - u)).sin() + b * (dot.signum() * (angle * u).sin())) / angle.sin()
}

#[test]
fn a1_sampling_matches_the_spec() -> Result<()> {
    let mut rng = Rng(0x1111_2222_3333_4444);
    for mode in [
        Interpolation::Step,
        Interpolation::Linear,
        Interpolation::Cubic,
    ] {
        for (channel, label) in [(Channel::Translation, "T"), (Channel::Rotation, "R")] {
            let rotation = channel == Channel::Rotation;
            let cubic = mode == Interpolation::Cubic;
            let (mut worst, mut worst_lsb, mut step) = (0f64, 0f64, 0f32);
            for _ in 0..4000 {
                let n = 1 + (rng.bits() % 12) as usize;
                let mut now = rng.range(0., 0.5);
                let mut times = Vec::with_capacity(n);
                let mut keys = Vec::with_capacity(3 * n);
                for _ in 0..n {
                    times.push(now);
                    now += rng.range(0.01, 0.7);
                    let mut push = |tangent: bool| {
                        keys.push(if rotation && !tangent {
                            Vec4::from_array(rng.quat().to_array())
                        } else {
                            rng.vec(-3., 3.).extend(if rotation { 0.3 } else { 0. })
                        });
                    };
                    if cubic {
                        push(true);
                    }
                    push(false);
                    if cubic {
                        push(true);
                    }
                }
                let track = AnimationTrack::compress(channel, 0, mode, &times, &keys)?;
                step = step.max(track.values.step.max_element());
                for i in 0..40 {
                    let t = if i < n {
                        times[i]
                    } else {
                        rng.range(-0.2, now + 0.2)
                    };
                    let e = spec(mode, rotation, &times, &keys, t);
                    let g = track.sample(t).as_dvec4();
                    let err = if rotation {
                        2. * (e - g).length().min((e + g).length())
                    } else {
                        (e - g).abs().max_element()
                    };
                    worst = worst.max(err);
                    worst_lsb =
                        worst_lsb.max(err / track.values.step.max_element().max(1e-9) as f64);
                }
            }
            println!(
                "A1 {label} {mode:?}: worst error {worst:.2e} (units or rad), {worst_lsb:.2} value LSB, worst key step {step:.1e}"
            );
        }
    }
    Ok(())
}

pub fn line(seconds: f32) -> Result<Arc<AnimationClip>> {
    // One metre per second, sampled at 30 Hz like an exporter does.
    let n = (seconds * 30.) as usize + 1;
    let times: Vec<_> = (0..n).map(|i| i as f32 / 30.).collect();
    let keys: Vec<_> = times.iter().map(|&t| Vec4::X * t).collect();
    Ok(Arc::new(AnimationClip::new(
        "line",
        vec![AnimationTrack::compress(
            Channel::Translation,
            0,
            Interpolation::Linear,
            &times,
            &keys,
        )?],
    )))
}
pub fn skeleton() -> Result<Arc<Skeleton>> {
    Ok(Arc::new(Skeleton::new(vec![Joint::default()])?))
}

#[test]
fn a2_clock_drift_on_long_clips() -> Result<()> {
    for seconds in [60f32, 600., 1800., 3600.] {
        for hz in [60f32, 144., 240., 1000.] {
            let mut mixer = AnimationMixer::new(skeleton()?, line(seconds)?)?;
            mixer.looping = false;
            let hidden = AnimationLod {
                visible: false,
                ..Default::default()
            };
            let dt = 1. / hz;
            let steps = (f64::from(seconds) * f64::from(hz) * 0.99) as usize;
            for _ in 0..steps {
                mixer.update(dt, hidden)?;
            }
            let exact = steps as f64 * f64::from(dt);
            let drift = f64::from(mixer.time) - exact;
            println!(
                "A2 clip {seconds} s at {hz} Hz: clock {:.3} s, exact {exact:.3} s, drift {:.1} ms",
                mixer.time,
                drift * 1e3
            );
        }
    }
    // Looping short clip for ten hours.
    let mut mixer = AnimationMixer::new(skeleton()?, line(1.3)?)?;
    let hidden = AnimationLod {
        visible: false,
        ..Default::default()
    };
    let dt = 1f32 / 60.;
    let steps = 60 * 3600 * 10;
    for _ in 0..steps {
        mixer.update(dt, hidden)?;
    }
    let exact = (f64::from(steps) * f64::from(dt)).rem_euclid(f64::from(mixer.clip.duration));
    println!(
        "A2 looped 1.3 s clip after 10 h: phase {:.4}, exact {exact:.4}",
        mixer.time
    );
    Ok(())
}

#[test]
fn a3_clock_edges() -> Result<()> {
    let clip = line(2.)?;
    let d = clip.duration;
    println!(
        "A3 time(-1e-10, loop) = {} (duration {d})",
        clip.time(-1e-10, true)
    );
    println!("A3 time(duration, loop) = {}", clip.time(d, true));
    let mut m = AnimationMixer::new(skeleton()?, clip.clone())?;
    m.seek(1.5)?;
    m.update(f32::NAN, Default::default())?;
    println!("A3 dt NaN: time {}", m.time);
    m.update(f32::MAX, Default::default())?;
    println!(
        "A3 dt MAX: time {}, x {}",
        m.time, m.pose.local[0].translation.x
    );
    m.seek(1.5)?;
    m.speed = f32::INFINITY;
    m.update(0.1, Default::default())?;
    println!("A3 speed inf: time {}", m.time);
    // Reverse one-shot playback through the public play() path.
    let mut m = AnimationMixer::new(skeleton()?, clip.clone())?;
    m.looping = false;
    m.speed = -1.;
    m.play(clip.clone(), 0.);
    for _ in 0..60 {
        m.update(1. / 60., Default::default())?;
    }
    println!(
        "A3 one-shot at speed -1 after play() and 1 s: time {} (a door that closes by playing open backwards needs {})",
        m.time,
        d - 1.
    );
    m.looping = true;
    m.play(clip, 0.);
    m.update(0.5, Default::default())?;
    println!("A3 looping at speed -1: time {}", m.time);
    Ok(())
}

#[test]
fn a4_lod_and_culling_keep_phase() -> Result<()> {
    let mut rng = Rng(0x4444_0000_1111_7777);
    let clip = line(3.7)?;
    let mut full = AnimationMixer::new(skeleton()?, clip.clone())?;
    let mut lod = AnimationMixer::new(skeleton()?, clip)?;
    let (mut due, mut wrong) = (0, 0);
    for _ in 0..200_000 {
        let dt = rng.range(0., 0.05);
        full.update(dt, Default::default())?;
        let pixels = [0., 20., 60., 400.][(rng.bits() % 4) as usize];
        if lod.update(
            dt,
            AnimationLod::for_screen_height(pixels, (rng.bits() % 4) as u32),
        )? {
            due += 1;
            wrong += usize::from(lod.pose.local[0].translation != full.pose.local[0].translation);
        }
    }
    println!("A4 throttled vs full rate: {due} evaluated poses, {wrong} differ");
    Ok(())
}

pub fn chord(a: Quat, b: Quat) -> f32 {
    let (a, b) = (
        Vec4::from_array(a.to_array()),
        Vec4::from_array(b.to_array()),
    );
    2. * (a - b).length().min((a + b).length())
}

#[test]
fn a5_fades() -> Result<()> {
    let mut rng = Rng(0x5555_0000_1111_7777);
    let (mut jump, mut unit) = (0f32, 0f32);
    for _ in 0..20_000 {
        let pose = |q: Quat| -> Result<Arc<AnimationClip>> {
            Ok(Arc::new(AnimationClip::new(
                "hold",
                vec![AnimationTrack::compress(
                    Channel::Rotation,
                    0,
                    Interpolation::Linear,
                    &[0., 1.],
                    &[Vec4::from_array(q.to_array()); 2],
                )?],
            )))
        };
        let (a, b) = (rng.quat(), rng.quat());
        let mut m = AnimationMixer::new(skeleton()?, pose(a)?)?;
        m.play(pose(if rng.unit() < 0.5 { b } else { -b })?, 0.5);
        let total = a.angle_between(b);
        let mut last = m.pose.local[0].rotation;
        for _ in 0..30 {
            m.update(1. / 60., Default::default())?;
            let q = m.pose.local[0].rotation;
            jump = jump.max(chord(last, q) - total / 30.);
            unit = unit.max((q.length() - 1.).abs());
            last = q;
        }
        jump = jump.max(chord(last, b));
    }
    println!("A5 fades: worst excess step or end error {jump:.2e} rad, |q|-1 {unit:.2e}");
    Ok(())
}

/// A moving outgoing clip during a fade: how much speed is lost?
#[test]
fn a6_fade_freezes_the_outgoing_clip() -> Result<()> {
    let clip = line(10.)?;
    let mut m = AnimationMixer::new(skeleton()?, clip.clone())?;
    for _ in 0..60 {
        m.update(1. / 60., Default::default())?;
    }
    let before = m.pose.local[0].translation.x;
    let mut other = AnimationMixer::new(skeleton()?, clip.clone())?;
    other.seek(before)?;
    m.play(clip, 0.5);
    m.time = before; // same clip, same phase: an ideal crossfade is invisible
    let mut worst = 0f32;
    for _ in 0..30 {
        m.update(1. / 60., Default::default())?;
        other.update(1. / 60., Default::default())?;
        worst =
            worst.max((m.pose.local[0].translation.x - other.pose.local[0].translation.x).abs());
    }
    println!(
        "A6 same-phase fade of a 1 m/s motion: worst lag {:.1} mm",
        worst * 1e3
    );
    Ok(())
}

pub fn asset(rng: &mut Rng) -> Result<AnimationAsset> {
    let joints = 6;
    let mut list = Vec::with_capacity(joints);
    for i in 0..joints {
        list.push(Joint {
            name: format!("j{i}"),
            parent: i.checked_sub(1).map(|p| p as u32),
            rest: Local {
                translation: rng.vec(-1., 1.),
                rotation: rng.quat(),
                scale: Vec3::ONE,
            },
        });
    }
    let mut skeleton = Skeleton::new(list)?;
    skeleton.weights = vec![0., 0.5];
    let mut tracks = Vec::with_capacity(16);
    for j in 0..joints as u32 {
        for (c, m) in [
            (Channel::Translation, Interpolation::Cubic),
            (Channel::Rotation, Interpolation::Linear),
            (Channel::Scale, Interpolation::Step),
        ] {
            let k = if m == Interpolation::Cubic { 9 } else { 3 };
            let mut keys = Vec::with_capacity(k);
            keys.extend((0..k).map(|_| Vec4::from_array(rng.quat().to_array())));
            tracks.push(AnimationTrack::compress(c, j, m, &[0., 0.5, 1.], &keys)?);
        }
    }
    tracks.push(AnimationTrack::compress(
        Channel::Weight,
        1,
        Interpolation::Linear,
        &[0., 1.],
        &[Vec4::ZERO, Vec4::X],
    )?);
    let n = 5;
    let point = |rng: &mut Rng| SurfacePoint {
        position: rng.vec(-1., 1.),
        normal: Vec3::Y,
    };
    Ok(AnimationAsset {
        skeleton: Arc::new(skeleton),
        clips: vec![Arc::new(AnimationClip::new("clip", tracks))],
        skins: vec![Skin {
            joints: vec![2, 0, 5],
            inverse_bind: vec![Mat4::IDENTITY; 3],
        }],
        meshes: vec![Primitive {
            envelope: Some([Vec3::splat(-9.), Vec3::splat(9.)]),
            node: 1,
            skin: Some(0),
            weight_offset: 0,
            vertices: (0..n).map(|_| point(rng)).collect(),
            indices: vec![0, 1, 2, 2, 3, 4],
            influences: vec![
                Influence {
                    joints: [0, 1, 2, 0],
                    weights: [0.5, 0.25, 0.25, 0.]
                };
                n
            ],
            morphs: MorphTargets {
                vertices: n,
                deltas: (0..2 * n).map(|_| point(rng)).collect(),
            },
        }],
    })
}

/// Run under a memory cap, e.g. bash -c 'ulimit -v 8388608; <test binary> b1_'.
#[test]
fn b1_archive_fuzz() -> Result<()> {
    let mut rng = Rng(0xabcd_ef01_2345_6789);
    let source = asset(&mut rng)?;
    let mut clean = Vec::with_capacity(1 << 14);
    source
        .write(&mut clean)
        .map_err(|_| AnimationError::Archive)?;
    let back = AnimationAsset::read(&clean)?;
    let mut again = Vec::with_capacity(clean.len());
    back.write(&mut again)
        .map_err(|_| AnimationError::Archive)?;
    println!(
        "B1 roundtrip {} bytes, identical: {}",
        clean.len(),
        clean == again
    );
    for cut in 0..clean.len() {
        if AnimationAsset::read(&clean[..cut]).is_ok() {
            println!("B1 truncation to {cut} accepted");
        }
    }
    let cases = 2_000_000u32;
    let (mut ok, mut nonfinite, mut bad_index, mut bad_write) = (0u32, 0u32, 0u32, 0u32);
    let mut bytes = clean.clone();
    let mut reasons = [0u32; 3];
    for _ in 0..cases {
        bytes.clear();
        bytes.extend_from_slice(&clean);
        for _ in 0..1 + rng.bits() % 4 {
            let i = (rng.bits() as usize) % bytes.len();
            match rng.bits() % 5 {
                0 => bytes[i] ^= 1 << (rng.bits() % 8),
                1 => bytes[i] = rng.bits() as u8,
                2 => {
                    let v = [
                        0u32,
                        1,
                        2,
                        0xffff_ffff,
                        0x7f80_0000,
                        0x7f7f_ffff,
                        0x8000_0000,
                        0x10000,
                    ];
                    let w = v[(rng.bits() % 8) as usize].to_le_bytes();
                    let end = (i + 4).min(bytes.len());
                    bytes[i..end].copy_from_slice(&w[..end - i]);
                }
                3 => {
                    let end = (i + 1 + (rng.bits() % 16) as usize).min(bytes.len());
                    bytes.drain(i..end);
                }
                _ => {
                    let b = rng.bits() as u8;
                    bytes.insert(i, b);
                }
            }
            if bytes.is_empty() {
                break;
            }
        }
        let Ok(a) = AnimationAsset::read(&bytes) else {
            continue;
        };
        ok += 1;
        let joints = a.skeleton.joints.len();
        let valid = a
            .skeleton
            .joints
            .iter()
            .enumerate()
            .all(|(i, j)| j.parent.is_none_or(|p| (p as usize) < i))
            && a.skins
                .iter()
                .flat_map(|s| &s.joints)
                .all(|&j| (j as usize) < joints)
            && a.meshes.iter().all(|m| {
                (m.node as usize) < joints
                    && m.indices.iter().all(|&i| (i as usize) < m.vertices.len())
            });
        bad_index += u32::from(!valid);
        // Everything a loaded asset is used for must be panic-free and finite.
        let mut pose = Pose::new(a.skeleton.clone());
        let mut finite = true;
        for clip in &a.clips {
            for t in [0., 0.3, 0.75, 1., 5.] {
                clip.sample(t, &mut pose)?;
                let f = pose.world.iter().all(|m| m.is_finite());
                if !f {
                    reasons[0] += 1;
                }
                finite &= f;
            }
        }
        for m in &a.meshes {
            let mut out = vec![SurfacePoint::default(); m.vertices.len()];
            m.morphs.apply(m.weights(&pose), &m.vertices, &mut out)?;
            if let Some(i) = m.skin {
                let skin = &a.skins[i as usize];
                let mut palette = BonePalette::new(skin.joints.len());
                palette.update(skin, Some(&pose), Mat4::IDENTITY)?;
                for (p, v) in out.iter().zip(&m.influences) {
                    let p = v.deform(*p, &palette.current)?;
                    finite &= p.position.is_finite();
                }
            }
        }
        nonfinite += u32::from(!finite);
        let mut w = Vec::with_capacity(bytes.len());
        bad_write += u32::from(a.write(&mut w).is_err());
    }
    println!(
        "B1 fuzz: {cases} mutants, {ok} accepted, {bad_index} with an out-of-range index, {nonfinite} give a non-finite pose or vertex ({} clip samples), {bad_write} fail to write, 0 panics",
        reasons[0]
    );
    Ok(())
}

/// Adversarial headers: the largest counts that fit into the file.
#[test]
fn b2_archive_amplification() {
    let peak = || -> Option<u64> {
        let s = std::fs::read_to_string("/proc/self/status").ok()?;
        s.lines()
            .find(|l| l.starts_with("VmHWM"))?
            .split_whitespace()
            .nth(1)?
            .parse()
            .ok()
    };
    let size = 64 << 20;
    let before = peak();
    let mut b = Vec::with_capacity(size);
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&0u32.to_le_bytes()); // joints
    b.extend_from_slice(&0u32.to_le_bytes()); // weights
    b.extend_from_slice(&0u32.to_le_bytes()); // clips
    b.extend_from_slice(&(((size - b.len() - 8) / 4) as u32).to_le_bytes()); // empty skins
    b.resize(size, 0);
    println!(
        "B2 64 MiB of empty skins: parse ok {}, peak RSS {before:?} -> {:?} KiB",
        AnimationAsset::read(&b).is_ok(),
        peak()
    );
}

#[test]
fn a7_quantization_at_world_scale() -> Result<()> {
    for range in [2f32, 100., 1000., 4000.] {
        let times: Vec<_> = (0..1000).map(|i| i as f32 / 30.).collect();
        let keys: Vec<_> = times
            .iter()
            .map(|&t| Vec4::X * (t / times[999] * range))
            .collect();
        let tr = AnimationTrack::compress(
            Channel::Translation,
            0,
            Interpolation::Linear,
            &times,
            &keys,
        )?;
        let worst = keys
            .iter()
            .enumerate()
            .map(|(i, k)| (k.x - tr.values.decode(i).x).abs())
            .fold(0., f32::max);
        println!(
            "A7 root motion over {range} m: worst key error {:.3} mm",
            worst * 1e3
        );
    }
    // One steep tangent shares its range with every other derivative.
    let mut rng = Rng(7);
    let n = 30;
    let times: Vec<_> = (0..n).map(|i| i as f32).collect();
    for spike in [0f32, 1e3, 1e5] {
        let mut keys = Vec::with_capacity(3 * n);
        for i in 0..n {
            let s = Vec4::X * rng.range(-1., 1.);
            keys.extend([
                s,
                Vec4::X * rng.range(-1., 1.),
                if i == n - 1 { Vec4::X * spike } else { s },
            ]);
        }
        let tr =
            AnimationTrack::compress(Channel::Translation, 0, Interpolation::Cubic, &times, &keys)?;
        let worst = (0..2800)
            .map(|i| i as f32 / 100.)
            .map(|t| {
                (spec(Interpolation::Cubic, false, &times, &keys, t).x - f64::from(tr.sample(t).x))
                    .abs()
            })
            .fold(0., f64::max);
        println!(
            "A7 cubic track of +-1 m, unused outgoing tangent {spike} on the last key: worst error {:.3} mm",
            worst * 1e3
        );
    }
    Ok(())
}

#[test]
fn s1_cpu_skinning_matches_f64() -> Result<()> {
    let mut rng = Rng(0x7777_8888_9999_aaaa);
    for scale in [1f32, 1e-2, 1e-3, 4e-4, 1e-4] {
        let (mut pos, mut ang) = (0f64, 0f64);
        for _ in 0..50_000 {
            let s = Vec3::new(
                scale,
                3. * scale,
                scale * if rng.unit() < 0.3 { -1. } else { 1. },
            );
            let bones: [Mat4; 2] = std::array::from_fn(|_| {
                Mat4::from_scale_rotation_translation(s, Quat::IDENTITY, rng.vec(-1., 1.))
            });
            let w = rng.unit();
            let v = Influence {
                joints: [0, 1, 0, 0],
                weights: [w, 1. - w, 0., 0.],
            };
            let p = SurfacePoint {
                position: rng.vec(-1., 1.),
                normal: rng.vec(-1., 1.).normalize_or(Vec3::Y),
            };
            let got = v.deform(p, &bones)?;
            let m = bones[0].as_dmat4() * f64::from(w) + bones[1].as_dmat4() * f64::from(1. - w);
            let want = m.transform_point3(p.position.as_dvec3());
            let n =
                (glam::DMat3::from_mat4(m).inverse().transpose() * p.normal.as_dvec3()).normalize();
            pos = pos.max((want - got.position.as_dvec3()).length());
            ang = ang.max(
                n.dot(got.normal.as_dvec3())
                    .clamp(-1., 1.)
                    .acos()
                    .to_degrees(),
            );
        }
        println!(
            "S1 joint scale {scale:e} x (1,3,+-1): position error {pos:.1e}, normal error {ang:.3} deg"
        );
    }
    let _ = DQuat::IDENTITY;
    Ok(())
}
