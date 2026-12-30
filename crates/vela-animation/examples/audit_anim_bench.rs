//! Audit bench: CPU cost of one character and of a crowd. Run:
//! cargo run --release -j 6 -p vela-animation --features blending,skinning,morph-targets --example audit_anim_bench
use glam::{Affine3A, Mat4, Quat, Vec3, Vec4};
use std::{hint::black_box, sync::Arc, time::Instant};
use vela_animation::*;

pub const JOINTS: u32 = 64;

/// A sampled export: every joint has T, R and S on the same 30 Hz timeline.
/// Rotations move; T and S are constant except on the root.
pub fn clip(seconds: f32) -> Result<Arc<AnimationClip>> {
    let n = (seconds * 30.) as usize + 1;
    let times: Vec<_> = (0..n).map(|i| i as f32 / 30.).collect();
    let mut tracks = Vec::with_capacity(3 * JOINTS as usize);
    let mut keys = Vec::with_capacity(n);
    for j in 0..JOINTS {
        keys.clear();
        keys.extend(times.iter().map(|&t| {
            if j == 0 {
                Vec3::new(t, 1., 0.).extend(0.)
            } else {
                Vec3::Y.extend(0.) * 0.1
            }
        }));
        tracks.push(AnimationTrack::compress(
            Channel::Translation,
            j,
            Interpolation::Linear,
            &times,
            &keys,
        )?);
        keys.clear();
        keys.extend(times.iter().map(|&t| {
            Vec4::from(Quat::from_axis_angle(
                Vec3::new(1., 0.3, j as f32 * 0.1).normalize(),
                0.6 * (t * 5. + j as f32).sin(),
            ))
        }));
        tracks.push(AnimationTrack::compress(
            Channel::Rotation,
            j,
            Interpolation::Linear,
            &times,
            &keys,
        )?);
        keys.clear();
        keys.resize(n, Vec4::ONE);
        tracks.push(AnimationTrack::compress(
            Channel::Scale,
            j,
            Interpolation::Linear,
            &times,
            &keys,
        )?);
    }
    Ok(Arc::new(AnimationClip::new("walk", tracks)))
}

/// Same output contract as AnimationClip::sample_local: one key search per
/// shared timeline and a corrected nlerp in place of slerp.
pub fn sample_shared(clip: &AnimationClip, t: f32, pose: &mut Pose) {
    pose.reset();
    let (mut timeline, mut hi): (&[f32], usize) = (&[], usize::MAX);
    for track in &clip.tracks {
        let i = track.index as usize;
        let v = if track.times.len() == 1 {
            track.values.decode(0)
        } else {
            // A baker would store the timeline id; here compare the end points.
            if timeline.len() != track.times.len() || timeline[1] != track.times[1] {
                timeline = &track.times;
                hi = timeline.partition_point(|&k| k <= t);
            }
            let lo = hi.saturating_sub(1);
            if hi == 0 || hi == timeline.len() {
                track.values.decode(lo)
            } else {
                let u = (t - timeline[lo]) / (timeline[hi] - timeline[lo]);
                let a = track.values.decode(lo);
                let b = track.values.decode(hi);
                if track.channel == Channel::Rotation {
                    fast_slerp(a, b, u)
                } else {
                    a + (b - a) * u
                }
            }
        };
        match track.channel {
            Channel::Translation => pose.local[i].translation = v.truncate(),
            Channel::Scale => pose.local[i].scale = v.truncate(),
            Channel::Rotation => pose.local[i].rotation = Quat::from_vec4(v.normalize()),
            _ => {}
        }
    }
}
/// Eberly-style time correction (after Zeux, "Approximating slerp").
#[inline]
pub fn fast_slerp(a: Vec4, b: Vec4, t: f32) -> Vec4 {
    let dot = a.dot(b);
    let d = dot.abs();
    let k = 1.0904 + d * (-3.2452 + d * (3.55645 - d * 1.43519));
    let h = 0.848013 + d * (-1.06021 + d * 0.215638);
    let m = t - 0.5;
    let k = k * m * m + h;
    let ot = t + t * m * (t - 1.) * k;
    (a * (1. - ot) + b * (ot * dot.signum())).normalize()
}
pub fn compose_affine(pose: &Pose, out: &mut [Affine3A]) {
    for (i, (l, j)) in pose.local.iter().zip(&pose.skeleton.joints).enumerate() {
        let m = Affine3A::from_scale_rotation_translation(l.scale, l.rotation, l.translation);
        out[i] = j.parent.map_or(m, |p| out[p as usize] * m);
    }
}

pub struct Samples(pub Vec<f64>);
impl Samples {
    pub fn print(&mut self, label: &str) -> f64 {
        self.0.sort_by(f64::total_cmp);
        let n = self.0.len();
        println!(
            "{label}: median {:.0} ns, p10 {:.0}, p90 {:.0}",
            self.0[n / 2],
            self.0[n / 10],
            self.0[n * 9 / 10]
        );
        self.0[n / 2]
    }
}
/// Interleave all variants so that load on the machine hits each alike.
pub fn run(
    labels: &[&str],
    rounds: usize,
    inner: usize,
    mut f: impl FnMut(usize, usize),
) -> Vec<f64> {
    let mut all: Vec<_> = labels
        .iter()
        .map(|_| Samples(Vec::with_capacity(rounds)))
        .collect();
    for round in 0..rounds + 5 {
        for k in 0..labels.len() {
            let k = (k + round) % labels.len();
            let start = Instant::now();
            for i in 0..inner {
                f(k, i);
            }
            if round >= 5 {
                all[k]
                    .0
                    .push(start.elapsed().as_secs_f64() * 1e9 / inner as f64);
            }
        }
    }
    labels
        .iter()
        .zip(&mut all)
        .map(|(l, s)| s.print(l))
        .collect()
}

pub fn main() -> Result<()> {
    println!(
        "load average {}",
        std::fs::read_to_string("/proc/loadavg")
            .unwrap_or_default()
            .trim()
    );
    let parents = |i: u32| {
        if i == 0 {
            None
        } else if i % 8 == 1 {
            Some(0)
        } else {
            Some(i - 1)
        }
    };
    let skeleton = Arc::new(Skeleton::new(
        (0..JOINTS)
            .map(|i| Joint {
                name: String::new(),
                parent: parents(i),
                rest: Local::default(),
            })
            .collect(),
    )?);
    for seconds in [1f32, 10., 120.] {
        let clip = clip(seconds)?;
        let bytes: usize = clip
            .tracks
            .iter()
            .map(|t| t.times.len() * 4 + t.values.keys.len() * 8)
            .sum();
        let times: usize = clip.tracks.iter().map(|t| t.times.len() * 4).sum();
        println!(
            "\nclip {seconds} s, {} tracks, {} KiB keys+times, {:.0} % of them repeated timelines",
            clip.tracks.len(),
            bytes / 1024,
            100. * times as f64 * (1. - 1. / f64::from(JOINTS)) / bytes as f64
        );
        let (mut a, mut b) = (Pose::new(skeleton.clone()), Pose::new(skeleton.clone()));
        let mut worst = 0f32;
        for i in 0..4000 {
            let t = i as f32 * seconds / 4000.;
            clip.sample_local(t, &mut a)?;
            sample_shared(&clip, t, &mut b);
            for (x, y) in a.local.iter().zip(&b.local) {
                let (p, q) = (Vec4::from(x.rotation), Vec4::from(y.rotation));
                worst = worst.max(2. * (p - q).length().min((p + q).length()));
                worst = worst.max((x.translation - y.translation).abs().max_element());
            }
        }
        println!("parity of the shared-timeline variant: worst {worst:.1e} (rad or m)");
        let t = |i: usize| (i as f32 * 0.618_034).fract() * seconds;
        let mut affine = vec![Affine3A::IDENTITY; JOINTS as usize];
        let mut status = Ok(());
        let ns = run(
            &[
                "sample_local",
                "shared timeline + fast slerp",
                "compose Mat4",
                "compose Affine3A",
            ],
            60,
            400,
            |k, i| match k {
                0 => status = status.and(clip.sample_local(t(i), black_box(&mut a))),
                1 => sample_shared(&clip, t(i), black_box(&mut b)),
                2 => black_box(&mut a).compose(),
                _ => compose_affine(black_box(&a), black_box(&mut affine)),
            },
        );
        status?;
        println!(
            "sampling x{:.2}, compose x{:.2}",
            ns[0] / ns[1],
            ns[2] / ns[3]
        );
    }
    // Crowd: independent mixers, one palette each, single thread.
    let clip = clip(10.)?;
    let skin = Skin::bind(
        &Pose::new(skeleton.clone()),
        (0..JOINTS).collect(),
        Mat4::IDENTITY,
    )?;
    println!();
    for count in [1000usize, 10_000] {
        let mut crowd = Vec::with_capacity(count);
        for i in 0..count {
            let mut m = AnimationMixer::new(skeleton.clone(), clip.clone())?;
            m.seek((i as f32 * 0.618_034).fract() * 10.)?;
            crowd.push((m, BonePalette::new(JOINTS as usize)));
        }
        let mut status = Ok(());
        let labels = ["full rate", "stride 4"];
        let rounds = if count > 1000 { 30 } else { 60 };
        let ns = run(&labels, rounds, 1, |k, _| {
            for (i, (m, p)) in crowd.iter_mut().enumerate() {
                let lod = AnimationLod {
                    stride: if k == 0 { 1 } else { 4 },
                    phase: i as u32,
                    visible: true,
                };
                match m.update(1. / 60., lod) {
                    Ok(due) => {
                        status = status.and(p.update(&skin, due.then_some(&m.pose), Mat4::IDENTITY))
                    }
                    Err(e) => status = Err(e),
                }
            }
        });
        status?;
        println!(
            "{count} characters x {JOINTS} joints: {:.2} ms full rate, {:.2} ms stride 4, {:.0} ns per joint",
            ns[0] / 1e6,
            ns[1] / 1e6,
            ns[0] / count as f64 / f64::from(JOINTS)
        );
    }
    Ok(())
}
