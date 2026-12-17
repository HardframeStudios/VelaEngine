//! Exposure, bloom, display-curve and controller PoCs.
use crate::rig::*;
use anyhow::Result;
use vela::{post::*, prelude::*};

fn auto() -> PostSettings {
    let mut s = PostSettings::linear();
    s.exposure = Exposure {
        min_gain: 1e-3,
        max_gain: 1e3,
        ..PostSettings::default().exposure
    };
    s
}

/// Residual error after the exponential adaptation has had 30 simulated seconds.
pub fn adaptation(rig: &Rig) -> Result<()> {
    println!("fps | direction | gain after 30 s / target (EV)");
    let n = 64usize;
    for fps in [30u32, 60, 144, 240, 500] {
        for (label, from, to) in [("brighten", 0.36f32, 0.18f32), ("darken", 0.18, 0.36)] {
            let mut view = View::new(rig, [n as u32; 2], [n as u32; 2], auto());
            let depth = vec![0f32; n * n];
            for i in 0..=fps * 30 {
                if i < 2 {
                    view.upload(
                        &vec![Vec3::splat(if i == 0 { from } else { to }); n * n],
                        &depth,
                    );
                }
                view.encode(PostFrame {
                    delta_seconds: 1. / fps as f32,
                    ..Default::default()
                });
            }
            let gain = view.read()?[0][0] / to;
            println!(
                "{fps:>3} | {label:>8} | {:+.4}",
                (gain / (0.18 / to)).log2()
            );
        }
    }
    Ok(())
}

/// The fixed 32x32 bilinear meter against the same histogram over every pixel.
pub fn sampling(rig: &Rig) -> Result<()> {
    let size = [1920u32, 1080];
    println!("night street (3 px lamps, 0.4 % of the frame), camera pans 1.7 px/frame");
    let count = (size[0] * size[1]) as usize;
    let depth = vec![0.01f32; count];
    let mut s = auto();
    s.exposure.percentiles = [0., 1.];
    for percentiles in [[0., 1.], [0.05, 0.95]] {
        s.exposure.percentiles = percentiles;
        let mut view = View::new(rig, size, size, s);
        let mut ev = Vec::with_capacity(64);
        let mut color = vec![Vec3::ZERO; count];
        for frame in 0..64 {
            let pan = frame as f32 * 1.7;
            for (i, c) in color.iter_mut().enumerate() {
                let x = (i as u32 % size[0]) as f32 + pan;
                let y = (i as u32 / size[0]) as f32;
                let lamp = x.rem_euclid(47.) < 3. && y.rem_euclid(48.) < 3.;
                *c = Vec3::splat(if lamp { 60. } else { 0.02 });
            }
            view.upload(&color, &depth);
            view.post.reset_history();
            view.encode(PostFrame::default());
            let i = (size[0] * 24 + 24) as usize;
            ev.push((view.read()?[i][0] / color[i].x).log2());
        }
        // Exact: the same log-average over all pixels (lamps cover 9/2256).
        let share = 9. / (47. * 48.);
        let mean = (1. - share) * 0.02f32.log2() + share * 60f32.log2();
        let exact = if percentiles[0] == 0. {
            0.18f32.log2() - mean
        } else {
            (0.18f32 / 0.02).log2()
        };
        let avg = ev.iter().sum::<f32>() / 64.;
        let sd = (ev.iter().map(|e| (e - avg).powi(2)).sum::<f32>() / 64.).sqrt();
        println!(
            "percentiles {percentiles:?}: exact gain {exact:+.3} EV, engine mean {avg:+.3}, sd {sd:.3}, range {:.3}",
            ev.iter().copied().fold(f32::MIN, f32::max)
                - ev.iter().copied().fold(f32::MAX, f32::min)
        );
    }
    Ok(())
}

/// Bloom energy, display curve monotonicity, sun disc weight, controller loop.
pub fn invariants(rig: &Rig) -> Result<()> {
    let cells = (0..256)
        .filter(|i| ((i % 16) as f32 - 7.5).powi(2) + ((i / 16) as f32 - 7.5).powi(2) <= 64.)
        .count();
    println!("solar disc cells: {cells} (shader divides by 208)");
    let n = 256u32;
    let mut s = PostSettings::linear();
    s.bloom = Bloom {
        threshold: 0.,
        knee: 0.,
        strength: 1.,
        ..PostSettings::default().bloom
    };
    for anamorphic in [0., 1.] {
        s.bloom.anamorphic = anamorphic;
        let mut view = View::new(rig, [n; 2], [n; 2], s);
        let mut color = vec![Vec3::ZERO; (n * n) as usize];
        color[(n * n / 2 + n / 2) as usize] = Vec3::splat(4.);
        view.upload(&color, &vec![0.; (n * n) as usize]);
        view.encode(PostFrame::default());
        let total: f32 = view.read()?.iter().map(|c| c[0]).sum();
        println!(
            "bloom of a 4.0 impulse, anamorphic {anamorphic}: added energy {:.3} (expected <= 4/(1+4/256) = 3.94)",
            total - 4.
        );
    }
    for peak in [1., 2., 4., 10.] {
        let mut s = PostSettings::linear();
        s.color.filmic = true;
        s.color.peak_white = peak;
        let mut view = View::new(rig, [n; 2], [n; 2], s);
        let count = (n * n) as usize;
        let mut color = Vec::with_capacity(count);
        color.extend((0..count).map(|i| Vec3::splat((i as f32 / count as f32 * 20. - 8.).exp2())));
        view.upload(&color, &vec![0.; count]);
        view.encode(PostFrame::default());
        let out = view.read()?;
        let drops = out.windows(2).filter(|w| w[1][0] < w[0][0] - 2e-4).count();
        let max = out.iter().map(|c| c[0]).fold(0., f32::max);
        println!(
            "filmic peak_white {peak}: {drops} non-monotonic steps over 2^-8..2^12, max {max:.3}"
        );
    }
    Ok(())
}

pub fn controller() {
    println!(
        "load step 1x -> k x at 60 Hz budget 16.7 ms; cost = 2 ms + 12 ms * k * scale^2; one sample every 3 frames, 2 frames late"
    );
    println!("k | frames until within budget*1.04 | scale | changes in the last 600 frames");
    for load in [1.5f32, 2., 3., 6.] {
        let config = DynamicResolution::default();
        let mut c = ResolutionController::default();
        c.update([1920, 1080], config, None);
        let cost = |s: f32, k: f32| 2. + 12. * k * s * s;
        let mut queue = [1f32; 3];
        let (mut settled, mut changes) = (None, 0);
        for i in 0..1800 {
            let k = if i < 300 { 1. } else { load };
            let before = c.scale;
            let sample = (i % 3 == 0).then(|| cost(queue[0], k));
            c.update([1920, 1080], config, sample);
            queue = [queue[1], queue[2], c.scale];
            changes += u32::from(i >= 1200 && c.scale != before);
            if i >= 300 && settled.is_none() && cost(c.scale, k) <= config.target_ms * 1.04 {
                settled = Some(i - 300);
            }
        }
        println!("{load} | {settled:?} | {:.4} | {changes}", c.scale);
    }
}
