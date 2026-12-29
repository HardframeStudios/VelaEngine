use super::*;
use vela::glam::{Quat, Vec3A};

#[derive(Clone, Copy, Debug, Default)]
pub struct ErrorStats {
    pub max_mm: f32,
    pub rms_mm: f64,
    pub samples: u64,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Measurement {
    pub all: ErrorStats,
    pub without_cuts: ErrorStats,
    pub observed_m_s: f32,
    /// Maximum local T/S distance or sign-invariant rotation chord along a protected chain.
    pub protected_peak: f32,
    pub mesh: usize,
    pub vertex: usize,
    pub seconds: f64,
}
#[derive(Default)]
pub struct Sum {
    pub peak: f32,
    pub sum: f64,
    pub count: u64,
}
impl Sum {
    pub fn add(&mut self, peak: f32, sum: f64, n: usize) -> Result<()> {
        self.peak = self.peak.max(peak);
        self.sum += sum;
        self.count = self.count.checked_add(n as u64).context("sample count")?;
        Ok(())
    }
    pub fn stats(self) -> ErrorStats {
        ErrorStats {
            max_mm: self.peak.sqrt() * 1000.,
            rms_mm: (self.sum / self.count as f64).sqrt() * 1000.,
            samples: self.count,
        }
    }
}
pub struct Sample {
    pub pose: Pose,
    pub palettes: Vec<Vec<Mat4>>,
}
impl Sample {
    pub fn new(asset: &v::Asset) -> Self {
        Self {
            pose: Pose::new(asset.rig.skeleton.clone()),
            palettes: asset
                .skins
                .iter()
                .map(|s| vec![Mat4::IDENTITY; s.joints.len()])
                .collect(),
        }
    }
    pub fn compose(&mut self, asset: &v::Asset) {
        self.pose.compose();
        for (skin, out) in asset.skins.iter().zip(&mut self.palettes) {
            for ((m, &j), &b) in out.iter_mut().zip(&skin.joints).zip(&skin.inverse_bind) {
                *m = self.pose.world[j as usize] * b;
            }
        }
    }
    #[inline]
    pub fn point(&self, m: &Primitive, i: usize) -> Vec3 {
        let mut p = m.vertices[i].position;
        if !m.morphs.deltas.is_empty() {
            for (d, &w) in m
                .morphs
                .deltas
                .chunks_exact(m.vertices.len())
                .zip(&self.pose.weights[m.weight_offset as usize..])
            {
                p += d[i].position * w;
            }
        }
        let Some(k) = m.skin else {
            return self.pose.world[m.node as usize].transform_point3(p);
        };
        let pal = &self.palettes[k as usize];
        let inf = &m.influences[i];
        let mut x = Vec3::ZERO;
        for (&j, &w) in inf.joints.iter().zip(&inf.weights) {
            if w > 0. {
                x += pal[j as usize].transform_point3(p) * w;
            }
        }
        x
    }
}
/// Evaluate both poses with one palette lookup per influence, in original summation order.
#[inline]
pub fn pair(
    p: Vec3,
    inf: &vela_animation::Influence,
    source: &[Mat4],
    decoded: &[Mat4],
) -> (Vec3, Vec3) {
    let p = Vec3A::from(p);
    let mut x = Vec3A::ZERO;
    let mut y = Vec3A::ZERO;
    for (&j, &w) in inf.joints.iter().zip(&inf.weights) {
        if w > 0. {
            x += source[j as usize].transform_point3a(p) * w;
            y += decoded[j as usize].transform_point3a(p) * w;
        }
    }
    (x.into(), y.into())
}
/// Include every rational source key and every f32 RAW key, counting coincidences once.
pub fn times<'a>(job: &'a Job<'_>, raw: Option<&'a v::Raw>) -> impl Iterator<Item = f64> + 'a {
    let mut extra = raw
        .and_then(|r| r.times.first())
        .into_iter()
        .flatten()
        .map(|&x| f64::from(x))
        .peekable();
    let steps = u64::from(job.subdivisions);
    let end = u64::from(job.grid.frames - 1) * steps;
    let mut tick = 0;
    std::iter::from_fn(move || {
        if tick > end && extra.peek().is_none() {
            return None;
        }
        let t = if tick > end {
            f64::INFINITY
        } else {
            (tick as f64 / steps as f64) * f64::from(job.grid.denominator)
                / f64::from(job.grid.numerator)
        };
        let time = if extra.peek().is_some_and(|&x| x < t) {
            extra.next()?
        } else {
            if extra.peek() == Some(&t) {
                extra.next();
            }
            tick += 1;
            t
        };
        Some(time)
    })
}
pub struct Protection {
    pub peak: f32,
    pub errors: Vec<[f32; 3]>,
}
impl Protection {
    /// Check the actual decoded interpolation before spending a full surface pass.
    pub fn check(job: &Job<'_>, decoded: &v::Asset) -> Result<Self> {
        let a = job.asset;
        let clip = decoded.clips.first().context("missing decoded clip")?;
        if clip.binding.clip.coverage.protected.is_empty() {
            return Ok(Self {
                peak: 0.,
                errors: Vec::default(),
            });
        }
        let joints = &a.rig.skeleton.joints;
        let mut required = vec![false; joints.len()];
        for &j in &clip.binding.clip.coverage.protected {
            required[j as usize] = true;
        }
        for (i, j) in joints.iter().enumerate().rev() {
            if required[i]
                && let Some(p) = j.parent
            {
                required[p as usize] = true;
            }
        }
        let protected: Vec<_> = required
            .iter()
            .enumerate()
            .filter_map(|(j, &b)| b.then_some(j))
            .collect();
        let raw = match &clip.data {
            v::Payload::Raw(raw) => Some(raw),
            _ => None,
        };
        let mut scratch = vec![Vec4::ZERO; raw.map_or(0, |r| r.curves.len())];
        let mut src = Pose::new(a.rig.skeleton.clone());
        let mut dst = Pose::new(a.rig.skeleton.clone());
        let mut errors = vec![[0f32; 3]; joints.len()];
        let mut peak = 0f32;
        for time in times(job, raw) {
            job.sample_source(time, &mut src)?;
            clip.sample_local(time, false, &mut dst, &mut scratch)?;
            for &j in &protected {
                let x = src.local[j];
                let y = dst.local[j];
                let r = Vec4::from_array(x.rotation.to_array());
                let q = Vec4::from_array(y.rotation.to_array());
                let distances = [
                    x.translation.distance(y.translation),
                    r.distance(q).min(r.distance(-q)),
                    x.scale.distance(y.scale),
                ];
                for (err, d) in errors[j].iter_mut().zip(distances) {
                    ensure!(d.is_finite(), "non-finite protected sample");
                    *err = err.max(d);
                    peak = peak.max(d);
                }
            }
        }
        Ok(Self { peak, errors })
    }
    pub fn refine(&self, plan: &mut fit::Plan, limit: f32) -> bool {
        let mut changed = false;
        for t in &mut plan.tracks {
            let d = &mut t.descriptor;
            let target = d.target;
            if target.channel == Channel::Weight
                || self.errors[target.index as usize][target.channel as usize] <= limit
            {
                continue;
            }
            let e = d.exponent as usize;
            t.costs[..=e].fill(fit::Cost::INVALID);
            let Some(better) = t.costs.iter().position(|v| v.loss.is_finite()) else {
                return false;
            };
            d.exponent = better as u8;
            changed = true;
        }
        changed
    }
}
pub fn measure(job: &Job<'_>, decoded: &v::Asset) -> Result<Measurement> {
    let a = job.asset;
    let clip = decoded.clips.first().context("missing decoded clip")?;
    let raw = match &clip.data {
        v::Payload::Raw(raw) => Some(raw),
        _ => None,
    };
    let mut scratch = vec![Vec4::ZERO; raw.map_or(0, |r| r.curves.len())];
    let mut src = Sample::new(a);
    let mut dst = Sample::new(a);
    let mut last: Vec<_> = a
        .meshes
        .iter()
        .map(|m| vec![Vec3::ZERO; m.vertices.len()])
        .collect();
    let (mut full, mut clean) = (Sum::default(), Sum::default());
    let mut worst = Measurement::default();
    let mut prev = None;
    for time in times(job, raw) {
        let at = job.grid.position(time, false)?;
        let frame = at.block * job.grid.intervals + at.frame as u32;
        let cut = at.fraction > 0.
            && at.fraction < 1.
            && job.input.cuts.binary_search(&(frame + 1)).is_ok();
        job.sample_source(time, &mut src.pose)?;
        clip.sample_local(time, false, &mut dst.pose, &mut scratch)?;
        src.compose(a);
        dst.compose(a);
        let mut speed2 = 0f32;
        for (k, (m, previous)) in a.meshes.iter().zip(&mut last).enumerate() {
            let (mut peak, mut sum, mut index) = (0f32, 0f64, 0);
            let mut visit = |i: usize, p: &mut Vec3, x: Vec3, y: Vec3| {
                let d = x.distance_squared(y);
                let delta = p.distance_squared(y);
                *p = y;
                speed2 = speed2.max(delta);
                sum += f64::from(d);
                if d > peak {
                    peak = d;
                    index = i;
                }
            };
            if let Some(skin) = m.skin
                && m.morphs.deltas.is_empty()
            {
                let source = &src.palettes[skin as usize];
                let decoded = &dst.palettes[skin as usize];
                for (i, ((p, v), inf)) in previous
                    .iter_mut()
                    .zip(&m.vertices)
                    .zip(&m.influences)
                    .enumerate()
                {
                    let (x, y) = pair(v.position, inf, source, decoded);
                    visit(i, p, x, y);
                }
            } else {
                for (i, p) in previous.iter_mut().enumerate() {
                    visit(i, p, src.point(m, i), dst.point(m, i));
                }
            }
            ensure!(sum.is_finite(), "non-finite surface displacement");
            if peak > full.peak {
                worst.mesh = k;
                worst.vertex = index;
                worst.seconds = time;
            }
            full.add(peak, sum, m.vertices.len())?;
            if !cut {
                clean.add(peak, sum, m.vertices.len())?;
            }
        }
        if let Some(t0) = prev {
            let dt: f64 = time - t0;
            ensure!(dt > 0., "duplicate validation time");
            let speed = (f64::from(speed2.sqrt()) / dt) as f32;
            ensure!(speed.is_finite(), "non-finite surface speed");
            worst.observed_m_s = worst.observed_m_s.max(speed);
        }
        prev = Some(time);
    }
    worst.all = full.stats();
    worst.without_cuts = clean.stats();
    Ok(worst)
}
/// Probe one higher precision at a time through the whole hierarchy. Every accepted
/// change is encoded again and subjected to the full pass, including the SIMD path.
pub fn improve(
    job: &Job<'_>,
    plan: &mut fit::Plan,
    decoded: &v::Asset,
    worst: &Measurement,
) -> Result<bool> {
    let a = job.asset;
    let m = &a.meshes[worst.mesh];
    let mut sample = Sample::new(a);
    let t = worst.seconds;
    job.sample_source(t, &mut sample.pose)?;
    sample.compose(a);
    let goal = sample.point(m, worst.vertex);
    decoded.clips[0].sample_local(t, false, &mut sample.pose, &mut [])?;
    sample.compose(a);
    let before = goal.distance_squared(sample.point(m, worst.vertex));
    let at = job.grid.position(t, false)?;
    let f = (at.block * job.grid.intervals) as usize + at.frame;
    let mut best = (0., 0, 0);
    for (i, track) in plan.tracks.iter().enumerate() {
        let d = track.descriptor;
        let j = d.target.index as usize;
        let old = if d.target.channel == Channel::Weight {
            Vec4::X * sample.pose.weights[j]
        } else {
            fit::value(sample.pose.local[j], d.target.channel)
        };
        for e in d.exponent + 1..=(d.exponent + 4).min(22) {
            if !track.costs[e as usize].loss.is_finite() {
                continue;
            }
            let key = |i: usize| {
                track
                    .code(track.values[i], e)
                    .and_then(|q| track.restore(q, e))
                    .context("invalid refinement")
            };
            let (x, y) = (key(f)?, key(f + 1)?);
            let value = if d.target.channel == Channel::Rotation {
                Vec4::from_array(
                    Quat::from_array(x.to_array())
                        .slerp(Quat::from_array(y.to_array()), at.fraction)
                        .to_array(),
                )
            } else {
                x.lerp(y, at.fraction)
            };
            v::assign(&mut sample.pose, d.target, value, v::Key::clip(1).at(0))?;
            sample.compose(a);
            let after = goal.distance_squared(sample.point(m, worst.vertex));
            let gain = (before - after) / f32::from(e - d.exponent);
            if gain > best.0 {
                best = (gain, i, e);
            }
        }
        v::assign(&mut sample.pose, d.target, old, v::Key::clip(1).at(0))?;
    }
    if best.0 <= 0. {
        return Ok(false);
    }
    plan.tracks[best.1].descriptor.exponent = best.2;
    Ok(true)
}
