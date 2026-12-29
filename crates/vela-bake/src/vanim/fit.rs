//! Model the effect of local errors for allocation. Only the surface pass accepts a clip.
use super::*;

#[derive(Clone, Copy, Default)]
pub struct Gain {
    pub peak: f32,
    pub sum: f64,
}
impl Gain {
    pub fn add(&mut self, x: f32) {
        self.peak = self.peak.max(x);
        self.sum += f64::from(x).powi(2);
    }
}
/// Approximate leverage for planning only. Propagate each point up the rest chain
/// in joint space so that singular rest scales need no inverse.
pub fn probe_gains(job: &Job<'_>, probes: &[surface::Probes]) -> Vec<[Gain; 3]> {
    let joints = &job.asset.rig.skeleton.joints;
    let mut gains = vec![[Gain::default(); 3]; joints.len()];
    for group in probes {
        for &offset in &group.offsets {
            let mut j = group.joint as usize;
            let mut p = offset;
            loop {
                let b = &joints[j];
                gains[j][0].add(1.);
                gains[j][1].add(2. * (p * b.rest.scale).length());
                gains[j][2].add(p.length());
                let Some(parent) = b.parent else {
                    break;
                };
                p = b.rest.matrix().transform_point3(p);
                j = parent as usize;
            }
        }
    }
    gains
}
#[derive(Clone, Copy)]
pub struct Penalty {
    pub mean: f64,
    pub peak: f64,
}
impl Penalty {
    pub fn new(gain: Gain, count: usize, max: f32, rms: f32) -> Self {
        Self {
            mean: gain.sum / count as f64 / (f64::from(rms) * 0.00094).powi(2),
            peak: 0.1 * (f64::from(gain.peak) / (f64::from(max) * 0.00094)).powi(2),
        }
    }
    pub fn include(&mut self, other: Self) {
        self.mean = self.mean.max(other.mean);
        self.peak = self.peak.max(other.peak);
    }
}
pub struct Influence {
    pub joints: Vec<[Gain; 3]>,
    pub weights: Vec<Gain>,
    pub direct: Vec<bool>,
    pub vertices: usize,
}
impl Influence {
    pub fn gather(asset: &v::Asset) -> Result<Self> {
        let s = &asset.rig.skeleton;
        let n = s.joints.len();
        let mut out = Self {
            joints: vec![[Gain::default(); 3]; n],
            weights: vec![Gain::default(); s.weights.len()],
            direct: vec![false; n],
            vertices: 0,
        };
        let mut pose = Pose::new(s.clone());
        pose.reset();
        pose.compose();
        let inverse: Vec<_> = pose
            .world
            .iter()
            .map(|m| {
                if m.determinant().abs() > 0. {
                    m.inverse()
                } else {
                    Mat4::IDENTITY
                }
            })
            .collect();
        let mut w = vec![0.; n];
        for m in &asset.meshes {
            let mut bind = inverse.clone();
            let skin = m.skin.map(|i| &asset.skins[i as usize]);
            if let Some(pal) = skin {
                for (&j, &b) in pal.joints.iter().zip(&pal.inverse_bind) {
                    bind[j as usize] = b;
                }
            }
            out.vertices = out
                .vertices
                .checked_add(m.vertices.len())
                .context("surface size")?;
            for (i, p) in m.vertices.iter().enumerate() {
                w.fill(0.);
                if let Some(pal) = skin {
                    let inf = &m.influences[i];
                    for (&slot, &weight) in inf.joints.iter().zip(&inf.weights) {
                        let j = pal.joints[slot as usize] as usize;
                        w[j] += weight;
                        out.direct[j] |= weight > 0.;
                    }
                } else {
                    w[m.node as usize] = 1.;
                    out.direct[m.node as usize] = true;
                }
                for (j, b) in s.joints.iter().enumerate().rev() {
                    let weight = w[j];
                    if weight == 0. {
                        continue;
                    }
                    if let Some(parent) = b.parent {
                        w[parent as usize] += weight;
                    }
                    let r = bind[j].transform_point3(p.position).length();
                    ensure!(r.is_finite(), "non-finite bind radius");
                    let g = &mut out.joints[j];
                    g[0].add(weight);
                    g[1].add(2. * weight * r);
                    g[2].add(weight * r);
                }
            }
            for (k, deltas) in m.morphs.deltas.chunks_exact(m.vertices.len()).enumerate() {
                let g = &mut out.weights[m.weight_offset as usize + k];
                for d in deltas {
                    g.add(d.position.length());
                }
            }
        }
        Ok(out)
    }
}
pub fn value(x: Local, channel: Channel) -> Vec4 {
    match channel {
        Channel::Rotation => Vec4::from_array(x.rotation.to_array()),
        Channel::Translation => x.translation.extend(0.),
        Channel::Scale => x.scale.extend(0.),
        Channel::Weight => Vec4::ZERO,
    }
}
#[derive(Clone, Copy)]
pub struct Cost {
    pub loss: f64,
    pub bits: f64,
}
impl Cost {
    pub const INVALID: Self = Self {
        loss: f64::INFINITY,
        bits: 0.,
    };
}
pub struct Track {
    pub moving: bool,
    pub descriptor: v::Descriptor,
    pub values: Vec<Vec4>,
    pub rest: Vec4,
    pub costs: [Cost; 23],
}
impl Track {
    pub fn new(target: v::Target, values: Vec<Vec4>, rest: Vec4) -> Self {
        let mut drop = 4;
        let mut shift = 0;
        if target.channel == Channel::Rotation {
            let mut threshold = 0.25;
            for k in 0..4 {
                let low = values.iter().map(|v| v[k].abs()).fold(1., f32::min);
                if low > threshold {
                    drop = k as u8;
                    threshold = low;
                }
            }
        } else {
            let peak = values
                .iter()
                .map(|v| v.abs().max_element())
                .fold(0., f32::max);
            while shift < 7 && peak >= 1.99 * (1 << shift) as f32 {
                shift += 1;
            }
        }
        Self {
            moving: values.first().is_some_and(|&a| {
                values
                    .iter()
                    .any(|&v| v != a && (target.channel != Channel::Rotation || v != -a))
            }),
            descriptor: v::Descriptor {
                target,
                drop,
                shift,
                exponent: 0,
            },
            values,
            rest,
            costs: [Cost::INVALID; 23],
        }
    }
    pub fn code(&self, mut x: Vec4, e: u8) -> Option<[i32; 4]> {
        let d = self.descriptor;
        let k = d.drop as usize;
        if k < 4 {
            if x[k] < 0. {
                x = -x;
            }
            x[k] = x.w;
            x.w = 0.;
        }
        let q = (x * ((1 << e) as f32 / (1 << d.shift) as f32)).round();
        (q.abs().max_element() < (1 << (e + 1)) as f32).then(|| q.to_array().map(|a| a as i32))
    }
    pub fn restore(&self, q: [i32; 4], e: u8) -> Option<Vec4> {
        let step = (1 << self.descriptor.shift) as f32 / (1 << e) as f32;
        self.descriptor
            .restore(
                Vec4::from_array(q.map(|v| v as f32)) * step,
                v::Key::clip(1).at(0),
            )
            .ok()
    }
    pub fn cost(&self, e: u8, penalty: Penalty, required: bool) -> Option<Cost> {
        if e == 0 && required {
            return None;
        }
        let rotation = self.descriptor.target.channel == Channel::Rotation;
        let mut peak = 0f32;
        let mut sum = 0.;
        let mut prev = [0i32; 4];
        let mut last = Vec4::ZERO;
        let mut bits = 0.;
        let mut constant = true;

        for (f, &v) in self.values.iter().enumerate() {
            let x = if e == 0 {
                self.rest
            } else {
                let q = self.code(v, e)?;
                if f > 0 {
                    for i in 0..self.descriptor.lanes() {
                        let d = (q[i] - prev[i]).unsigned_abs();
                        bits += f64::from(33 - d.leading_zeros());
                        constant &= d == 0;
                    }
                }
                prev = q;
                self.restore(q, e)?
            };
            let mut err = v.distance_squared(x);
            if rotation {
                err = err.min((v + x).length_squared());
                // Quantisation must not select the opposite shortest arc around 180°.
                let aligned = if x.dot(v) < 0. { -x } else { x };
                if f > 0 && e != 0 && (last.dot(aligned) < 0.) != (self.values[f - 1].dot(v) < 0.) {
                    return None;
                }
                last = aligned;
            }

            peak = peak.max(err);
            sum += f64::from(err);
        }
        let lanes = self.descriptor.lanes() as f64;
        let bits = if e == 0 {
            0.
        } else {
            6. + lanes * f64::from(e + 2) + if constant { 0. } else { bits + 7. * lanes }
        };
        let loss = sum / self.values.len() as f64 * penalty.mean + f64::from(peak) * penalty.peak;
        loss.is_finite().then_some(Cost { loss, bits })
    }
}
pub struct Plan {
    pub tracks: Vec<Track>,
    pub coverage: v::Coverage,
}
impl Plan {
    pub fn new(job: &Job<'_>) -> Result<Self> {
        Self::sampled(job, 1, &Influence::gather(job.asset)?)
    }
    pub fn sampled(job: &Job<'_>, stride: usize, g: &Influence) -> Result<Self> {
        ensure!(
            job.grid.frames >= 2
                && stride > 0
                && (job.grid.frames as usize - 1).is_multiple_of(stride),
            "invalid sample stride"
        );
        let s = &job.asset.rig.skeleton;
        let opt = job.options;
        let mut protect: Vec<_> = g
            .direct
            .iter()
            .map(|&d| !opt.allow_omissions && !d)
            .collect();
        for &j in &opt.protected {
            protect[j as usize] = true;
        }
        for &(j, _) in &opt.arms {
            protect[j as usize] = true;
        }
        let protected: Vec<_> = protect
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i as u16))
            .collect();
        let probes = surface::Probes::build(job, &protected);
        let gains = probe_gains(job, &probes);
        for p in &probes {
            protect[p.joint as usize] = true;
        }
        let mut coverage = v::Coverage {
            protected,
            rest: Vec::with_capacity(s.joints.len() * 3),
            omitted: Vec::default(),
        };
        let mut tracks = Vec::with_capacity(3 * s.joints.len() + s.weights.len());
        for kind in [
            Channel::Rotation,
            Channel::Translation,
            Channel::Scale,
            Channel::Weight,
        ] {
            let weight = kind == Channel::Weight;
            let n = if weight {
                s.weights.len()
            } else {
                s.joints.len()
            };
            for j in 0..n {
                let target = v::Target::new(kind, j as u16);
                let rest = if weight {
                    Vec4::X * s.weights[j]
                } else {
                    value(s.joints[j].rest, kind)
                };
                let at = |frame: usize| {
                    if weight {
                        Vec4::X * job.input.weights[frame * n + j]
                    } else {
                        value(job.input.locals[frame * n + j], kind)
                    }
                };
                let frames = job.grid.frames as usize;
                let same = |v: Vec4, w: Vec4| v == w || kind == Channel::Rotation && v == -w;
                let required = !weight && protect[j];
                if (0..frames).all(|f| same(at(f), rest)) {
                    if required {
                        coverage.rest.push(target);
                    }
                    continue;
                }
                ensure!(tracks.len() < v::MAX_CHANNELS, "channel count");
                let keys = (0..frames).step_by(stride).map(at).collect();
                let mut t = Track::new(target, keys, rest);
                // Even a pulse entirely between retained keys is a moving input.
                if stride > 1 && !t.moving {
                    let first = at(0);
                    t.moving = (1..frames).any(|f| !same(at(f), first));
                }
                let gain = if weight {
                    g.weights[j]
                } else {
                    g.joints[j][kind as usize]
                };
                if opt.rms() > 0. && opt.max_surface_mm > 0. {
                    let mut penalty = Penalty::new(gain, g.vertices, opt.max_surface_mm, opt.rms());
                    if required {
                        penalty.include(Penalty::new(
                            gains[j][kind as usize],
                            probes.len() * 7,
                            opt.attachment_max(),
                            opt.attachment_rms(),
                        ));
                    }
                    for e in 0..=22 {
                        if let Some(cost) = t.cost(e, penalty, required || !opt.allow_omissions) {
                            t.costs[e as usize] = cost;
                        }
                    }
                }
                tracks.push(t);
            }
        }
        coverage.rest.sort_unstable_by_key(|t| t.word());
        Ok(Self { tracks, coverage })
    }
    pub fn constants(&self, decoded: &v::Asset) -> Result<Vec<v::Target>> {
        let mut out = Vec::with_capacity(self.tracks.len());
        let Some(clip) = decoded.clips.first() else {
            bail!("missing decoded clip");
        };
        let v::Payload::Grid(pages) = &clip.data else {
            return Ok(out);
        };
        let grid = clip.binding.clip.grid()?;
        let width = grid.tracks.len();
        let mut active = self.tracks.iter().filter(|t| t.descriptor.exponent > 0);
        for (i, d) in grid.tracks.iter().enumerate() {
            let t = active.next().context("missing source track")?;
            ensure!(d.target == t.descriptor.target, "channel mismatch");
            let same =
                |x: Vec4, y: Vec4| x == y || (d.target.channel == Channel::Rotation && x == -y);
            if !t.moving {
                continue;
            }
            let key = *pages
                .first()
                .and_then(|p| p.keys.get(i))
                .context("missing decoded keys")?;
            if pages
                .iter()
                .all(|page| page.keys.chunks_exact(width).all(|row| same(row[i], key)))
            {
                out.push(d.target);
            }
        }
        Ok(out)
    }
    pub fn select(&mut self, limit: f64) -> bool {
        for track in &mut self.tracks {
            let Some(first) = track.costs.iter().position(|v| v.loss.is_finite()) else {
                return false;
            };
            track.descriptor.exponent = first as u8;
        }
        loop {
            let mut total = 0.;
            let mut best = (0., 0, 0);
            for (j, t) in self.tracks.iter().enumerate() {
                let e = t.descriptor.exponent as usize;
                let now = t.costs[e];
                total += now.loss;
                for (next, c) in t.costs.iter().enumerate().skip(e + 1) {
                    let score = (now.loss - c.loss) / (c.bits - now.bits).max(1.);
                    if score > best.0 {
                        best = (score, j, next);
                    }
                }
            }
            if total <= limit || best.0 <= 0. {
                return true;
            }
            self.tracks[best.1].descriptor.exponent = best.2 as u8;
        }
    }
}
