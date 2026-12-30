//! Lossless f32 curves. Times are shared within a RAW0 section.
use super::*;
use crate::{Channel, Interpolation, Pose};
use glam::{Quat, Vec4};

pub const MAX_KEYS: usize = 16_000_000;
#[derive(Debug)]
pub struct Curve {
    pub target: Target,
    pub interpolation: Interpolation,
    pub timeline: u16,
    /// Cubic keys store incoming derivative, value and outgoing derivative, in this order.
    pub values: Vec<Vec4>,
}
pub fn components(channel: Channel) -> usize {
    match channel {
        Channel::Rotation => 4,
        Channel::Weight => 1,
        _ => 3,
    }
}
impl Curve {
    pub fn stride(&self) -> usize {
        if self.interpolation == Interpolation::Cubic {
            3
        } else {
            1
        }
    }
    pub fn sample(&self, times: &[f32], time: f64, at: Location) -> Result<Vec4> {
        let stride = self.stride();
        at.ensure(
            !times.is_empty()
                && times.len().checked_mul(stride) == Some(self.values.len())
                && time.is_finite(),
            "curve length/time",
        )?;
        let i = times
            .partition_point(|t| f64::from(*t) <= time)
            .saturating_sub(1);
        let k = i * stride + stride / 2;
        let a = self.values[k];
        if i + 1 == times.len()
            || time <= f64::from(times[i])
            || self.interpolation == Interpolation::Step
        {
            return Ok(a);
        }
        let dt = f64::from(times[i + 1]) - f64::from(times[i]);
        at.ensure(dt > 0. && dt.is_finite(), "time interval")?;
        let u = ((time - f64::from(times[i])) / dt) as f32;
        let b = self.values[k + stride];
        let rotation = self.target.channel == Channel::Rotation;
        let mut v = if self.interpolation == Interpolation::Cubic {
            let u2 = u * u;
            let u3 = u2 * u;
            a * (2. * u3 - 3. * u2 + 1.)
                + b * (3. * u2 - 2. * u3)
                + (self.values[k + 1] * (u3 - 2. * u2 + u) + self.values[k + 2] * (u3 - u2))
                    * dt as f32
        } else if rotation {
            Vec4::from_array(
                Quat::from_array(a.to_array())
                    .slerp(Quat::from_array(b.to_array()), u)
                    .to_array(),
            )
        } else {
            a.lerp(b, u)
        };
        if rotation {
            v = v
                .try_normalize()
                .ok_or(at.error("degenerate RAW rotation"))?;
        }
        at.ensure(v.is_finite(), "RAW interpolation overflow")?;
        Ok(v)
    }
}
#[derive(Debug, Default)]
pub struct Raw {
    pub times: Vec<Vec<f32>>,
    pub curves: Vec<Curve>,
}
impl Raw {
    pub fn section(&self, id: u32, limits: Limits) -> Result<Section> {
        let mut w = Output::new(Key::new(RAW, id, 0), limits.section_limit(RAW));
        w.count(self.times.len())?;
        for t in &self.times {
            w.count(t.len())?;
            w.floats(t)?;
        }
        for c in &self.curves {
            let n = self
                .times
                .get(c.timeline as usize)
                .ok_or(w.at().error("timeline index"))?
                .len();
            w.at().ensure(
                n.checked_mul(c.stride()) == Some(c.values.len()),
                "curve length",
            )?;
            w.word(u32::from(c.target.index))?;
            w.push(&[c.target.channel as u8, c.interpolation as u8, 0, 0])?;
            w.word(u32::from(c.timeline))?;
            let lanes = components(c.target.channel);
            for v in &c.values {
                w.at().ensure(
                    v.to_array()[lanes..].iter().all(|x| *x == 0.),
                    "unused RAW component",
                )?;
                w.floats(&v.to_array()[..lanes])?;
            }
        }
        w.finish()
    }
    pub fn read(
        mut r: Input<'_>,
        clip: &Clip,
        rig: &Rig,
        access: Access<'_>,
        b: &mut Budget,
    ) -> Result<Self> {
        let Layout::Raw { duration, channels } = clip.layout else {
            return Err(r.start.error("expected RAW"));
        };
        r.start.ensure(
            channels <= MAX_CHANNELS && r.start.key == Key::new(RAW, clip.id, 0),
            "RAW key",
        )?;
        let n = r.count(channels, 8, "timelines")?;
        let mut times = b.vector(n, r.at())?;
        let mut remaining = MAX_KEYS;
        for _ in 0..n {
            let at = r.at();
            let k = r.count(remaining, 4, "time count")?;
            remaining -= k;
            at.ensure(k > 0, "empty timeline")?;
            let mut line = b.vector(k, at)?;
            for _ in 0..k {
                let loc = r.at();
                let v = r.float()?;
                loc.ensure(
                    v >= 0. && v <= duration && line.last().is_none_or(|last| *last < v),
                    "key time",
                )?;
                line.push(v)
            }
            times.push(line);
        }
        r.at()
            .ensure(channels <= (r.bytes.len() - r.pos) / 16, "RAW track count")?;
        let mut curves = b.vector(channels, r.at())?;
        let mut targets: Vec<Target> = b.vector(channels, r.at())?;
        remaining = MAX_KEYS;
        for _ in 0..channels {
            let at = r.at();
            let index = r.word()?;
            let channel = r.byte()?;
            let mode = r.byte()?;
            at.ensure(
                index <= 65535 && channel < 4 && r.short()? == 0,
                "RAW descriptor",
            )?;
            let target = Target::from_word(index | u32::from(channel) << 16);
            target.check(&rig.skeleton, at)?;
            at.ensure(
                targets.last().is_none_or(|t| t.order() < target.order()),
                "RAW track order",
            )?;
            targets.push(target);
            let interpolation = match mode {
                0 => Interpolation::Step,
                1 => Interpolation::Linear,
                2 => Interpolation::Cubic,
                _ => return Err(at.error("interpolation")),
            };
            let timeline = r.word()? as usize;
            let line = times
                .get(timeline)
                .ok_or(at.plus(8).error("timeline index"))?;
            remaining = remaining
                .checked_sub(line.len())
                .ok_or(at.error("key limit"))?;
            let stride = if interpolation == Interpolation::Cubic {
                3
            } else {
                1
            };
            let lanes = components(target.channel);
            let len = line.len() * stride;
            at.ensure(len <= (r.bytes.len() - r.pos) / (4 * lanes), "RAW samples")?;
            let mut values = b.vector(len, at)?;
            for k in 0..len {
                let loc = r.at();
                let mut a = [0.; 4];
                for x in &mut a[..lanes] {
                    *x = r.float()?;
                }
                let v = Vec4::from_array(a);
                if target.channel == Channel::Rotation && k % stride == stride / 2 {
                    loc.ensure(v.is_normalized(), "rotation key")?;
                }
                values.push(v);
            }
            let curve = Curve {
                target,
                interpolation,
                timeline: timeline as u16,
                values,
            };
            if clip.seamless {
                let x = curve.sample(line, 0., at)?;
                let y = curve.sample(line, f64::from(duration), at)?;
                at.ensure(
                    x == y || (target.channel == Channel::Rotation && x == -y),
                    "RAW loop",
                )?;
            }
            curves.push(curve);
        }
        clip.coverage
            .validate(&rig.skeleton, &targets, access, r.start, b)?;
        r.finish()?;
        Ok(Self { times, curves })
    }
    /// Provide one scratch vector per curve. Failed evaluation leaves the pose unchanged.
    pub fn sample_local(
        &self,
        rig: &Rig,
        time: f64,
        pose: &mut Pose,
        scratch: &mut [Vec4],
    ) -> Result<()> {
        check_pose(&rig.skeleton, pose)?;
        let at = Location::default();
        at.ensure(
            time.is_finite() && scratch.len() >= self.curves.len(),
            "sample time/scratch",
        )?;
        for (c, v) in self.curves.iter().zip(scratch.iter_mut()) {
            c.target.check(&rig.skeleton, at)?;
            let times = self
                .times
                .get(c.timeline as usize)
                .ok_or(at.error("timeline index"))?;
            *v = c.sample(times, time, at)?;
        }
        pose.reset();
        for (c, &v) in self.curves.iter().zip(scratch.iter()) {
            assign(pose, c.target, v, at)?;
        }
        Ok(())
    }
}
