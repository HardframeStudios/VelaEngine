use super::*;
use crate::{Channel, Pose, Skeleton};
use std::sync::Arc;
pub const RAW_FLAG: u32 = 1;
pub const LOOP_FLAG: u32 = 2;
pub const MEASURED: u32 = 4;
pub const BOUNDED: u32 = 8;
pub const GRID_FLAG: u32 = 16;
pub const REST_FLAG: u32 = 1 << 30;
pub const PROTECT_FLAG: u32 = 1 << 31;
pub const MAX_CHANNELS: usize = 65536;
pub const MAX_SECONDS: f64 = 86400.;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Target {
    pub channel: Channel,
    pub index: u16,
}
impl Target {
    pub const fn new(channel: Channel, index: u16) -> Self {
        Self { channel, index }
    }
    pub fn from_word(word: u32) -> Self {
        let channel = match (word >> 16) & 3 {
            0 => Channel::Translation,
            1 => Channel::Rotation,
            2 => Channel::Scale,
            _ => Channel::Weight,
        };
        Self::new(channel, word as u16)
    }
    pub fn word(self) -> u32 {
        u32::from(self.index) | (self.channel as u32) << 16
    }
    pub fn order(self) -> (u8, u16) {
        (
            match self.channel {
                Channel::Rotation => 0,
                Channel::Translation => 1,
                Channel::Scale => 2,
                Channel::Weight => 3,
            },
            self.index,
        )
    }
    pub fn check(self, s: &Skeleton, at: Location) -> Result<()> {
        let n = if self.channel == Channel::Weight {
            s.weights.len()
        } else {
            s.joints.len()
        };
        at.ensure((self.index as usize) < n, "channel target")
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub target: Target,
    /// 0..3 reconstruct that quaternion component. 4 stores all components.
    pub drop: u8,
    pub shift: u8,
    pub exponent: u8,
}
impl Descriptor {
    pub fn check(self, at: Location) -> Result<()> {
        at.ensure(
            (1..=22).contains(&self.exponent)
                && self.shift <= 7
                && if self.target.channel == Channel::Rotation {
                    self.shift == 0 && self.drop <= 4
                } else {
                    self.drop == 4
                },
            "channel encoding",
        )
    }
    pub fn lanes(self) -> usize {
        match self.target.channel {
            Channel::Rotation if self.drop == 4 => 4,
            Channel::Weight => 1,
            _ => 3,
        }
    }
    pub fn word(self) -> u32 {
        self.target.word()
            | u32::from(self.drop) << 18
            | u32::from(self.shift) << 21
            | u32::from(self.exponent) << 24
    }
    pub fn read(word: u32, at: Location) -> Result<Self> {
        let d = Self {
            target: Target::from_word(word),
            drop: ((word >> 18) & 7) as u8,
            shift: ((word >> 21) & 7) as u8,
            exponent: (word >> 24) as u8,
        };
        d.check(at)?;
        Ok(d)
    }
}
#[derive(Debug, Default, Clone)]
pub struct Coverage {
    /// Protect all ancestors as well. A missing protected channel needs an explicit rest declaration.
    pub protected: Vec<u16>,
    pub rest: Vec<Target>,
    /// Authored channels intentionally removed by the producer. Never implicitly trusted.
    pub omitted: Vec<Target>,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Access<'a> {
    pub protected: &'a [u16],
    /// Sorted by Target::word. Explicit opt-in for each omitted channel. Does not override protection.
    pub permit: &'a [Target],
}
impl Coverage {
    pub fn validate(
        &self,
        s: &Skeleton,
        targets: &[Target],
        access: Access<'_>,
        at: Location,
        b: &mut Budget,
    ) -> Result<()> {
        if self.protected.is_empty()
            && self.rest.is_empty()
            && self.omitted.is_empty()
            && access.protected.is_empty()
        {
            return Ok(());
        }
        let n = s.joints.len();
        let mut flags = b.vector(n.max(s.weights.len()), at)?;
        flags.resize(n.max(s.weights.len()), 0u8);
        for &j in self.protected.iter().chain(access.protected) {
            *flags
                .get_mut(j as usize)
                .filter(|_| (j as usize) < n)
                .ok_or(at.error("protected joint"))? |= 128;
        }
        at.ensure(
            self.protected.windows(2).all(|p| p[0] < p[1]),
            "protected order",
        )?;
        for (i, j) in s.joints.iter().enumerate().rev() {
            if flags[i] & 128 != 0
                && let Some(p) = j.parent
            {
                at.ensure((p as usize) < i, "protected ancestor")?;
                flags[p as usize] |= 128;
            }
        }
        for group in [targets, self.rest.as_slice(), self.omitted.as_slice()] {
            for &t in group {
                t.check(s, at)?;
                let f = &mut flags[t.index as usize];
                let bit = 1 << (t.channel as u8);
                at.ensure(*f & bit == 0, "duplicate channel declaration")?;
                *f |= bit;
            }
        }
        at.ensure(
            flags.iter().all(|v| v & 128 == 0 || v & 7 == 7),
            "missing protected channel",
        )?;
        for &t in &self.omitted {
            at.ensure(
                t.channel == Channel::Weight || flags[t.index as usize] & 128 == 0,
                "protected channel removed",
            )?;
        }
        self.check_permit(access, at)
    }
    pub fn check_permit(&self, access: Access<'_>, at: Location) -> Result<()> {
        for t in &self.omitted {
            at.ensure(
                access
                    .permit
                    .binary_search_by_key(&t.word(), |v| v.word())
                    .is_ok(),
                "omission requires explicit permission",
            )?;
        }
        Ok(())
    }
}
#[derive(Debug, Clone)]
pub struct Grid {
    pub frames: u32,
    pub numerator: u32,
    pub denominator: u32,
    pub intervals: u32,
    pub tracks: Vec<Descriptor>,
}
impl Grid {
    pub fn duration(&self) -> f64 {
        f64::from(self.frames.saturating_sub(1)) * f64::from(self.denominator)
            / f64::from(self.numerator)
    }
    pub fn count(&self) -> u32 {
        self.frames
            .saturating_sub(1)
            .div_ceil(self.intervals.max(1))
    }
    pub fn check(&self, at: Location) -> Result<()> {
        let (p, q) = (self.numerator, self.denominator);
        let (mut x, mut y) = (p, q);
        while y != 0 {
            (x, y) = (y, x % y);
        }
        at.ensure(
            p > 0 && q > 0 && x == 1 && u64::from(p) <= 480 * u64::from(q),
            "sample rate",
        )?;
        at.ensure(
            (2..=41_472_001).contains(&self.frames) && self.duration() <= MAX_SECONDS,
            "frame count",
        )?;
        let span = u64::from(self.intervals) * u64::from(q);
        at.ensure(
            (1..=960).contains(&self.intervals)
                && span * 2 >= u64::from(p)
                && span <= 2 * u64::from(p),
            "block intervals",
        )
    }
    pub fn position(&self, seconds: f64, looping: bool) -> Result<Position> {
        let at = Location::default();
        at.ensure(
            seconds.is_finite()
                && self.frames >= 2
                && self.intervals > 0
                && self.numerator > 0
                && self.denominator > 0,
            "time",
        )?;
        let duration = self.duration();
        let t = if looping {
            seconds.rem_euclid(duration)
        } else {
            seconds.clamp(0., duration)
        };
        let x = (t * f64::from(self.numerator) / f64::from(self.denominator))
            .min(f64::from(self.frames - 1));
        let f = (x as u32).min(self.frames - 2);
        Ok(Position {
            block: f / self.intervals,
            frame: (f % self.intervals) as usize,
            fraction: (x - f64::from(f)) as f32,
        })
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Position {
    pub block: u32,
    pub frame: usize,
    pub fraction: f32,
}
#[derive(Debug, Clone)]
pub enum Layout {
    Grid(Grid),
    Raw { duration: f32, channels: usize },
}
#[derive(Debug, Clone, Copy)]
pub struct Metrics {
    pub budget_mm: f32,
    pub measured_mm: f32,
    pub hz: f32,
    pub observed: f32,
    pub bound: Option<f32>,
}
#[derive(Debug, Clone)]
pub struct Clip {
    pub id: u32,
    pub name: String,
    pub layout: Layout,
    pub seamless: bool,
    pub metrics: Option<Metrics>,
    pub coverage: Coverage,
}
impl Clip {
    pub fn grid(&self) -> Result<&Grid> {
        match &self.layout {
            Layout::Grid(g) => Ok(g),
            _ => Err(Key::clip(self.id).at(0).error("expected grid")),
        }
    }
    pub fn section(&self, limits: Limits) -> Result<Section> {
        let mut w = Output::new(Key::clip(self.id), limits.section_limit(CLIP));
        let (frames, p, q, n, intervals, count, duration, mut flags) = match &self.layout {
            Layout::Raw { duration, channels } => (0, 0, 0, *channels, 0, 0, *duration, RAW_FLAG),
            Layout::Grid(g) => {
                g.check(w.at())?;
                (
                    g.frames,
                    g.numerator,
                    g.denominator,
                    g.tracks.len(),
                    g.intervals,
                    g.count(),
                    0.,
                    GRID_FLAG,
                )
            }
        };
        w.word(frames)?;
        w.word(p)?;
        w.word(q)?;
        w.count(n)?;
        w.word(intervals)?;
        w.word(count)?;
        let c = &self.coverage;
        w.word(0)?;
        if self.seamless {
            flags |= LOOP_FLAG
        }
        if let Some(m) = self.metrics {
            flags |= MEASURED;
            if m.bound.is_some() {
                flags |= BOUNDED
            }
            w.floats(&[m.budget_mm, m.measured_mm, m.hz, m.observed])?;
        } else {
            w.push(&[0; 16])?
        }
        w.word(flags)?;
        w.float(self.metrics.and_then(|m| m.bound).unwrap_or_default())?;
        w.float(duration)?;
        w.count(self.name.len())?;
        w.word(0)?;
        if let Layout::Grid(g) = &self.layout {
            for &t in &g.tracks {
                t.check(w.at())?;
                w.word(t.word())?;
            }
        }
        let start = w.data.len();
        for &j in &c.protected {
            w.word(PROTECT_FLAG | u32::from(j))?;
        }
        for (flag, mut list) in [(REST_FLAG, c.rest.as_slice()), (0, c.omitted.as_slice())] {
            while let Some((&t, rest)) = list.split_first() {
                let more = rest
                    .iter()
                    .take(4095)
                    .enumerate()
                    .take_while(|(i, x)| {
                        x.channel == t.channel && x.word() == t.word() + 1 + *i as u32
                    })
                    .count();
                w.word(flag | t.word() | (more as u32) << 18)?;
                list = &rest[more..];
            }
        }
        let count =
            u32::try_from((w.data.len() - start) / 4).map_err(|_| w.at().error("coverage size"))?;
        w.data[24..28].copy_from_slice(&count.to_le_bytes());
        w.push(self.name.as_bytes())?;
        w.finish()
    }
    /// Inspect declarations before choosing an omission policy. Binding also checks access.
    pub fn inspect(mut r: Input<'_>, rig: &Rig, b: &mut Budget) -> Result<Self> {
        let at = r.start;
        let id = at.key.owner;
        let frames = r.word()?;
        let numerator = r.word()?;
        let denominator = r.word()?;
        let n = r.word()? as usize;
        at.plus(12).ensure(n <= MAX_CHANNELS, "channel count")?;
        let intervals = r.word()?;
        let count = r.word()?;
        let declarations = r.word()? as usize;
        let [budget_mm, measured_mm, hz, observed] = r.floats()?;
        let flags = r.word()?;
        let bound = r.float()?;
        let duration = r.float()?;
        let name_len = r.word()? as usize;
        at.plus(60).ensure(r.word()? == 0, "reserved")?;
        at.plus(44).ensure(
            flags <= 31 && matches!(flags & (GRID_FLAG | RAW_FLAG), GRID_FLAG | RAW_FLAG),
            "clip flags",
        )?;
        let raw = flags & RAW_FLAG != 0;
        let bound = if flags & BOUNDED != 0 {
            at.plus(48)
                .ensure(flags & MEASURED != 0 && bound >= observed, "speed bound")?;
            Some(bound)
        } else {
            at.plus(48).ensure(bound == 0., "unused bound")?;
            None
        };
        let metrics = if flags & MEASURED != 0 {
            at.plus(28).ensure(
                rig.surface != [0; 32]
                    && measured_mm >= 0.
                    && budget_mm >= measured_mm
                    && hz > 0.
                    && observed >= 0.,
                "metrics",
            )?;
            Some(Metrics {
                budget_mm,
                measured_mm,
                hz,
                observed,
                bound,
            })
        } else {
            at.plus(28).ensure(
                [budget_mm, measured_mm, hz, observed] == [0.; 4],
                "unused metrics",
            )?;
            None
        };
        at.plus(24).ensure(
            declarations <= MAX_CHANNELS * 3
                && r.bytes.len() - r.pos >= 4 * (declarations + if raw { 0 } else { n }),
            "descriptor count",
        )?;
        let layout = if raw {
            at.ensure(
                frames | numerator | denominator | intervals | count == 0
                    && (0. ..=MAX_SECONDS as f32).contains(&duration),
                "RAW header",
            )?;
            Layout::Raw {
                duration,
                channels: n,
            }
        } else {
            let mut tracks: Vec<Descriptor> = b.vector(n, r.at())?;
            for _ in 0..n {
                let loc = r.at();
                let t = Descriptor::read(r.word()?, loc)?;
                t.target.check(&rig.skeleton, loc)?;
                loc.ensure(
                    tracks
                        .last()
                        .is_none_or(|v| v.target.order() < t.target.order()),
                    "track order",
                )?;
                tracks.push(t);
            }
            let g = Grid {
                frames,
                numerator,
                denominator,
                intervals,
                tracks,
            };
            g.check(at)?;
            at.plus(20)
                .ensure(count == g.count() && duration == 0., "grid header")?;
            Layout::Grid(g)
        };
        let loc = r.at();
        let mut coverage = Coverage::default();
        let words = r.take(4 * declarations)?.as_chunks::<4>().0;
        let mut sizes = [0; 3];
        let mut prev = None;
        for (i, &word) in words.iter().enumerate() {
            let v = u32::from_le_bytes(word);
            let group = match v >> 30 {
                2 if v & 0x7fff0000 == 0 => 0,
                1 => 1,
                0 => 2,
                _ => return Err(loc.plus(4 * i).error("coverage flags")),
            };
            let at = loc.plus(4 * i);
            let first = v & 0x3ffff;
            let more = (v >> 18) & 4095;
            at.ensure((first & 65535) + more <= 65535, "coverage range")?;
            at.ensure(prev.is_none_or(|x| x < (group, first)), "coverage order")?;
            prev = Some((group, first + more));
            let end = (first & 65535) + more;
            let limit = if group != 0 && first >> 16 == 3 {
                rig.skeleton.weights.len()
            } else {
                rig.skeleton.joints.len()
            };
            at.ensure((end as usize) < limit, "coverage target")?;
            sizes[group] += more as usize + 1;
            at.ensure(sizes[group] <= MAX_CHANNELS, "coverage count")?;
        }
        coverage.protected = b.vector(sizes[0], loc)?;
        coverage.rest = b.vector(sizes[1], loc)?;
        coverage.omitted = b.vector(sizes[2], loc)?;
        for &word in words {
            let v = u32::from_le_bytes(word);
            match v >> 30 {
                2 => coverage.protected.push(v as u16),
                kind => {
                    let group = if kind == 1 {
                        &mut coverage.rest
                    } else {
                        &mut coverage.omitted
                    };
                    group.extend((0..=((v >> 18) & 4095)).map(|i| Target::from_word(v + i)));
                }
            }
        }
        let name = r.text(name_len, b)?;
        r.finish()?;
        Ok(Self {
            id,
            name,
            layout,
            seamless: flags & LOOP_FLAG != 0,
            metrics,
            coverage,
        })
    }
    pub fn read(r: Input<'_>, rig: &Rig, access: Access<'_>, b: &mut Budget) -> Result<Self> {
        let loc = r.start.plus(24);
        let mut clip = Self::inspect(r, rig, b)?;
        let coverage = &mut clip.coverage;
        if let Layout::Grid(g) = &clip.layout {
            let mut targets = b.vector(g.tracks.len(), loc)?;
            targets.extend(g.tracks.iter().map(|t| t.target));
            coverage.validate(&rig.skeleton, &targets, access, loc, b)?;
        }
        if matches!(clip.layout, Layout::Raw { .. }) {
            coverage.check_permit(access, loc)?;
        }
        // RAW targets arrive later. Carry the caller's constraints across range requests.
        if matches!(clip.layout, Layout::Raw { .. }) && !access.protected.is_empty() {
            let joints = rig.skeleton.joints.len();
            loc.ensure(access.protected.len() <= joints, "protected count")?;
            let mut required = b.vector(coverage.protected.len() + access.protected.len(), loc)?;
            required.extend_from_slice(&coverage.protected);
            required.extend_from_slice(access.protected);
            required.sort_unstable();
            required.dedup();
            loc.ensure(
                required.last().is_none_or(|&j| (j as usize) < joints),
                "protected joint",
            )?;
            coverage.protected = required;
        }

        Ok(clip)
    }
}
pub fn check_pose(rig: &Arc<Skeleton>, pose: &Pose) -> Result<()> {
    Location::default().ensure(
        Arc::ptr_eq(rig, &pose.skeleton)
            && pose.local.len() == rig.joints.len()
            && pose.weights.len() == rig.weights.len(),
        "pose rig",
    )
}
