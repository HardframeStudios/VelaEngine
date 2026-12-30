use super::*;
use crate::{Channel, Pose, Skeleton};
use glam::{Quat, Vec4};
use std::sync::Arc;

pub struct Bits<'a> {
    pub bytes: &'a [u8],
    pub size: usize,
    pub pos: usize,
    pub start: Location,
}
impl Bits<'_> {
    pub fn at(&self) -> Location {
        self.start.plus(self.pos / 8)
    }
    #[inline]
    pub fn read(&mut self, n: usize) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if n > 24 || self.pos.saturating_add(n) > self.size.saturating_mul(8) {
            return Err(self.at().error("truncated bitstream"));
        }
        let i = self.pos / 8;
        let bytes = self
            .bytes
            .get(i..i + 4)
            .ok_or(self.at().error("short bit window"))?;
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let shift = self.pos % 8;
        self.pos += n;
        Ok((word >> shift) & ((1 << n) - 1))
    }
    #[inline]
    pub fn signed(&mut self, n: usize) -> Result<i32> {
        if n == 0 || n > 24 {
            return Err(self.at().error("literal width"));
        }
        let x = ((self.read(n)? << (32 - n)) as i32) >> (32 - n);
        if x == -(1 << (n - 1)) {
            return Err(self.at().error("reserved literal"));
        }
        Ok(x)
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub enum Predictor {
    Base,
    Previous,
    Linear,
    #[default]
    Literal,
}
impl Predictor {
    pub fn estimate(self, base: i32, p: i32, pp: i32) -> i32 {
        match self {
            Self::Previous => p,
            Self::Linear => p.wrapping_add(p).wrapping_sub(pp),
            _ => base,
        }
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Coding {
    pub predictor: Predictor,
    pub width: u8,
}
impl Coding {
    pub fn tag(self, literal: usize, at: Location) -> Result<u32> {
        let mode = match self.predictor {
            Predictor::Base => 0,
            Predictor::Previous => 1,
            Predictor::Linear => 2,
            Predictor::Literal => 3,
        };
        at.ensure(
            if mode == 3 {
                self.width == 0
            } else {
                (1..=literal).contains(&(self.width as usize))
            },
            "residual width",
        )?;
        Ok(mode << 5 | u32::from(self.width))
    }
    pub fn read(r: &mut Bits<'_>, literal: usize) -> Result<Self> {
        let at = r.at();
        let v = r.read(7)?;
        let predictor = match v >> 5 {
            0 => Predictor::Base,
            1 => Predictor::Previous,
            2 => Predictor::Linear,
            _ => Predictor::Literal,
        };
        let coding = Self {
            predictor,
            width: (v & 31) as u8,
        };
        coding.tag(literal, at)?;
        Ok(coding)
    }
}
pub fn norm2(v: Vec4) -> f32 {
    (v.x * v.x + v.z * v.z) + (v.y * v.y + v.w * v.w)
}
impl Descriptor {
    #[inline]
    pub fn restore(self, mut a: Vec4, at: Location) -> Result<Vec4> {
        if self.target.channel == Channel::Rotation {
            let n = norm2(a);
            if self.drop < 4 {
                at.ensure(n <= 1., "missing quaternion component")?;
                let q = (1. - n).sqrt();
                let k = self.drop as usize;
                a.w = a[k];
                a[k] = q;
            } else {
                at.ensure((0.5..=1.5).contains(&n), "quaternion length")?;
                a /= n.sqrt();
            }
        }
        Ok(a)
    }
}
pub fn decode_track(r: &mut Bits<'_>, t: Descriptor, q: &mut [[i32; 4]]) -> Result<()> {
    if decode_codes(r, t, q)? {
        let (first, rest) = q.split_first_mut().ok_or(r.at().error("empty block"))?;
        rest.fill(*first);
    }
    Ok(())
}
/// For a constant track only the first tuple is meaningful. This lets Page restore
/// and validate its quaternion once, including for blocks sharing an endpoint.
pub fn decode_codes(r: &mut Bits<'_>, t: Descriptor, q: &mut [[i32; 4]]) -> Result<bool> {
    let at = r.at();
    t.check(at)?;
    let constant = r.read(1)? != 0;
    let literal = usize::from(t.exponent) + 2;
    let (first, rest) = q.split_first_mut().ok_or(at.error("empty block"))?;
    for l in 0..t.lanes() {
        let base = r.signed(literal)?;
        first[l] = base;
        if constant {
            continue;
        }
        let c = Coding::read(r, literal)?;
        let w = c.width as usize;
        let mut p = base;
        let mut pp = base;
        for v in rest.iter_mut() {
            let z = r.read(w)?;
            let x = if z == (1 << w) - 1 {
                r.signed(literal)?
            } else {
                let d = ((z >> 1) as i32) ^ -((z & 1) as i32);
                // All inputs are bounded by a 24-bit signed literal.
                c.predictor.estimate(base, p, pp) + d
            };
            if x.abs() >= (1 << (literal - 1)) {
                return Err(r.at().error("residual range"));
            }
            v[l] = x;
            pp = p;
            p = x;
        }
    }
    Ok(constant)
}
pub struct Page {
    pub clip: Arc<Clip>,
    pub rig: Arc<Skeleton>,
    pub block: u32,
    pub frames: usize,
    pub rotations: usize,
    pub keys: Vec<Vec4>,
}
impl Page {
    pub fn read(mut r: Input<'_>, clip: Arc<Clip>, rig: &Rig, b: &mut Budget) -> Result<Self> {
        let g = clip.grid()?;
        let at = r.start;
        g.check(at)?;
        let block = at.key.id;
        at.ensure(
            at.key == Key::new(BLOCK, clip.id, block) && block < g.count(),
            "block id",
        )?;
        let first = block * g.intervals;
        at.ensure(r.word()? == first, "first frame")?;
        let frames = r.word()? as usize;
        at.plus(4).ensure(
            frames == (g.frames - first).min(g.intervals + 1) as usize,
            "frame count",
        )?;
        let size = r.word()? as usize;
        at.plus(8).ensure(
            size <= 16 << 20 && r.bytes.len() == (size + 19).next_multiple_of(16) && r.word()? == 0,
            "stream size",
        )?;
        let start = r.at();
        let bytes = &r.bytes[r.pos..];
        start
            .plus(size)
            .ensure(bytes[size..].iter().all(|v| *v == 0), "stream padding")?;
        let width = g.tracks.len();
        // Even constant tracks require a flag and one literal per component.
        let min_bits = g.tracks.iter().try_fold(0usize, |total, d| {
            total.checked_add(1 + d.lanes() * (usize::from(d.exponent) + 2))
        });
        start.ensure(
            min_bits.is_some_and(|bits| bits <= size * 8),
            "missing literals",
        )?;
        let count = frames
            .checked_mul(width)
            .filter(|v| *v <= b.limits.page.min(16 << 20) / 16)
            .ok_or(at.error("page limit"))?;
        let mut keys = b.vector(count, at)?;
        keys.resize(count, Vec4::ZERO);
        let mut codes = b.vector(frames, at)?;
        codes.resize(frames, [0; 4]);
        let mut reader = Bits {
            bytes,
            size,
            pos: 0,
            start,
        };
        let mut rotations = 0;
        for (j, &t) in g.tracks.iter().enumerate() {
            let loc = reader.at();
            t.target.check(&rig.skeleton, loc)?;
            let constant = decode_codes(&mut reader, t, &mut codes)?;
            let scale = (1 << t.shift) as f32 / (1 << t.exponent) as f32;
            let lanes = t.lanes();
            let restore = |v: &[i32; 4]| {
                let a = match lanes {
                    1 => Vec4::X * v[0] as f32,
                    3 => Vec4::new(v[0] as f32, v[1] as f32, v[2] as f32, 0.),
                    _ => Vec4::from_array(v.map(|x| x as f32)),
                };
                t.restore(a * scale, loc)
            };
            if constant {
                let value = restore(&codes[0])?;
                for frame in keys.chunks_exact_mut(width) {
                    frame[j] = value;
                }
            } else {
                for (frame, code) in keys.chunks_exact_mut(width).zip(&codes) {
                    frame[j] = restore(code)?;
                }
            }
            if t.target.channel == Channel::Rotation {
                rotations += 1
            }
        }
        reader.at().ensure(
            reader.pos.div_ceil(8) == size
                && (reader.pos.is_multiple_of(8) || bytes[reader.pos / 8] >> (reader.pos % 8) == 0),
            "unused stream bits",
        )?;
        Ok(Self {
            clip,
            rig: rig.skeleton.clone(),
            block,
            frames,
            rotations,
            keys,
        })
    }
    pub fn check_next(&self, next: &Self) -> Result<()> {
        let at = Key::new(BLOCK, next.clip.id, next.block).at(0);
        let g = self.clip.grid()?;
        let n = g.tracks.len();
        at.ensure(
            Arc::ptr_eq(&self.clip, &next.clip)
                && Arc::ptr_eq(&self.rig, &next.rig)
                && self.block.checked_add(1) == Some(next.block)
                && self.keys.len() >= n
                && next.keys.len() >= n
                && self.keys[self.keys.len() - n..] == next.keys[..n],
            "block seam",
        )
    }
    /// Reset to rest, then overwrite the channels authored by this clip. Does not compose world matrices.
    pub fn sample_local(&self, seconds: f64, looping: bool, pose: &mut Pose) -> Result<()> {
        let g = self.clip.grid()?;
        let x = g.position(seconds, looping)?;
        let at = Key::new(BLOCK, self.clip.id, self.block).at(0);
        check_pose(&self.rig, pose)?;
        let width = g.tracks.len();
        at.ensure(
            x.block == self.block && self.rotations <= width,
            "page not resident",
        )?;
        let lo = x.frame.checked_mul(width).ok_or(at.error("frame offset"))?;
        let pair = self
            .keys
            .get(lo..)
            .and_then(|v| v.get(..2 * width))
            .ok_or(at.error("frame pair"))?;
        let (a, b) = pair.split_at(width);
        let u = x.fraction;
        pose.reset();
        let end = sample_groups(&g.tracks[..self.rotations], a, b, u, pose)?;
        for ((t, &v), &w) in g.tracks[end..].iter().zip(&a[end..]).zip(&b[end..]) {
            let out = if t.target.channel == Channel::Rotation {
                Vec4::from_array(
                    Quat::from_array(v.to_array())
                        .slerp(Quat::from_array(w.to_array()), u)
                        .to_array(),
                )
            } else {
                v.lerp(w, u)
            };
            assign(pose, t.target, out, at)?;
        }
        Ok(())
    }
}
pub fn assign(pose: &mut Pose, t: Target, v: Vec4, at: Location) -> Result<()> {
    let j = t.index as usize;
    if t.channel == Channel::Weight {
        *pose.weights.get_mut(j).ok_or(at.error("pose weight"))? = v.x;
    } else {
        let local = pose.local.get_mut(j).ok_or(at.error("pose joint"))?;
        match t.channel {
            Channel::Rotation => local.rotation = Quat::from_array(v.to_array()),
            Channel::Translation => local.translation = v.truncate(),
            _ => local.scale = v.truncate(),
        }
    }
    Ok(())
}
#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
pub fn sample_groups(
    tracks: &[Descriptor],
    a: &[Vec4],
    b: &[Vec4],
    u: f32,
    p: &mut Pose,
) -> Result<usize> {
    let mut end = 0;
    for ((ts, aa), bb) in tracks
        .as_chunks::<4>()
        .0
        .iter()
        .zip(a.as_chunks::<4>().0)
        .zip(b.as_chunks::<4>().0)
    {
        let q = crate::slerp4_raw(*aa, *bb, Vec4::splat(u));
        for (t, v) in ts.iter().zip(q) {
            p.local
                .get_mut(t.target.index as usize)
                .ok_or(Location::default().error("pose joint"))?
                .rotation = Quat::from_array(v.to_array());
        }
        end += 4;
    }
    Ok(end)
}
#[cfg(not(all(
    feature = "simd",
    any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
)))]
pub fn sample_groups(
    _: &[Descriptor],
    _: &[Vec4],
    _: &[Vec4],
    _: f32,
    _: &mut Pose,
) -> Result<usize> {
    Ok(0)
}
