use crate::{AnimationError, Result};
use glam::{Quat, Vec4};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Channel {
    Translation,
    Rotation,
    Scale,
    #[cfg(feature = "morph-targets")]
    Weight,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Interpolation {
    Step,
    Linear,
    Cubic,
}

/// 16 bits per lane, with independent ranges to retain small translations
/// far from the origin. Constant channels keep their duration but only one key.
#[derive(Debug)]
pub struct PackedValues {
    pub min: Vec4,
    pub step: Vec4,
    pub keys: Vec<[u16; 4]>,
}
impl PackedValues {
    pub fn encode(values: &[Vec4]) -> Result<Self> {
        let mut min = Vec4::splat(f32::INFINITY);
        let mut max = -min;
        for &v in values {
            if !v.is_finite() {
                return Err(AnimationError::Track);
            }
            min = min.min(v);
            max = max.max(v);
        }
        let step = (max - min) / 65535.;
        if !step.is_finite() {
            return Err(AnimationError::Track);
        }
        let keys = values
            .iter()
            .map(|v| {
                ((*v - min) / step.max(Vec4::splat(f32::MIN_POSITIVE)))
                    .round()
                    .to_array()
                    .map(|x| x as u16)
            })
            .collect();
        Ok(Self { min, step, keys })
    }
    #[inline]
    pub fn decode(&self, i: usize) -> Vec4 {
        self.min + self.step * widen(&self.keys[i])
    }
}

/// Each load reads exactly one eight-byte key; no padding or alignment needed.
#[inline]
pub fn widen(key: &[u16; 4]) -> Vec4 {
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is enabled and the array contains four initialized u16s.
        unsafe {
            Vec4::from_array(std::mem::transmute::<float32x4_t, [f32; 4]>(vcvtq_f32_u32(
                vmovl_u16(vld1_u16(key.as_ptr())),
            )))
        }
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is enabled; loadl reads only the low 64 bits, unaligned.
        unsafe {
            let lo = _mm_loadl_epi64(key.as_ptr().cast());
            Vec4::from_array(std::mem::transmute::<__m128, [f32; 4]>(_mm_cvtepi32_ps(
                _mm_unpacklo_epi16(lo, _mm_setzero_si128()),
            )))
        }
    }
    #[cfg(not(all(
        feature = "simd",
        any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )
    )))]
    {
        Vec4::from_array(key.map(f32::from))
    }
}

#[derive(Debug)]
pub struct AnimationTrack {
    pub channel: Channel,
    /// Parent-first joint index, or flattened morph-weight index.
    pub index: u32,
    pub interpolation: Interpolation,
    pub duration: f32,
    /// Original times keep discontinuities exact, even on long clips.
    pub times: Vec<f32>,
    pub values: PackedValues,
    /// Incoming/outgoing derivatives in units per second, separate from values.
    pub tangents: Option<PackedValues>,
}
impl AnimationTrack {
    /// Cubic input follows glTF order: incoming, value, outgoing per key.
    pub fn compress(
        channel: Channel,
        index: u32,
        interpolation: Interpolation,
        times: &[f32],
        samples: &[Vec4],
    ) -> Result<Self> {
        let duration = *times.last().ok_or(AnimationError::Track)?;
        let cubic = interpolation == Interpolation::Cubic;
        if times.iter().any(|t| !t.is_finite() || *t < 0.)
            || times.windows(2).any(|w| w[0] >= w[1])
            || samples.len() != times.len() * if cubic { 3 } else { 1 }
        {
            return Err(AnimationError::Track);
        }
        let mut derivatives = Vec::with_capacity(if cubic { 2 * times.len() } else { 0 });
        let mut values = Vec::with_capacity(times.len());
        for group in samples.chunks_exact(if cubic { 3 } else { 1 }) {
            let mut v = group[usize::from(cubic)];
            if channel == Channel::Rotation {
                v = v.try_normalize().ok_or(AnimationError::Track)?;
            }
            values.push(v);
            if cubic {
                derivatives.extend([group[0], group[2]]);
            }
        }
        // The incoming derivative at the first key and outgoing derivative
        // at the last key never contribute to a Hermite segment.
        if cubic {
            let last = derivatives.len() - 1;
            if !derivatives[0].is_finite() || !derivatives[last].is_finite() {
                return Err(AnimationError::Track);
            }
            derivatives[0] = derivatives[1];
            derivatives[last] = derivatives[last - 1];
        }
        if !cubic && values.iter().all(|v| *v == values[0]) {
            values.truncate(1);
        }
        Ok(Self {
            channel,
            index,
            interpolation,
            duration,
            times: times[..values.len()].to_vec(),
            values: PackedValues::encode(&values)?,
            tangents: if cubic {
                Some(PackedValues::encode(&derivatives)?)
            } else {
                None
            },
        })
    }
    /// Exact, constant-time proof from the packed ranges. Equal cubic keys
    /// alone are insufficient: their tangents can still describe a turn.
    pub fn is_constant(&self) -> bool {
        self.times.len() == 1
            || (self.values.step == Vec4::ZERO
                && self
                    .tangents
                    .as_ref()
                    .is_none_or(|d| d.min == Vec4::ZERO && d.step == Vec4::ZERO))
    }

    #[inline]
    pub fn sample(&self, t: f32) -> Vec4 {
        self.sample_with_cursor(t, &mut 0)
    }

    /// Reuse a neighbouring track's interval when it contains this exact
    /// time. This also works with mixed timelines, step keys and seeks.
    #[inline]
    pub fn sample_with_cursor(&self, t: f32, cursor: &mut usize) -> Vec4 {
        let hi = if self.times.len() == 1 {
            0
        } else {
            let i = *cursor;
            if i > self.times.len()
                || (i > 0 && (self.times[i - 1] > t || t.is_nan()))
                || self.times.get(i).is_some_and(|&k| k <= t)
            {
                *cursor = self.times.partition_point(|&k| k <= t);
            }
            *cursor
        };
        let lo = hi.saturating_sub(1);
        let rotation = self.channel == Channel::Rotation;
        let value =
            if hi == 0 || hi == self.times.len() || self.interpolation == Interpolation::Step {
                self.values.decode(lo)
            } else {
                let span = self.times[hi] - self.times[lo];
                let u = (t - self.times[lo]) / span;
                if let Some(d) = &self.tangents {
                    let s = 1. - u;
                    self.values.decode(lo) * (s * s * (1. + 2. * u))
                        + self.values.decode(hi) * (u * u * (3. - 2. * u))
                        + (d.decode(2 * lo + 1) * s - d.decode(2 * hi) * u) * (span * u * s)
                } else if rotation {
                    let q = |i| Quat::from_array(self.values.decode(i).normalize().to_array());
                    return Vec4::from_array(q(lo).slerp(q(hi), u).to_array());
                } else {
                    // Interpolate four widened lanes before applying the shared scale/bias.
                    let a = widen(&self.values.keys[lo]);
                    let b = widen(&self.values.keys[hi]);
                    self.values.min + self.values.step * (a + (b - a) * u)
                }
            };
        if rotation {
            value.normalize_or(Vec4::W)
        } else {
            value
        }
    }
}
