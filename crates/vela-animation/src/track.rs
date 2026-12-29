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
    ///
    /// A key keeps 16 bits per axis over the whole range of that axis in the track, so it is
    /// off by up to 1/131000 of the range: 0.8 mm on a path of 100 m, 8 mm on one of 1 km.
    /// Cut a longer path into clips, or move a node of the scene along it.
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

    /// First key after `t`, reusing the previous track's interval when possible.
    #[inline]
    pub fn interval(&self, t: f32, cursor: &mut usize) -> usize {
        if self.times.len() == 1 {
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
        }
    }

    /// Reuse a neighbouring track's interval when it contains this exact
    /// time. This also works with mixed timelines, step keys and seeks.
    #[inline]
    pub fn sample_with_cursor(&self, t: f32, cursor: &mut usize) -> Vec4 {
        let hi = self.interval(t, cursor);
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

/// Transpose four `Vec4` lanes (4×4 matrix of floats) between AoS and SoA.
#[inline]
pub fn transpose4(v: [Vec4; 4]) -> [Vec4; 4] {
    // glam::Mat4::transpose on aarch64 rebuilds rows lane by lane through memory.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::{vzip1q_f32, vzip2q_f32};
        // SAFETY: NEON is enabled at compile time on aarch64.
        unsafe {
            let [a, b, c, d] = v.map(Into::into);
            let (ac0, bd0) = (vzip1q_f32(a, c), vzip1q_f32(b, d));
            let (ac1, bd1) = (vzip2q_f32(a, c), vzip2q_f32(b, d));
            [
                vzip1q_f32(ac0, bd0),
                vzip2q_f32(ac0, bd0),
                vzip1q_f32(ac1, bd1),
                vzip2q_f32(ac1, bd1),
            ]
            .map(Vec4::from)
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        let [x, y, z, w] = v;
        let m = glam::Mat4::from_cols(x, y, z, w).transpose();
        [m.x_axis, m.y_axis, m.z_axis, m.w_axis]
    }
}

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "wasm32", target_feature = "simd128"),
    )
))]
/// Interpolate four quaternion pairs (not required to be pre-normalized) at fractions in `[0, 1]`.
/// Transposes once via [`transpose4`], normalizes all eight inputs in 4-wide SIMD using IEEE
/// `sqrt`/division (consistent across x86 and ARM), folds `1 / |a|`, `1 / |b|` and `1 / sin(theta)`
/// into the two weights, and uses a minimax degree-9 sine polynomial (`< 5e-8` max error).
/// Zero-length inputs fall back to identity `(0, 0, 0, 1)`, matching `Vec4::normalize_or(Vec4::W)`.
#[inline]
pub fn slerp4_raw(a: [Vec4; 4], b: [Vec4; 4], u: Vec4) -> [Vec4; 4] {
    let dot = |[x, y, z, w]: [Vec4; 4], [i, j, k, l]: [Vec4; 4]| (x * i + z * k) + (y * j + w * l);
    let madd = |x: Vec4, y: Vec4, z: Vec4| {
        #[cfg(any(
            target_feature = "fma",
            all(target_arch = "aarch64", target_feature = "neon")
        ))]
        {
            x.mul_add(y, z)
        }
        #[cfg(not(any(
            target_feature = "fma",
            all(target_arch = "aarch64", target_feature = "neon")
        )))]
        {
            x * y + z
        }
    };
    let a = transpose4(a);
    let b = transpose4(b);
    let da = dot(a, a);
    let db = dot(b, b);
    // Keys from `AnimationTrack::compress` are unit-normalized before 16-bit packing, so
    // `|dot - 1| <= 6e-5` and one IEEE Newton step `1.5 - 0.5 * d` hits `~1e-9` accuracy
    // with identical results on every IEEE-754 CPU (no approximate `rsqrt` instruction).
    let unit_ok = (da - Vec4::ONE)
        .abs()
        .max((db - Vec4::ONE).abs())
        .cmplt(Vec4::splat(1e-3));
    let (a, b, inv_a, inv_b) = if unit_ok.all() {
        let half = Vec4::splat(-0.5);
        let one_half = Vec4::splat(1.5);
        (a, b, madd(da, half, one_half), madd(db, half, one_half))
    } else {
        let za = da.cmple(Vec4::ZERO);
        let zb = db.cmple(Vec4::ZERO);
        let a = [
            Vec4::select(za, Vec4::ZERO, a[0]),
            Vec4::select(za, Vec4::ZERO, a[1]),
            Vec4::select(za, Vec4::ZERO, a[2]),
            Vec4::select(za, Vec4::ONE, a[3]),
        ];
        let b = [
            Vec4::select(zb, Vec4::ZERO, b[0]),
            Vec4::select(zb, Vec4::ZERO, b[1]),
            Vec4::select(zb, Vec4::ZERO, b[2]),
            Vec4::select(zb, Vec4::ONE, b[3]),
        ];
        (
            a,
            b,
            Vec4::ONE / Vec4::select(za, Vec4::ONE, da.sqrt()),
            Vec4::ONE / Vec4::select(zb, Vec4::ONE, db.sqrt()),
        )
    };
    let d_raw = dot(a, b) * (inv_a * inv_b);
    let sign = Vec4::select(d_raw.cmplt(Vec4::ZERO), Vec4::NEG_ONE, Vec4::ONE);
    let d = d_raw.abs().min(Vec4::ONE);
    let linear = d.cmpgt(Vec4::splat(1. - f32::EPSILON));
    let v = Vec4::ONE - u;
    // Nonnegative dot and interpolation in [0, 1] keep all angles in [0, pi/2].
    let mut p = Vec4::splat(-0.001_262_491_1);
    for c in [
        0.006_670_09,
        -0.017_088_126,
        0.030_891_88,
        -0.050_174_303,
        0.088_978_99,
        -0.214_598_8,
        // The fitted constant is one ULP below pi/2, as in glam's acos approximation.
        core::f32::consts::FRAC_PI_2.next_down(),
    ] {
        p = madd(p, d, Vec4::splat(c));
    }
    let s1 = (Vec4::ONE - d).max(Vec4::ZERO).sqrt();
    let theta = p * s1;
    let st = s1 * (Vec4::ONE + d).sqrt();
    let sin = |x: Vec4| {
        let xx = x * x;
        let mut r = Vec4::splat(2.601_903e-6);
        for c in [-0.000_198_074_2, 0.008_333_025, -0.166_666_57, 1.] {
            r = madd(r, xx, Vec4::splat(c));
        }
        r * x
    };
    let inv_st = Vec4::ONE / Vec4::select(linear, Vec4::ONE, st);
    let wa = sin(theta * v) * inv_st * inv_a;
    let wb = sin(theta * u) * inv_st * (sign * inv_b);
    let mut q = std::array::from_fn(|i| madd(b[i], wb, a[i] * wa));
    if linear.any() {
        let la = v * inv_a;
        let lb = u * (sign * inv_b);
        let lerp = std::array::from_fn(|i| madd(b[i], lb, a[i] * la));
        let len = dot(lerp, lerp).sqrt();
        let inv_l = Vec4::ONE / Vec4::select(len.cmpgt(Vec4::ZERO), len, Vec4::ONE);
        q = std::array::from_fn(|i| Vec4::select(linear, lerp[i] * inv_l, q[i]));
    }
    transpose4(q)
}

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "wasm32", target_feature = "simd128"),
    )
))]
/// Interpolate four unit quaternion pairs at fractions in `[0, 1]`. Transpose once so each SIMD
/// lane follows the same shortest-arc calculation as glam's `Quat::slerp`.
#[inline]
pub fn slerp4(a: [Vec4; 4], b: [Vec4; 4], u: [f32; 4]) -> [Vec4; 4] {
    slerp4_raw(a, b, Vec4::from_array(u))
}
