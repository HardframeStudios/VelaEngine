//! SIMD-accelerated acoustic EFX processors: RBJ 2-pole stereo [`BiquadFilter`] and
//! branchless Padé `[3/2]` `tanh` [`SoftLimiter`].
use crate::Frame;

/// Filter response shape for [`BiquadFilter`] (Robert Bristow-Johnson Audio EQ Cookbook).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BiquadKind {
    LowPass,
    HighPass,
    BandPass,
    Notch,
    LowShelf { gain_db: f32 },
    HighShelf { gain_db: f32 },
    Peaking { gain_db: f32 },
}

/// Stereo 2-pole RBJ biquad filter in Transposed Direct Form II with SIMD L+R processing
/// and automatic denormal suppression.
#[derive(Clone, Copy, Debug)]
pub struct BiquadFilter {
    pub b0: f32,
    pub b1: f32,
    pub b2: f32,
    pub a1: f32,
    pub a2: f32,
    pub s1: Frame,
    pub s2: Frame,
}

impl Default for BiquadFilter {
    fn default() -> Self {
        Self::bypass()
    }
}

impl BiquadFilter {
    /// Identity passthrough filter.
    pub const fn bypass() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            s1: [0.0; 2],
            s2: [0.0; 2],
        }
    }

    /// Construct a configured RBJ 2-pole biquad filter at `sample_rate` Hz, cutoff `freq_hz`,
    /// and resonance/quality factor `q` (`0.7071` = Butterworth).
    pub fn new(kind: BiquadKind, sample_rate: u32, freq_hz: f32, q: f32) -> Self {
        let mut f = Self::bypass();
        f.set_params(kind, sample_rate, freq_hz, q);
        f
    }

    /// Recompute coefficients in place while preserving filter delay state for click-free sweeps.
    pub fn set_params(&mut self, kind: BiquadKind, sample_rate: u32, freq_hz: f32, q: f32) {
        if sample_rate == 0 || !freq_hz.is_finite() || !q.is_finite() {
            *self = Self::bypass();
            return;
        }
        let sr = f64::from(sample_rate);
        let max_freq = (sr * 0.49).max(1e-3);
        let min_freq = 5.0_f64.min(max_freq);
        let freq = f64::from(freq_hz).clamp(min_freq, max_freq);
        let q = f64::from(q).max(0.05);
        let w0 = core::f64::consts::TAU * freq / sr;
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / (2.0 * q);

        let (b0, b1, b2, a0, a1, a2) = match kind {
            BiquadKind::LowPass => {
                let c = 1.0 - cos_w;
                (c * 0.5, c, c * 0.5, 1.0 + alpha, -2.0 * cos_w, 1.0 - alpha)
            }
            BiquadKind::HighPass => {
                let c = 1.0 + cos_w;
                (c * 0.5, -c, c * 0.5, 1.0 + alpha, -2.0 * cos_w, 1.0 - alpha)
            }
            BiquadKind::BandPass => (alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cos_w, 1.0 - alpha),
            BiquadKind::Notch => (
                1.0,
                -2.0 * cos_w,
                1.0,
                1.0 + alpha,
                -2.0 * cos_w,
                1.0 - alpha,
            ),
            BiquadKind::LowShelf { gain_db } => {
                let g = if gain_db.is_finite() {
                    f64::from(gain_db).clamp(-60.0, 60.0)
                } else {
                    0.0
                };
                let a = 10.0_f64.powf(g / 40.0);
                let two_sa = 2.0 * a.sqrt() * alpha;
                let ap1 = a + 1.0;
                let am1 = a - 1.0;
                (
                    a * (ap1 - am1 * cos_w + two_sa),
                    2.0 * a * (am1 - ap1 * cos_w),
                    a * (ap1 - am1 * cos_w - two_sa),
                    ap1 + am1 * cos_w + two_sa,
                    -2.0 * (am1 + ap1 * cos_w),
                    ap1 + am1 * cos_w - two_sa,
                )
            }
            BiquadKind::HighShelf { gain_db } => {
                let g = if gain_db.is_finite() {
                    f64::from(gain_db).clamp(-60.0, 60.0)
                } else {
                    0.0
                };
                let a = 10.0_f64.powf(g / 40.0);
                let two_sa = 2.0 * a.sqrt() * alpha;
                let ap1 = a + 1.0;
                let am1 = a - 1.0;
                (
                    a * (ap1 + am1 * cos_w + two_sa),
                    -2.0 * a * (am1 + ap1 * cos_w),
                    a * (ap1 + am1 * cos_w - two_sa),
                    ap1 - am1 * cos_w + two_sa,
                    2.0 * (am1 - ap1 * cos_w),
                    ap1 - am1 * cos_w - two_sa,
                )
            }
            BiquadKind::Peaking { gain_db } => {
                let g = if gain_db.is_finite() {
                    f64::from(gain_db).clamp(-60.0, 60.0)
                } else {
                    0.0
                };
                let a = 10.0_f64.powf(g / 40.0);
                (
                    1.0 + alpha * a,
                    -2.0 * cos_w,
                    1.0 - alpha * a,
                    1.0 + alpha / a,
                    -2.0 * cos_w,
                    1.0 - alpha / a,
                )
            }
        };
        let inv_a0 = a0.recip();
        self.b0 = (b0 * inv_a0) as f32;
        self.b1 = (b1 * inv_a0) as f32;
        self.b2 = (b2 * inv_a0) as f32;
        self.a1 = (a1 * inv_a0) as f32;
        self.a2 = (a2 * inv_a0) as f32;
    }

    /// Clear internal delay state.
    pub fn reset(&mut self) {
        self.s1 = [0.0; 2];
        self.s2 = [0.0; 2];
    }

    /// Filter a single stereo frame in place.
    #[inline(always)]
    pub fn process_frame(&mut self, x: Frame) -> Frame {
        let mut y = [0.0; 2];
        for ch in 0..2 {
            let inp = if x[ch].is_finite() { x[ch] } else { 0.0 };
            let out = self.b0 * inp + self.s1[ch];
            let next_s1 = self.b1 * inp - self.a1 * out + self.s2[ch];
            let next_s2 = self.b2 * inp - self.a2 * out;
            self.s1[ch] = flush_denormal(next_s1);
            self.s2[ch] = flush_denormal(next_s2);
            y[ch] = out;
        }
        y
    }

    /// Filter an entire stereo buffer in place using SIMD L+R register pairing (NEON / SSE2 / scalar).
    #[inline]
    pub fn process(&mut self, frames: &mut [Frame]) {
        if frames.is_empty() {
            return;
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::*;
            // SAFETY: NEON is mandatory on aarch64; `Frame = [f32; 2]` matches `float32x2_t`.
            unsafe {
                let vb0 = vdup_n_f32(self.b0);
                let vb1 = vdup_n_f32(self.b1);
                let vb2 = vdup_n_f32(self.b2);
                let va1 = vdup_n_f32(-self.a1);
                let va2 = vdup_n_f32(-self.a2);
                let vmax = vdup_n_f32(f32::MAX);
                let vzero = vdup_n_f32(0.0);
                let mut s1 = vld1_f32(self.s1.as_ptr());
                let mut s2 = vld1_f32(self.s2.as_ptr());
                for frame in frames.iter_mut() {
                    let raw = vld1_f32(frame.as_ptr());
                    let x = vbsl_f32(vcle_f32(vabs_f32(raw), vmax), raw, vzero);
                    let y = vfma_f32(s1, vb0, x);
                    s1 = vfma_f32(vfma_f32(s2, vb1, x), va1, y);
                    s2 = vfma_f32(vmul_f32(vb2, x), va2, y);
                    vst1_f32(frame.as_mut_ptr(), y);
                }
                vst1_f32(self.s1.as_mut_ptr(), s1);
                vst1_f32(self.s2.as_mut_ptr(), s2);
            }
            self.s1 = self.s1.map(flush_denormal);
            self.s2 = self.s2.map(flush_denormal);
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            use core::arch::x86_64::*;
            // SAFETY: SSE2 is enabled; low 2 lanes of `__m128` hold stereo `[L, R]`.
            unsafe {
                let vb0 = _mm_set1_ps(self.b0);
                let vb1 = _mm_set1_ps(self.b1);
                let vb2 = _mm_set1_ps(self.b2);
                let va1 = _mm_set1_ps(self.a1);
                let va2 = _mm_set1_ps(self.a2);
                let sign_mask = _mm_set1_ps(-0.0);
                let vmax = _mm_set1_ps(f32::MAX);
                let mut s1 = _mm_setr_ps(self.s1[0], self.s1[1], 0.0, 0.0);
                let mut s2 = _mm_setr_ps(self.s2[0], self.s2[1], 0.0, 0.0);
                for frame in frames.iter_mut() {
                    let raw = _mm_castpd_ps(_mm_load_sd(frame.as_ptr().cast()));
                    let finite = _mm_cmple_ps(_mm_andnot_ps(sign_mask, raw), vmax);
                    let x = _mm_and_ps(raw, finite);
                    let y = _mm_add_ps(_mm_mul_ps(vb0, x), s1);
                    s1 = _mm_add_ps(_mm_sub_ps(_mm_mul_ps(vb1, x), _mm_mul_ps(va1, y)), s2);
                    s2 = _mm_sub_ps(_mm_mul_ps(vb2, x), _mm_mul_ps(va2, y));
                    _mm_store_sd(frame.as_mut_ptr().cast(), _mm_castps_pd(y));
                }
                let mut t1 = [0.0f32; 4];
                let mut t2 = [0.0f32; 4];
                _mm_storeu_ps(t1.as_mut_ptr(), s1);
                _mm_storeu_ps(t2.as_mut_ptr(), s2);
                self.s1 = [flush_denormal(t1[0]), flush_denormal(t1[1])];
                self.s2 = [flush_denormal(t2[0]), flush_denormal(t2[1])];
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
            for frame in frames.iter_mut() {
                *frame = self.process_frame(*frame);
            }
        }
    }
}

#[inline(always)]
pub fn flush_denormal(x: f32) -> f32 {
    if !x.is_finite() || x.abs() < 1e-24 {
        0.0
    } else {
        x
    }
}

/// Soft-knee master bus limiter using a branchless SIMD Padé `[3/2]` `tanh` curve
/// (`z * (27 + z²) / (27 + 9 z²)`), keeping signals below `threshold` linear and smoothly
/// saturating peaks toward `ceiling` with zero hard digital clipping.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoftLimiter {
    /// Linear region limit (`0.0..ceiling`, default `0.85`).
    pub threshold: f32,
    /// Maximum output peak (`<= 1.0`, default `1.0`).
    pub ceiling: f32,
    /// When `true`, compute shared peak gain from `max(|L|, |R|)` to preserve stereo image.
    pub stereo_linked: bool,
}

impl Default for SoftLimiter {
    fn default() -> Self {
        Self {
            threshold: 0.85,
            ceiling: 1.0,
            stereo_linked: false,
        }
    }
}

impl SoftLimiter {
    #[inline(always)]
    pub fn pade_tanh(z: f32) -> f32 {
        let z = z.clamp(-3.0, 3.0);
        let z2 = z * z;
        z * (27.0 + z2) / (27.0 + 9.0 * z2)
    }

    /// Apply soft-knee saturation to a single scalar sample.
    #[inline(always)]
    pub fn process_sample(&self, x: f32) -> f32 {
        if !x.is_finite() {
            return 0.0;
        }
        let ceiling = if self.ceiling.is_finite() {
            self.ceiling.clamp(1e-4, 1.0)
        } else {
            1.0
        };
        let thresh = if self.threshold.is_finite() {
            self.threshold.clamp(0.0, ceiling - 1e-5)
        } else {
            (ceiling * 0.85).min(ceiling - 1e-5)
        };
        let head = ceiling - thresh;
        let ax = x.abs();
        if ax <= thresh {
            return x;
        }
        let over = (ax - thresh) / head;
        x.signum() * (thresh + head * Self::pade_tanh(over))
    }

    /// Apply soft-knee limiting in place across `frames` using SIMD Padé `[3/2]` `tanh`
    /// (NEON 4-wide / AVX2 8-wide / SSE2 4-wide / scalar fallback).
    pub fn process(&self, frames: &mut [Frame]) {
        if frames.is_empty() {
            return;
        }
        let ceiling = if self.ceiling.is_finite() {
            self.ceiling.clamp(1e-4, 1.0)
        } else {
            1.0
        };
        let thresh = if self.threshold.is_finite() {
            self.threshold.clamp(0.0, ceiling - 1e-5)
        } else {
            (ceiling * 0.85).min(ceiling - 1e-5)
        };
        let head = ceiling - thresh;
        let inv_head = head.recip();

        if self.stereo_linked {
            for frame in frames.iter_mut() {
                let l = if frame[0].is_finite() { frame[0] } else { 0.0 };
                let r = if frame[1].is_finite() { frame[1] } else { 0.0 };
                let peak = l.abs().max(r.abs());
                if peak > thresh {
                    let target = thresh + head * Self::pade_tanh((peak - thresh) * inv_head);
                    let g = target / peak;
                    frame[0] = l * g;
                    frame[1] = r * g;
                } else {
                    frame[0] = l;
                    frame[1] = r;
                }
            }
            return;
        }

        let flat = frames.as_flattened_mut();
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
        {
            Self::process_flat_neon(flat, thresh, head, inv_head);
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime feature check confirmed AVX2.
                unsafe {
                    Self::process_flat_avx2(flat, thresh, head, inv_head);
                }
                return;
            }
            #[cfg(target_feature = "sse2")]
            {
                Self::process_flat_sse2(flat, thresh, head, inv_head);
            }
            #[cfg(not(target_feature = "sse2"))]
            {
                for x in flat {
                    *x = self.process_sample(*x);
                }
            }
        }
        #[cfg(not(all(
            feature = "simd",
            any(
                all(target_arch = "aarch64", target_feature = "neon"),
                target_arch = "x86_64"
            )
        )))]
        {
            for x in flat {
                *x = self.process_sample(*x);
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    pub fn process_flat_neon(buf: &mut [f32], thresh: f32, head: f32, inv_head: f32) {
        use core::arch::aarch64::*;
        let n = buf.len();
        let mut i = 0;
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n` keeps loads/stores in bounds.
        unsafe {
            let vthresh = vdupq_n_f32(thresh);
            let vhead = vdupq_n_f32(head);
            let vinv_head = vdupq_n_f32(inv_head);
            let v27 = vdupq_n_f32(27.0);
            let v9 = vdupq_n_f32(9.0);
            let v3 = vdupq_n_f32(3.0);
            let vzero = vdupq_n_f32(0.0);
            let sign_mask = vdupq_n_u32(0x8000_0000);
            let ptr = buf.as_mut_ptr();
            while i + 4 <= n {
                let x = vld1q_f32(ptr.add(i));
                let ax = vabsq_f32(x);
                let finite = vcleq_f32(ax, vdupq_n_f32(f32::MAX));
                let sign = vandq_u32(vreinterpretq_u32_f32(x), sign_mask);
                let over = vmulq_f32(vmaxq_f32(vsubq_f32(ax, vthresh), vzero), vinv_head);
                let z = vminq_f32(over, v3);
                let z2 = vmulq_f32(z, z);
                let th = vdivq_f32(vmulq_f32(z, vaddq_f32(v27, z2)), vfmaq_f32(v27, v9, z2));
                let lim = vfmaq_f32(vthresh, vhead, th);
                let mag = vbslq_f32(vcgtq_f32(ax, vthresh), lim, ax);
                let signed = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(mag), sign));
                let out = vbslq_f32(finite, signed, vzero);
                vst1q_f32(ptr.add(i), out);
                i += 4;
            }
        }
        for x in &mut buf[i..] {
            if !x.is_finite() {
                *x = 0.0;
            } else if x.abs() > thresh {
                *x = x.signum() * (thresh + head * Self::pade_tanh((x.abs() - thresh) * inv_head));
            }
        }
    }

    /// # Safety
    /// Caller must verify AVX2 support.
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    #[target_feature(enable = "avx2")]
    pub fn process_flat_avx2(buf: &mut [f32], thresh: f32, head: f32, inv_head: f32) {
        use core::arch::x86_64::*;
        let n = buf.len();
        let mut i = 0;
        // SAFETY: AVX2 is guaranteed by `#[target_feature]`; `i + 8 <= n` stays in bounds.
        unsafe {
            let vthresh = _mm256_set1_ps(thresh);
            let vhead = _mm256_set1_ps(head);
            let vinv_head = _mm256_set1_ps(inv_head);
            let v27 = _mm256_set1_ps(27.0);
            let v9 = _mm256_set1_ps(9.0);
            let v3 = _mm256_set1_ps(3.0);
            let vzero = _mm256_setzero_ps();
            let vmax = _mm256_set1_ps(f32::MAX);
            let sign_mask = _mm256_set1_ps(-0.0);
            let ptr = buf.as_mut_ptr();
            while i + 8 <= n {
                let x = _mm256_loadu_ps(ptr.add(i));
                let sign = _mm256_and_ps(x, sign_mask);
                let ax = _mm256_andnot_ps(sign_mask, x);
                let finite = _mm256_cmp_ps::<_CMP_LE_OQ>(ax, vmax);
                let over =
                    _mm256_mul_ps(_mm256_max_ps(_mm256_sub_ps(ax, vthresh), vzero), vinv_head);
                let z = _mm256_min_ps(over, v3);
                let z2 = _mm256_mul_ps(z, z);
                let num = _mm256_mul_ps(z, _mm256_add_ps(v27, z2));
                let den = _mm256_add_ps(v27, _mm256_mul_ps(v9, z2));
                let th = _mm256_div_ps(num, den);
                let lim = _mm256_add_ps(vthresh, _mm256_mul_ps(vhead, th));
                let over_mask = _mm256_cmp_ps::<_CMP_GT_OQ>(ax, vthresh);
                let mag = _mm256_blendv_ps(ax, lim, over_mask);
                let signed = _mm256_or_ps(mag, sign);
                let out = _mm256_and_ps(signed, finite);
                _mm256_storeu_ps(ptr.add(i), out);
                i += 8;
            }
        }
        for x in &mut buf[i..] {
            if !x.is_finite() {
                *x = 0.0;
            } else if x.abs() > thresh {
                *x = x.signum() * (thresh + head * Self::pade_tanh((x.abs() - thresh) * inv_head));
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    pub fn process_flat_sse2(buf: &mut [f32], thresh: f32, head: f32, inv_head: f32) {
        use core::arch::x86_64::*;
        let n = buf.len();
        let mut i = 0;
        // SAFETY: SSE2 is enabled; `i + 4 <= n` stays in bounds.
        unsafe {
            let vthresh = _mm_set1_ps(thresh);
            let vhead = _mm_set1_ps(head);
            let vinv_head = _mm_set1_ps(inv_head);
            let v27 = _mm_set1_ps(27.0);
            let v9 = _mm_set1_ps(9.0);
            let v3 = _mm_set1_ps(3.0);
            let vzero = _mm_setzero_ps();
            let vmax = _mm_set1_ps(f32::MAX);
            let sign_mask = _mm_set1_ps(-0.0);
            let ptr = buf.as_mut_ptr();
            while i + 4 <= n {
                let x = _mm_loadu_ps(ptr.add(i));
                let sign = _mm_and_ps(x, sign_mask);
                let ax = _mm_andnot_ps(sign_mask, x);
                let finite = _mm_cmple_ps(ax, vmax);
                let over = _mm_mul_ps(_mm_max_ps(_mm_sub_ps(ax, vthresh), vzero), vinv_head);
                let z = _mm_min_ps(over, v3);
                let z2 = _mm_mul_ps(z, z);
                let num = _mm_mul_ps(z, _mm_add_ps(v27, z2));
                let den = _mm_add_ps(v27, _mm_mul_ps(v9, z2));
                let th = _mm_div_ps(num, den);
                let lim = _mm_add_ps(vthresh, _mm_mul_ps(vhead, th));
                let over_mask = _mm_cmpgt_ps(ax, vthresh);
                let mag = _mm_or_ps(_mm_and_ps(over_mask, lim), _mm_andnot_ps(over_mask, ax));
                let signed = _mm_or_ps(mag, sign);
                let out = _mm_and_ps(signed, finite);
                _mm_storeu_ps(ptr.add(i), out);
                i += 4;
            }
        }
        for x in &mut buf[i..] {
            if !x.is_finite() {
                *x = 0.0;
            } else if x.abs() > thresh {
                *x = x.signum() * (thresh + head * Self::pade_tanh((x.abs() - thresh) * inv_head));
            }
        }
    }
}
