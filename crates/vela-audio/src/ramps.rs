//! Click-free changes of gain and pitch.
use crate::{Frame, simd};

/// Independent linear ramps in output frames. A new target starts from the
/// last rendered value, even if the previous ramp was interrupted.
#[derive(Default)]
pub struct Ramps {
    pub gain_from: Frame,
    pub step_from: f64,
    pub gain_left: u32,
    pub step_left: u32,
}
impl Ramps {
    pub const FRAMES: u32 = 128;

    pub fn gain(&self, target: Frame) -> Frame {
        if self.gain_left == 0 {
            return target;
        }
        let t = self.gain_left as f32 / Self::FRAMES as f32;
        // The difference of opposite full-scale endpoints may exceed f32.
        // Widen only during automation, then round the convex result once.
        std::array::from_fn(|i| {
            let end = f64::from(target[i]);
            (end + (f64::from(self.gain_from[i]) - end) * f64::from(t)) as f32
        })
    }

    #[cfg(feature = "voices")]
    #[inline]
    pub fn peak(&self, [l, r]: Frame) -> f32 {
        let end = l.abs().max(r.abs());
        if self.gain_left == 0 {
            return end;
        }
        let [a, b] = self.gain([l, r]);
        end.max(a.abs()).max(b.abs())
    }

    pub fn step(&self, target: f64) -> f64 {
        if self.step_left == 0 {
            return target;
        }
        let t = f64::from(self.step_left) / f64::from(Self::FRAMES);
        target + (self.step_from - target) * t
    }

    /// Keep steady voices off the countdown and interpolation paths.
    #[inline]
    pub fn mix_gain(&mut self, dst: &mut [Frame], src: &[Frame], target: Frame, spatial: bool) {
        if spatial {
            let n = self.ramp_gain(dst, src, target, |s| [s[0].midpoint(s[1]); 2]);
            simd::add_mono(&mut dst[n..], &src[n..], target);
        } else {
            // Native stereo already has the layout of a gain line. No staging or
            // repeated SIMD dispatch when a block contains an entire transition.
            let n = dst.len().min(src.len()).min(self.gain_left as usize);
            if n > 0 {
                GainLine::new(self, target).add(&mut dst[..n], &src[..n]);
                self.gain_left -= n as u32;
            }
            simd::add(&mut dst[n..], &src[n..], target);
        }
    }
    /// Mix what is left of the ramp, and say how many frames that were. `frame` makes stereo of
    /// a sample.
    #[inline]
    pub fn ramp_gain<S: Copy>(
        &mut self,
        dst: &mut [Frame],
        src: &[S],
        target: Frame,
        frame: impl Fn(S) -> Frame,
    ) -> usize {
        let n = dst.len().min(src.len()).min(self.gain_left as usize);
        if n > 0 {
            let mut stereo = [[0.; 2]; 32];
            for (dst, src) in dst[..n]
                .chunks_mut(stereo.len())
                .zip(src.chunks(stereo.len()))
            {
                for (to, &s) in stereo.iter_mut().zip(src) {
                    *to = frame(s);
                }
                let line = GainLine::new(self, target);
                line.add(dst, &stereo[..dst.len()]);
                self.gain_left -= dst.len() as u32;
            }
        }
        n
    }

    #[inline]
    pub fn advance(
        &mut self,
        target: Frame,
        step: f64,
        ticks: f64,
        rate: f64,
    ) -> (Frame, f64, f64) {
        if self.gain_left | self.step_left == 0 {
            return (target, step, ticks);
        }
        self.gain_left = self.gain_left.saturating_sub(1);
        self.step_left = self.step_left.saturating_sub(1);
        let gain = self.gain(target);
        if self.step_left == 0 {
            (gain, step, ticks)
        } else {
            // Smooth source frames per second, never the device clock.
            let delta = self.step(ticks);
            (gain, delta / rate, delta)
        }
    }

    #[inline]
    pub fn retarget(&mut self, (gain, step): (Frame, f64), target: Frame, next: f64) {
        if gain != target {
            self.gain_from = self.gain(gain);
            self.gain_left = Self::FRAMES;
        }
        if step != next {
            self.step_from = self.step(step);
            self.step_left = Self::FRAMES;
        }
    }
}

/// The gain of [`Ramps::gain`] for a row of frames: `end + slope * left`, where `left` counts down
/// by one before each of them.
#[derive(Clone, Copy, Debug)]
pub struct GainLine {
    pub end: [f64; 2],
    pub slope: [f64; 2],
    pub left: f64,
}
impl GainLine {
    pub fn new(ramps: &Ramps, target: Frame) -> Self {
        let end = target.map(f64::from);
        // In f64, for the difference of opposite endpoints may exceed f32.
        let slope = |i: usize| (f64::from(ramps.gain_from[i]) - end[i]) / f64::from(Ramps::FRAMES);
        Self {
            end,
            slope: [slope(0), slope(1)],
            left: f64::from(ramps.gain_left),
        }
    }

    /// Add `src` to `dst`. A sum that overflows is left out, as in [`simd::add_frame`].
    #[inline]
    pub fn add(self, dst: &mut [Frame], src: &[Frame]) {
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 was detected at runtime.
                unsafe { self.add_avx2(dst, src) }
            } else {
                self.add_sse2(dst, src);
            }
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
        self.add_neon(dst, src);
        #[cfg(not(all(
            feature = "simd",
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_feature = "neon")
            )
        )))]
        self.add_scalar(dst, src);
    }

    pub fn add_scalar(mut self, dst: &mut [Frame], src: &[Frame]) {
        for (d, &s) in dst.iter_mut().zip(src) {
            self.left -= 1.;
            let gain = std::array::from_fn(|i| (self.end[i] + self.slope[i] * self.left) as f32);
            simd::add_frame(d, s, gain);
        }
    }

    /// # Safety
    /// The CPU must support AVX2.
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    #[target_feature(enable = "avx2")]
    pub fn add_avx2(mut self, dst: &mut [Frame], src: &[Frame]) {
        use std::arch::x86_64::*;
        let n = dst.len().min(src.len());
        // When one endpoint is silence the weight is an exact multiple of 1/128.
        // One f32 multiplication gives the same rounding as the general f64 line.
        let frames = f64::from(Ramps::FRAMES);
        let from = self.slope.map(|s| s * frames);
        if n >= 4 && (self.end == [0.; 2] || from == self.end.map(|v| -v)) {
            let (out, tail) = dst[..n].as_chunks_mut::<4>();
            let (input, rest) = src[..n].as_chunks::<4>();
            let (gain, start, step) = if self.end == [0.; 2] {
                (from, self.left, -1.)
            } else {
                (self.end, frames - self.left, 1.)
            };
            let [l, r] = gain.map(|v| v as f32);
            let gain = _mm256_setr_ps(l, r, l, r, l, r, l, r);
            let weight = |i: f64| ((start + step * i) / frames) as f32;
            let [a, b, c, d] = [1., 2., 3., 4.].map(weight);
            let mut at = _mm256_setr_ps(a, a, b, b, c, c, d, d);
            let stride = _mm256_set1_ps((4. * step / frames) as f32);
            for (dst, src) in out.iter_mut().zip(input) {
                let p = dst.as_mut_ptr().cast::<f32>();
                // SAFETY: each four-frame chunk contains exactly eight contiguous
                // f32 lanes. Input and output are disjoint and need no alignment.
                unsafe {
                    let old = _mm256_loadu_ps(p);
                    let samples = _mm256_loadu_ps(src.as_ptr().cast());
                    let sum = _mm256_add_ps(old, _mm256_mul_ps(samples, _mm256_mul_ps(gain, at)));
                    let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.), sum);
                    let valid = _mm256_cmp_ps::<_CMP_LE_OQ>(abs, _mm256_set1_ps(f32::MAX));
                    let kept =
                        _mm256_or_ps(_mm256_and_ps(valid, sum), _mm256_andnot_ps(valid, old));
                    _mm256_storeu_ps(p, kept);
                }
                at = _mm256_add_ps(at, stride);
            }
            self.left -= (out.len() * 4) as f64;
            self.add_scalar(tail, rest);
            return;
        }
        let (out, tail) = dst[..n].as_chunks_mut::<2>();
        let (input, rest) = src[..n].as_chunks::<2>();
        let ([e0, e1], [s0, s1], left) = (self.end, self.slope, self.left);
        self.left -= (out.len() * 2) as f64;
        let end = _mm256_setr_pd(e0, e1, e0, e1);
        let slope = _mm256_setr_pd(s0, s1, s0, s1);
        let mut at = _mm256_setr_pd(left - 1., left - 1., left - 2., left - 2.);
        let (sign, max) = (_mm_set1_ps(-0.), _mm_set1_ps(f32::MAX));
        for (d, s) in out.iter_mut().zip(input) {
            let gain = _mm256_cvtpd_ps(_mm256_add_pd(end, _mm256_mul_pd(slope, at)));
            at = _mm256_sub_pd(at, _mm256_set1_pd(2.));
            let p = d.as_mut_ptr().cast::<f32>();
            // SAFETY: both chunks hold four adjacent floats, and the borrows are distinct.
            unsafe {
                let old = _mm_loadu_ps(p);
                let sum = _mm_add_ps(old, _mm_mul_ps(_mm_loadu_ps(s.as_ptr().cast()), gain));
                let valid = _mm_cmple_ps(_mm_andnot_ps(sign, sum), max);
                let kept = _mm_or_ps(_mm_and_ps(valid, sum), _mm_andnot_ps(valid, old));
                _mm_storeu_ps(p, kept);
            }
        }
        self.add_scalar(tail, rest);
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    pub fn add_sse2(mut self, dst: &mut [Frame], src: &[Frame]) {
        use std::arch::x86_64::*;
        let n = dst.len().min(src.len());
        let (out, tail) = dst[..n].as_chunks_mut::<2>();
        let (input, rest) = src[..n].as_chunks::<2>();
        let left = self.left;
        self.left -= (out.len() * 2) as f64;
        // SAFETY: SSE2 is enabled, both chunks hold four adjacent floats, and the borrows are
        // distinct.
        unsafe {
            let end = _mm_loadu_pd(self.end.as_ptr());
            let slope = _mm_loadu_pd(self.slope.as_ptr());
            let (sign, max) = (_mm_set1_ps(-0.), _mm_set1_ps(f32::MAX));
            let mut at = _mm_set1_pd(left);
            for (d, s) in out.iter_mut().zip(input) {
                let mut next = || {
                    at = _mm_sub_pd(at, _mm_set1_pd(1.));
                    _mm_cvtpd_ps(_mm_add_pd(end, _mm_mul_pd(slope, at)))
                };
                let gain = _mm_movelh_ps(next(), next());
                let p = d.as_mut_ptr().cast::<f32>();
                let old = _mm_loadu_ps(p);
                let sum = _mm_add_ps(old, _mm_mul_ps(_mm_loadu_ps(s.as_ptr().cast()), gain));
                let valid = _mm_cmple_ps(_mm_andnot_ps(sign, sum), max);
                let kept = _mm_or_ps(_mm_and_ps(valid, sum), _mm_andnot_ps(valid, old));
                _mm_storeu_ps(p, kept);
            }
        }
        self.add_scalar(tail, rest);
    }

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    pub fn add_neon(mut self, dst: &mut [Frame], src: &[Frame]) {
        use std::arch::aarch64::*;
        let n = dst.len().min(src.len());
        let (out, tail) = dst[..n].as_chunks_mut::<2>();
        let (input, rest) = src[..n].as_chunks::<2>();
        let left = self.left;
        self.left -= (out.len() * 2) as f64;
        // SAFETY: NEON is enabled, both chunks hold four adjacent floats, and the borrows are
        // distinct.
        unsafe {
            let end = vld1q_f64(self.end.as_ptr());
            let slope = vld1q_f64(self.slope.as_ptr());
            let max = vdupq_n_f32(f32::MAX);
            let mut at = vdupq_n_f64(left);
            for (d, s) in out.iter_mut().zip(input) {
                let mut next = || {
                    at = vsubq_f64(at, vdupq_n_f64(1.));
                    vcvt_f32_f64(vaddq_f64(end, vmulq_f64(slope, at)))
                };
                let gain = vcombine_f32(next(), next());
                let p = d.as_mut_ptr().cast::<f32>();
                let old = vld1q_f32(p);
                let sum = vaddq_f32(old, vmulq_f32(vld1q_f32(s.as_ptr().cast()), gain));
                vst1q_f32(p, vbslq_f32(vcleq_f32(vabsq_f32(sum), max), sum, old));
            }
        }
        self.add_scalar(tail, rest);
    }
}
