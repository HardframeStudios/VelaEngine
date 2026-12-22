//! Stereo room return. Prepare on the control thread, then call `process` on
//! the effects submix before adding music, or `wet` on a separate room send.
//! Keep feeding silence after the source stops: the room owns its own tail.
use crate::{Frame, Ramps, simd};

#[derive(Clone, Copy, Debug)]
pub struct ReverbSettings {
    /// Scale of all acoustic path lengths, 0.25..=4.
    pub size: f32,
    /// Approximate low-frequency time to decay by 60 dB, 0.1..=20 seconds.
    pub decay: f32,
    /// Corresponding time at Nyquist, 0.05..=decay seconds.
    pub high_decay: f32,
    /// Linear gains of discrete reflections and diffuse sound respectively.
    pub early: f32,
    pub late: f32,
}
impl Default for ReverbSettings {
    fn default() -> Self {
        Self {
            size: 1.,
            decay: 1.4,
            high_decay: 0.38,
            early: 0.24,
            late: 0.2,
        }
    }
}

pub struct Delay {
    pub samples: Box<[f32]>,
    pub head: usize,
}
impl Delay {
    pub fn new(length: usize) -> Self {
        Self {
            samples: vec![0.; length.max(1)].into_boxed_slice(),
            head: 0,
        }
    }
    #[inline]
    pub fn push(&mut self, value: f32) {
        // Kill inaudible tails before subnormals slow down the feedback path.
        self.samples[self.head] = if value.abs() > 1e-25 { value } else { 0. };
        self.head += 1;
        if self.head == self.samples.len() {
            self.head = 0;
        }
    }
    /// Lossless all-pass section for building echo density before feedback.
    #[inline]
    pub fn diffuse(&mut self, input: f32, coefficient: f32) -> f32 {
        let out = self.samples[self.head] - coefficient * input;
        self.push(input + coefficient * out);
        out
    }
}

pub struct Reverb {
    pub rate: u32,
    pub early: f32,
    pub late: f32,
    /// Automatable return gain. Does not change the energy inside the room.
    pub gain: f32,
    pub previous: Option<f32>,
    pub ramps: Ramps,
    pub reflections: Box<[Frame]>,
    pub paths: [usize; 4],
    /// Interaural delay of the far ear for lateral reflections.
    pub ear_delay: usize,
    pub head: usize,
    pub diffusers: [Delay; 4],
    pub lines: [Delay; 8],
    pub feed: [f32; 8],
    pub pole: [f32; 8],
    pub memory: [f32; 8],
}
impl Reverb {
    /// Supports 8–384 kHz. No allocation, locks or transcendentals after setup.
    pub fn new(rate: u32, settings: ReverbSettings) -> Option<Self> {
        let ReverbSettings {
            size,
            decay,
            high_decay,
            early,
            late,
        } = settings;
        if !(8000..=384000).contains(&rate)
            || !(0.25..=4.).contains(&size)
            || !(0.1..=20.).contains(&decay)
            || !(0.05..=decay).contains(&high_decay)
            || !(0.0..=1.).contains(&early)
            || !(0.0..=1.).contains(&late)
        {
            return None;
        }
        let samples = |ms: f32| (rate as f32 * size * ms * 0.001).round() as usize;
        let paths = [6.7, 10.9, 16.3, 23.9].map(samples);
        let diffusers = [2.3, 3.7, 5.3, 7.1].map(|ms| Delay::new(samples(ms) | 1));
        // Unequal prime periods avoid short common repeat cycles at different
        // output rates. Delay lengths and the prime search are bounded above
        // by the validated rate and room scale.
        let lines = [19.1, 22.7, 27.1, 30.7, 34.9, 39.7, 43.3, 48.7].map(|ms| {
            let mut n = samples(ms) | 1;
            while (3..)
                .step_by(2)
                .take_while(|d| d * d <= n)
                .any(|d| n.is_multiple_of(d))
            {
                n += 2;
            }
            Delay::new(n)
        });
        let mut feed = [0.; 8];
        let mut pole = [0.; 8];
        for (i, line) in lines.iter().enumerate() {
            // Set DC and Nyquist gains independently. Each traversal loses
            // 60 dB * delay_seconds / RT60, not a fixed amount per bounce.
            let exponent = -3. * line.samples.len() as f32 / rate as f32;
            let dc = 10_f32.powf(exponent / decay);
            let hf = 10_f32.powf(exponent / high_decay);
            // Extreme room sizes and damping can round the pole to unity.
            // Keep the line strictly dissipative even in single precision.
            pole[i] = ((dc - hf) / (dc + hf)).min(0.9999);
            feed[i] = dc * (1. - pole[i]);
        }
        Some(Self {
            rate,
            early,
            late,
            gain: 1.,
            previous: None,
            ramps: Ramps::default(),
            reflections: vec![[0.; 2]; paths[3] + 1].into_boxed_slice(),
            ear_delay: (rate as f32 * 0.00039).round() as usize,
            paths,
            head: 0,
            diffusers,
            lines,
            feed,
            pole,
            memory: [0.; 8],
        })
    }

    pub fn reset(&mut self) {
        self.reflections.fill([0.; 2]);
        self.head = 0;
        self.memory.fill(0.);
        self.previous = None;
        self.ramps = Ramps::default();
        for line in self.lines.iter_mut().chain(&mut self.diffusers) {
            line.samples.fill(0.);
            line.head = 0;
        }
    }

    /// Normalized eight-point Hadamard butterfly: redistribute feedback
    /// without amplifying it. Only the two damping coefficients remove energy.
    #[inline]
    pub fn scatter(x: [f32; 8]) -> [f32; 8] {
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
        {
            use std::arch::aarch64::*;
            // SAFETY: NEON enabled; `x` has exact length 8 floats.
            unsafe {
                let a = vld1q_f32(x.as_ptr());
                let b = vld1q_f32(x.as_ptr().add(4));
                // Stage 1 (width = 4)
                let s0 = vaddq_f32(a, b);
                let s1 = vsubq_f32(a, b);
                // Stage 2 (width = 2): swap low/high pairs via vextq_f32::<2>
                let p0_lo = vcombine_f32(vget_low_f32(s0), vget_low_f32(s1));
                let p0_hi = vcombine_f32(vget_high_f32(s0), vget_high_f32(s1));
                let t_sum = vaddq_f32(p0_lo, p0_hi);
                let t_dif = vsubq_f32(p0_lo, p0_hi);
                // Reassemble: [s0_0+s0_2, s0_1+s0_3, s0_0-s0_2, s0_1-s0_3] & [s1_...]
                let u0 = vcombine_f32(vget_low_f32(t_sum), vget_low_f32(t_dif));
                let u1 = vcombine_f32(vget_high_f32(t_sum), vget_high_f32(t_dif));
                // Stage 3 (width = 1): deinterleave even/odd lanes
                let ev = vuzp1q_f32(u0, u1);
                let od = vuzp2q_f32(u0, u1);
                let scale = vdupq_n_f32(0.5 * std::f32::consts::FRAC_1_SQRT_2);
                let r_sum = vmulq_f32(vaddq_f32(ev, od), scale);
                let r_dif = vmulq_f32(vsubq_f32(ev, od), scale);
                let out0 = vzip1q_f32(r_sum, r_dif);
                let out1 = vzip2q_f32(r_sum, r_dif);
                let mut out = [0.0f32; 8];
                vst1q_f32(out.as_mut_ptr(), out0);
                vst1q_f32(out.as_mut_ptr().add(4), out1);
                out
            }
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            use std::arch::x86_64::*;
            // SAFETY: SSE2 is enabled; `x` has exact length 8 floats.
            unsafe {
                let a = _mm_loadu_ps(x.as_ptr());
                let b = _mm_loadu_ps(x.as_ptr().add(4));
                // Stage 1 (width = 4)
                let s0 = _mm_add_ps(a, b);
                let s1 = _mm_sub_ps(a, b);
                // Stage 2 (width = 2): [s0_0, s0_1, s1_0, s1_1] & [s0_2, s0_3, s1_2, s1_3]
                let p_lo = _mm_movelh_ps(s0, s1);
                let p_hi = _mm_movehl_ps(s1, s0);
                let t_sum = _mm_add_ps(p_lo, p_hi);
                let t_dif = _mm_sub_ps(p_lo, p_hi);
                let u0 = _mm_movelh_ps(t_sum, t_dif);
                let u1 = _mm_movehl_ps(t_dif, t_sum);
                // Stage 3 (width = 1): deinterleave even/odd lanes
                let ev = _mm_shuffle_ps::<0x88>(u0, u1);
                let od = _mm_shuffle_ps::<0xDD>(u0, u1);
                let scale = _mm_set1_ps(0.5 * std::f32::consts::FRAC_1_SQRT_2);
                let r_sum = _mm_mul_ps(_mm_add_ps(ev, od), scale);
                let r_dif = _mm_mul_ps(_mm_sub_ps(ev, od), scale);
                let out0 = _mm_unpacklo_ps(r_sum, r_dif);
                let out1 = _mm_unpackhi_ps(r_sum, r_dif);
                let mut out = [0.0f32; 8];
                _mm_storeu_ps(out.as_mut_ptr(), out0);
                _mm_storeu_ps(out.as_mut_ptr().add(4), out1);
                out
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
            let mut x = x;
            for width in [4, 2, 1] {
                for pair in x.chunks_exact_mut(2 * width) {
                    let (a, b) = pair.split_at_mut(width);
                    for (a, b) in a.iter_mut().zip(b) {
                        (*a, *b) = (*a + *b, *a - *b);
                    }
                }
            }
            x.map(|v| v * (0.5 * std::f32::consts::FRAC_1_SQRT_2))
        }
    }

    /// Render only the return for one stereo frame. The input can be an
    /// independent pre-occlusion send. Left and right never collapse to mono.
    #[inline]
    pub fn wet(&mut self, input: Frame) -> Frame {
        // Reserve exponent headroom for feedback, including extreme finite PCM.
        let input = input.map(|v| if v.abs() <= 1e18 { v } else { 0. });
        self.reflections[self.head] = input;
        let len = self.reflections.len();
        let tap = |delay| {
            let i = if self.head >= delay {
                self.head
            } else {
                self.head + len
            };
            self.reflections[i - delay]
        };
        let [a, b, c, d] = self.paths.map(tap);
        // Keep head width independent of room size. Even at the smallest
        // size these two contralateral taps fit before the final reflection.
        let far_left = tap(self.paths[1] + self.ear_delay)[1];
        let far_right = tap(self.paths[0] + self.ear_delay)[0];
        self.head += 1;
        if self.head == len {
            self.head = 0;
        }
        let early = [
            0.7 * a[0] + 0.45 * far_left - 0.32 * c[0] + 0.21 * d[1],
            0.7 * b[1] + 0.45 * far_right + 0.32 * d[1] - 0.21 * c[0],
        ];
        let [l1, r1, l2, r2] = &mut self.diffusers;
        let l = 0.5 * l2.diffuse(l1.diffuse(input[0], 0.67), -0.58);
        let r = 0.5 * r2.diffuse(r1.diffuse(input[1], -0.67), 0.58);
        let send = [l, r, -r, l, r, -l, l, r];
        let x = self.lines.each_ref().map(|line| line.samples[line.head]);
        self.memory = std::array::from_fn(|i| {
            let y = x[i] * self.feed[i] + self.memory[i] * self.pole[i];
            if y.abs() > 1e-25 { y } else { 0. }
        });
        let feedback = Self::scatter(self.memory);
        for ((line, y), s) in self.lines.iter_mut().zip(feedback).zip(send) {
            line.push(y + s);
        }
        let late = [x[0] - x[3] + x[4] + x[7], x[1] + x[2] - x[5] + x[6]];
        let gain = if self.gain.is_finite() {
            self.gain.clamp(0., 4.)
        } else {
            0.
        };
        if let Some(last) = self.previous.replace(gain)
            && last != gain
        {
            self.ramps.retarget(([last; 2], 0.), [gain; 2], 0.);
        }
        self.ramps.gain_left = self.ramps.gain_left.saturating_sub(1);
        let gain = self.ramps.gain([gain; 2])[0];
        std::array::from_fn(|i| gain * (early[i] * self.early + late[i] * (0.5 * self.late)))
    }

    /// In-place insert. Preserve dry headroom; limit at the final device sink.
    pub fn process(&mut self, block: &mut [Frame]) {
        for frame in block {
            *frame = frame.map(|x| if x.is_finite() { x } else { 0. });
            let wet = self.wet(*frame);
            simd::add_frame(frame, wet, [1.; 2]);
        }
    }
}
