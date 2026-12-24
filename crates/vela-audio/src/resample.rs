//! Polyphase Blackman-windowed sinc. Each phase has unit DC gain. Cutoff
//! banks suppress aliases when pitching up; no transcendental work per tap.
use crate::Frame;
use std::f64::consts::PI;
pub const TAPS: usize = 64;
pub const PHASES: usize = 32;
/// The wide filter takes over by 1.75:1. Cover reciprocal rates down
/// to 18/32, including both sides of the last interpolated interval.
pub const CUTOFF_STEPS: usize = 32;
pub const BANKS: usize = 16;
pub const LEFT: usize = TAPS / 2 - 1;
pub type Kernel = [f32; TAPS];
pub type Phases = [Kernel; PHASES + 1];

/// For large reductions, keep the filter width constant in *output* time.
/// The same scratch space fits 44:1 at full quality. Beyond that the work
/// stays bounded and the transition band widens.
pub const WIDE_RADIUS: usize = 24;
pub const MAX_TAPS: usize = TAPS * (PHASES + 1);
pub const RESOLUTION: usize = 128;
pub struct Prototype {
    pub half: Box<[f32]>,
    pub radius: usize,
}
impl Prototype {
    pub fn new(radius: usize, cutoff: f64, resolution: usize) -> Self {
        let half = (0..=radius * resolution)
            .map(|i| {
                if i == 0 {
                    return cutoff as f32;
                }
                let x = PI * i as f64 / resolution as f64;
                let angle = x / radius as f64;
                let window = 0.42 + 0.5 * angle.cos() + 0.08 * (2. * angle).cos();
                (window * (x * cutoff).sin() / x) as f32
            })
            .collect();
        Self { half, radius }
    }
    pub fn taps(&self, step: f64) -> usize {
        2 * ((self.radius as f64 * step.max(1.)).ceil() as usize).min(MAX_TAPS / 2)
    }
    pub fn fill(&self, kernel: &mut [f32], step: f64, fraction: f64) {
        let center = (kernel.len() / 2 - 1) as f64 + fraction;
        let scale = (self.half.len() - 1) as f64 / (self.radius as f64 * step.max(1.));
        let mut sum = 0.;
        for (i, k) in kernel.iter_mut().enumerate() {
            let x = (i as f64 - center).abs() * scale;
            let j = x as usize;
            *k = if j < self.half.len() - 1 {
                self.half[j] + (self.half[j + 1] - self.half[j]) * x.fract() as f32
            } else {
                0.
            };
            sum += *k;
        }
        let gain = 1. / sum;
        for k in kernel {
            *k *= gain;
        }
    }
    pub fn sample(&self, frames: &[Frame], pos: f64, step: f64, wrap: bool) -> Frame {
        if !(0.0..frames.len() as f64).contains(&pos) {
            return [0.; 2];
        }
        // Most non-repeating reductions (e.g. 96 to 44.1 kHz) need
        // fewer than 128 taps. Don't zero an 8 KiB buffer for each frame.
        let taps = self.taps(step);
        let mut short;
        let mut long;
        let kernel = if taps <= 128 {
            short = [0.; 128];
            &mut short[..taps]
        } else {
            long = [0.; MAX_TAPS];
            &mut long[..taps]
        };
        self.fill(kernel, step, pos.fract());
        Sinc::apply(kernel, frames, pos as usize, wrap)
    }
}

#[derive(Clone, Copy)]
pub enum Prepared<'a> {
    /// Copy integer positions exactly; fractional seeks still need the FIR.
    Unity(&'a Phases),
    Fast(&'a Phases),
    Wide {
        sinc: &'a Sinc,
        step: f64,
        /// Consecutive, equally spaced phases for short repeating ratios.
        kernels: &'a Phases,
        taps: u16,
        count: u8,
    },
}
/// Forced during mixer construction, never from the audio callback.
pub static SHARED: std::sync::LazyLock<Sinc> = std::sync::LazyLock::new(Sinc::new);
pub struct Sinc {
    pub kernels: Box<[[f32; TAPS]]>,
    pub wide: Prototype,
}
impl Default for Sinc {
    fn default() -> Self {
        Self::new()
    }
}
impl Sinc {
    /// Bank zero is full bandwidth. Never blend it into a reduction,
    /// even when input and output rates differ by just one Hz.
    #[inline]
    pub fn cutoff_level(step: f64) -> f64 {
        if step > 1. {
            (1. + CUTOFF_STEPS as f64 * (1. - step.recip())).min((BANKS - 1) as f64)
        } else {
            0.
        }
    }

    pub fn new() -> Self {
        let kernels = (0..BANKS * (PHASES + 1))
            .map(|index| {
                let bank = index / (PHASES + 1);
                // A sinc's cutoff is its half-amplitude point, not the
                // stopband. Leave 3.1 Blackman bins before output Nyquist
                // even in the first downsampling bank (reciprocal rate 1).
                let cutoff = if bank == 0 {
                    1.
                } else {
                    1. - (bank - 1) as f64 / CUTOFF_STEPS as f64 - 6.2 / TAPS as f64
                };
                let phase = (index % (PHASES + 1)) as f64 / PHASES as f64;
                let taps: [f32; TAPS] = std::array::from_fn(|i| {
                    let x = PI * (i as f64 - LEFT as f64 - phase);
                    let angle = x / (TAPS / 2) as f64;
                    let window = 0.42 + 0.5 * angle.cos() + 0.08 * (2. * angle).cos();
                    if x == 0. {
                        cutoff as f32
                    } else {
                        (window * (x * cutoff).sin() / x) as f32
                    }
                });
                let sum = taps.iter().sum::<f32>();
                taps.map(|x| x / sum)
            })
            .collect();
        Self {
            kernels,
            wide: Prototype::new(WIDE_RADIUS, 0.89, RESOLUTION),
        }
    }
    /// Right-hand support for arbitrary fractional phase, even at unity rate.
    pub fn lookahead(&self, step: f64) -> usize {
        if step > 1.5 {
            self.wide.taps(step) / 2
        } else {
            TAPS / 2
        }
    }
    /// For constant pitch, resolve the low-pass cutoff once per block.
    /// The caller supplies one phase table of scratch, reused across all output frames.
    pub fn prepare<'a>(&'a self, step: f64, scratch: &'a mut Phases) -> Prepared<'a> {
        if step > 1.5 {
            // A dyadic ratio visits only a handful of exact phases. Fit
            // those kernels in the same stack budget as the short filter.
            // The transition band still needs both filter families.
            let taps = self.wide.taps(step);
            let count = if step >= 1.75 {
                [1, 2, 4, 8, 16]
                    .into_iter()
                    .find(|&n| n * taps <= MAX_TAPS && (step * n as f64).fract() == 0.)
                    .unwrap_or_default()
            } else {
                0
            };
            let kernels = &mut scratch.as_flattened_mut()[..count * taps];
            for (i, kernel) in kernels.chunks_exact_mut(taps).enumerate() {
                self.wide.fill(kernel, step, i as f64 / count as f64);
            }
            const { assert!(MAX_TAPS <= u16::MAX as usize) };
            return Prepared::Wide {
                sinc: self,
                step,
                kernels: scratch,
                taps: taps as u16,
                count: count as u8,
            };
        }
        let level = Self::cutoff_level(step);
        let tables = self.kernels.as_chunks::<{ PHASES + 1 }>().0;
        let base = &tables[level as usize];
        if step == 1. {
            return Prepared::Unity(base);
        }
        let mix = level.fract() as f32;
        if mix == 0. {
            return Prepared::Fast(base);
        }
        let next = &tables[level as usize + 1];
        for ((k, a), b) in scratch
            .as_flattened_mut()
            .iter_mut()
            .zip(base.as_flattened())
            .zip(next.as_flattened())
        {
            *k = a + (b - a) * mix;
        }
        Prepared::Fast(scratch)
    }
    /// `pos` must be inside the source clip.
    #[inline]
    pub fn sample_prepared(
        prepared: Prepared<'_>,
        frames: &[Frame],
        pos: f64,
        wrap: bool,
    ) -> Frame {
        if !(0.0..frames.len() as f64).contains(&pos) {
            return [0.; 2];
        }
        let phases = match prepared {
            Prepared::Unity(_) if pos.fract() == 0. => return frames[pos as usize],
            Prepared::Unity(phases) | Prepared::Fast(phases) => phases,
            Prepared::Wide {
                sinc,
                step,
                kernels,
                taps,
                count,
            } => {
                if count != 0 {
                    let index = pos.fract() * f64::from(count);
                    // A fractional seek can move the entire cycle off-grid.
                    // Never quantize such a delay to the cached phases.
                    if index.fract() == 0. {
                        let taps = usize::from(taps);
                        let start = index as usize * taps;
                        return Self::apply_large(
                            &kernels.as_flattened()[start..start + taps],
                            frames,
                            pos as usize,
                            wrap,
                        );
                    }
                }
                return sinc.sample(frames, pos, step, wrap);
            }
        };
        let phase = pos.fract() * PHASES as f64;
        let i = phase as usize;
        let t = phase.fract() as f32;
        let center = pos as usize;
        #[cfg(all(
            feature = "simd",
            any(
                all(target_arch = "aarch64", target_feature = "neon"),
                all(target_arch = "x86_64", target_feature = "sse2")
            )
        ))]
        if center >= LEFT
            && let Some(window) = frames[center - LEFT..].first_chunk::<TAPS>()
        {
            return crate::simd::native::phase_dot(window, &phases[i], &phases[i + 1], t);
        }
        let kernel = Self::interpolate(&phases[i], &phases[i + 1], t);
        Self::apply(&kernel, frames, center, wrap)
    }
    #[inline(always)]
    pub fn interpolate(a: &Kernel, b: &Kernel, t: f32) -> Kernel {
        std::array::from_fn(|i| a[i] + t * (b[i] - a[i]))
    }
    pub fn sample(&self, frames: &[Frame], pos: f64, step: f64, wrap: bool) -> Frame {
        if frames.is_empty() || !(0.0..frames.len() as f64).contains(&pos) {
            return [0.; 2];
        }
        if step == 1. && pos.fract() == 0. {
            return frames[pos as usize];
        }
        if step >= 1.75 {
            return self.wide.sample(frames, pos, step, wrap);
        }
        // Interpolate adjacent phases *and* cutoffs so a moving source
        // never snaps between fractional delays or low-pass responses.
        let center = pos as usize;
        let phase = (pos - center as f64) * PHASES as f64;
        let level = Self::cutoff_level(step);
        let base = level as usize * (PHASES + 1) + phase as usize;
        let t = phase.fract() as f32;
        // Match prepare()'s order of operations even when a short callback
        // or a pitch transition uses the dynamic path.
        let blend = level.fract() as f32;
        let kernel = if blend > 0. {
            let next = base + PHASES + 1;
            let a = Self::interpolate(&self.kernels[base], &self.kernels[next], blend);
            let b = Self::interpolate(&self.kernels[base + 1], &self.kernels[next + 1], blend);
            Self::interpolate(&a, &b, t)
        } else {
            Self::interpolate(&self.kernels[base], &self.kernels[base + 1], t)
        };
        let fast = Self::apply(&kernel, frames, center, wrap);
        if step <= 1.5 {
            return fast;
        }
        // Crossfade the filter families for continuous pitch and Doppler sweeps.
        let wide = self.wide.sample(frames, pos, step, wrap);
        std::array::from_fn(|i| fast[i] + (wide[i] - fast[i]) * ((step - 1.5) * 4.) as f32)
    }
    #[inline]
    pub fn apply(kernel: &[f32], frames: &[Frame], center: usize, wrap: bool) -> Frame {
        let left = kernel.len() / 2 - 1;
        if center >= left
            && let Some(window) = frames.get(center - left..center - left + kernel.len())
        {
            return crate::simd::dot(window, kernel);
        }
        Self::edge(kernel, frames, center, wrap)
    }
    /// Use wider arithmetic only for prepared long integer decimation kernels.
    #[inline]
    pub fn apply_large(kernel: &[f32], frames: &[Frame], center: usize, wrap: bool) -> Frame {
        let left = kernel.len() / 2 - 1;
        if center >= left
            && let Some(window) = frames.get(center - left..center - left + kernel.len())
        {
            return crate::simd::dot_large(window, kernel);
        }
        Self::edge(kernel, frames, center, wrap)
    }
    #[cold]
    pub fn edge(kernel: &[f32], frames: &[Frame], center: usize, wrap: bool) -> Frame {
        if frames.is_empty() {
            return [0.; 2];
        }
        let left = kernel.len() / 2 - 1;
        if !wrap {
            // Outside the asset is silence. Clip both slices before the dot.
            return crate::simd::dot(
                &frames[center.saturating_sub(left)..],
                &kernel[left.saturating_sub(center)..],
            );
        }
        // Split into contiguous runs even when the loop is shorter than the
        // filter. One modulo per output, not one per tap.
        let mut offset =
            (center as isize - left as isize).rem_euclid(frames.len() as isize) as usize;
        let mut out = [0.; 2];
        let mut rest = kernel;
        while !rest.is_empty() {
            let (part, next) = rest.split_at(rest.len().min(frames.len() - offset));
            let sum = crate::simd::dot(&frames[offset..], part);
            out[0] += sum[0];
            out[1] += sum[1];
            rest = next;
            offset = 0;
        }
        out
    }
}

impl Sinc {
    /// Apply a filter kernel directly to a mono `f32` slice without stereo expansion.
    #[inline]
    pub fn apply_mono(kernel: &[f32], samples: &[f32], center: usize, wrap: bool) -> f32 {
        if samples.is_empty() {
            return 0.;
        }
        let left = kernel.len() / 2 - 1;
        if center >= left
            && let Some(window) = samples.get(center - left..center - left + kernel.len())
        {
            return dot_f32(window, kernel);
        }
        if !wrap {
            return dot_f32(
                &samples[center.saturating_sub(left)..],
                &kernel[left.saturating_sub(center)..],
            );
        }
        let mut offset =
            (center as isize - left as isize).rem_euclid(samples.len() as isize) as usize;
        let mut out = 0.0_f32;
        let mut rest = kernel;
        while !rest.is_empty() {
            let (part, next) = rest.split_at(rest.len().min(samples.len() - offset));
            out += dot_f32(&samples[offset..], part);
            rest = next;
            offset = 0;
        }
        out
    }

    /// Sample a compact mono slice at fractional `pos` with band-limited sinc interpolation.
    #[inline]
    pub fn sample_mono(&self, samples: &[f32], pos: f64, step: f64, wrap: bool) -> f32 {
        if samples.is_empty()
            || !pos.is_finite()
            || !step.is_finite()
            || !(0.0..samples.len() as f64).contains(&pos)
        {
            return 0.;
        }
        let center = pos.floor() as usize;
        if step >= 1.75 {
            let mut kernel = [0.0f32; 256];
            let taps = self.wide.taps(step).min(kernel.len());
            let k = &mut kernel[..taps];
            self.wide.fill(k, step, pos - center as f64);
            return Self::apply_mono(k, samples, center, wrap);
        }
        let phase = (pos - center as f64) * PHASES as f64;
        let level = Self::cutoff_level(step);
        let base = level as usize * (PHASES + 1) + phase as usize;
        let t = phase.fract() as f32;
        let blend = level.fract() as f32;
        let kernel = if blend > 0. {
            let next = base + PHASES + 1;
            let a = Self::interpolate(&self.kernels[base], &self.kernels[next], blend);
            let b = Self::interpolate(&self.kernels[base + 1], &self.kernels[next + 1], blend);
            Self::interpolate(&a, &b, t)
        } else {
            Self::interpolate(&self.kernels[base], &self.kernels[base + 1], t)
        };
        Self::apply_mono(&kernel, samples, center, wrap)
    }
}

/// SIMD 4-wide dot product over two `f32` slices (NEON / SSE2 / scalar).
#[inline(always)]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut sum;
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n` stays in bounds for both slices.
        unsafe {
            let mut acc = vdupq_n_f32(0.0);
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            while i + 4 <= n {
                acc = vfmaq_f32(acc, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
                i += 4;
            }
            sum = vaddvq_f32(acc);
        }
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is enabled; `i + 4 <= n` stays in bounds for both slices.
        unsafe {
            let mut acc = _mm_setzero_ps();
            let pa = a.as_ptr();
            let pb = b.as_ptr();
            while i + 4 <= n {
                acc = _mm_add_ps(
                    acc,
                    _mm_mul_ps(_mm_loadu_ps(pa.add(i)), _mm_loadu_ps(pb.add(i))),
                );
                i += 4;
            }
            let mut lanes = [0.0f32; 4];
            _mm_storeu_ps(lanes.as_mut_ptr(), acc);
            sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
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
        sum = 0.0_f32;
    }
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}
