//! Polyphase Blackman-windowed sinc. Each phase has unit DC gain. Cutoff
//! banks suppress aliases when pitching up; no transcendental work per tap.
use crate::Frame;
use std::f64::consts::PI;
pub const TAPS: usize = 24;
pub const PHASES: usize = 64;
pub const BANKS: usize = 16;
pub const LEFT: usize = TAPS / 2 - 1;
pub type Kernel = [f32; TAPS];
pub type Phases = [Kernel; PHASES + 1];
/// Forced during mixer construction, never from the audio callback.
pub static SHARED: std::sync::LazyLock<Sinc> = std::sync::LazyLock::new(Sinc::new);
pub struct Sinc {
    pub kernels: Box<[[f32; TAPS]]>,
}
impl Default for Sinc {
    fn default() -> Self {
        Self::new()
    }
}
impl Sinc {
    pub fn new() -> Self {
        let kernels = (0..BANKS * (PHASES + 1))
            .map(|index| {
                let cutoff = (BANKS - index / (PHASES + 1)) as f64 / BANKS as f64;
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
        Self { kernels }
    }
    /// For constant pitch, resolve the low-pass cutoff once per block.
    /// The caller supplies 6 KiB of scratch, reused across all output frames.
    pub fn prepare<'a>(&'a self, step: f64, scratch: &'a mut Phases) -> &'a Phases {
        let level = (BANKS as f64 * (1. - 1. / step.max(1.))).min((BANKS - 1) as f64);
        let tables = self.kernels.as_chunks::<{ PHASES + 1 }>().0;
        let base = &tables[level as usize];
        let mix = level.fract() as f32;
        if mix == 0. {
            return base;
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
        scratch
    }
    /// `pos` must be inside the source clip.
    #[inline]
    pub fn sample_prepared(phases: &Phases, frames: &[Frame], pos: f64, wrap: bool) -> Frame {
        let phase = pos.fract() * PHASES as f64;
        let i = phase as usize;
        let kernel = Self::interpolate(&phases[i], &phases[i + 1], phase.fract() as f32);
        Self::apply(&kernel, frames, pos as usize, wrap)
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
        // Interpolate adjacent phases *and* cutoffs so a moving source
        // never snaps between fractional delays or low-pass responses.
        let center = pos as usize;
        let phase = (pos - center as f64) * PHASES as f64;
        let level = (BANKS as f64 * (1. - 1. / step.max(1.))).min((BANKS - 1) as f64);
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
        Self::apply(&kernel, frames, center, wrap)
    }
    #[inline]
    pub fn apply(kernel: &Kernel, frames: &[Frame], center: usize, wrap: bool) -> Frame {
        if center >= LEFT
            && let Some(window) = frames.get(center - LEFT..center - LEFT + TAPS)
        {
            return crate::simd::dot(window, kernel);
        }
        Self::edge(kernel, frames, center, wrap)
    }
    #[cold]
    pub fn edge(kernel: &Kernel, frames: &[Frame], center: usize, wrap: bool) -> Frame {
        let mut out = [0.; 2];
        for (i, &k) in kernel.iter().enumerate() {
            let p = (center + i) as isize - LEFT as isize;
            let j = if wrap {
                p.rem_euclid(frames.len() as isize)
            } else {
                p
            };
            if let Some(frame) = frames.get(j as usize) {
                out[0] += k * frame[0];
                out[1] += k * frame[1];
            }
        }
        out
    }
}
