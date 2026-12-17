//! Polyphase Blackman-windowed sinc. Each phase has unit DC gain. Cutoff
//! banks suppress aliases when pitching up; no transcendental work per tap.
use crate::Frame;
use std::f64::consts::PI;
pub const TAPS: usize = 24;
pub const PHASES: usize = 64;
pub const BANKS: usize = 16;
pub const LEFT: usize = TAPS / 2 - 1;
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
        let interpolate = |index: usize| -> [f32; TAPS] {
            let a = &self.kernels[index];
            let b = &self.kernels[index + 1];
            std::array::from_fn(|i| a[i] + t * (b[i] - a[i]))
        };
        let mut kernel = interpolate(base);
        let blend = level.fract() as f32;
        if blend > 0. {
            let next = interpolate(base + PHASES + 1);
            for (k, b) in kernel.iter_mut().zip(next) {
                *k += blend * (b - *k);
            }
        }
        let mut out = [0.; 2];
        if center >= LEFT
            && let Some(window) = frames.get(center - LEFT..center - LEFT + TAPS)
        {
            return crate::simd::dot(window, &kernel);
        } else {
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
        }
        out
    }
}
