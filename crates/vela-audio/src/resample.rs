//! Polyphase Blackman-windowed sinc. Each phase has unit DC gain. Cutoff
//! banks suppress aliases when pitching up; no transcendental work per tap.
use crate::Frame;
use std::f64::consts::PI;
pub const TAPS: usize = 24;
pub const PHASES: usize = 128;
pub const BANKS: usize = 16;
pub const LEFT: usize = TAPS / 2 - 1;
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
        let kernels = (0..BANKS * PHASES)
            .map(|index| {
                let cutoff = (BANKS - index / PHASES) as f64 / BANKS as f64;
                let phase = (index % PHASES) as f64 / PHASES as f64;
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
        let index = (pos * PHASES as f64).round() as usize;
        let bank = BANKS - (BANKS as f64 / step.max(1.)).floor().max(1.) as usize;
        let kernel = &self.kernels[bank * PHASES + index % PHASES];
        let center = index / PHASES;
        let mut out = [0.; 2];
        if center >= LEFT
            && let Some(window) = frames.get(center - LEFT..center - LEFT + TAPS)
        {
            for (&k, frame) in kernel.iter().zip(window) {
                out[0] += k * frame[0];
                out[1] += k * frame[1];
            }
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
