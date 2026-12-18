//! Direct-path wall loss. The spatial gain is the low-frequency transmission;
//! a smoothed one-pole filter rolls off highs before panning or convolution.
use crate::Ramps;

#[derive(Default)]
pub struct Obstruction {
    pub rate: u32,
    pub transmission: f32,
    pub pole: f32,
    pub target: f32,
    pub step: f32,
    pub left: u32,
    pub memory: f32,
    pub tail: u32,
}
impl Obstruction {
    #[inline]
    pub fn active(&self) -> bool {
        self.left != 0 || self.pole != 0.
    }

    /// A clear path is an exact bypass. Retarget from the current coefficient
    /// rather than the last endpoint, including on a mid-ramp device change.
    pub fn aim(&mut self, rate: u32, transmission: f32, first: bool) {
        if !transmission.is_finite() || rate == 0 {
            return;
        }
        let t = transmission.clamp(0., 1.);
        if self.rate == rate && self.transmission == t {
            return;
        }
        self.rate = rate;
        self.transmission = t;
        let target = if t == 1. {
            0.
        } else {
            let hz = 600. + 14000. * t * t;
            let pole = (-std::f32::consts::TAU * hz / rate as f32).exp() * (1. - t.powi(4));
            if pole < 1e-5 { 0. } else { pole.min(0.9999) }
        };
        self.target = target;
        if first || target == self.pole {
            self.pole = target;
            self.left = 0;
        } else {
            self.step = (target - self.pole) / Ramps::FRAMES as f32;
            self.left = Ramps::FRAMES;
        }
    }

    pub fn skip(&mut self, frames: usize) {
        let n = frames.min(self.left as usize) as u32;
        self.left -= n;
        self.pole = if self.left == 0 {
            self.target
        } else {
            self.pole + self.step * n as f32
        };
        self.memory = 0.;
        self.tail = 0;
    }

    #[inline]
    pub fn process(&mut self, input: f32, active: bool) -> f32 {
        if self.left != 0 {
            self.left -= 1;
            self.pole = if self.left == 0 {
                self.target
            } else {
                self.pole + self.step
            };
        }
        let input = if input.is_finite() && active {
            input
        } else {
            0.
        };
        let y = input * (1. - self.pole) + self.memory * self.pole;
        self.memory = if y.is_normal() { y } else { 0. };
        // At the slowest 600 Hz pole, 5 ms gives >160 dB of decay.
        // A hard bound also guarantees slot reclamation after pathological PCM.
        self.tail = if self.pole == 0. || self.memory == 0. {
            0
        } else if active {
            self.rate.div_ceil(200)
        } else {
            self.tail.saturating_sub(1)
        };
        let sample = self.memory;
        if self.tail == 0 {
            self.memory = 0.;
        }
        sample
    }
}
