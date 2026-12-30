//! Changes of gain and pitch without a step.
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
        let n = dst.len().min(src.len()).min(self.gain_left as usize);
        for (d, &s) in dst[..n].iter_mut().zip(src) {
            self.gain_left -= 1;
            let frame = if spatial { [s[0].midpoint(s[1]); 2] } else { s };
            simd::add_frame(d, frame, self.gain(target));
        }
        if spatial {
            simd::add_mono(&mut dst[n..], &src[n..], target);
        } else {
            simd::add(&mut dst[n..], &src[n..], target);
        }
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
