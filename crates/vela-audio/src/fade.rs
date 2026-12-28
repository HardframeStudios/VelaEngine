//! A stop envelope is independent of pitch, gain ramps and voice virtualization.
use crate::{Bus, Frame, MixParams, Voice};

impl Voice {
    pub fn clear_fade(&mut self) {
        self.fade_out_left = 0;
        self.fade_out_total = 0;
        self.fade_out_start = 1.;
    }

    /// Stop now and drop any fade. The owner may recycle the slot.
    pub fn finish(&mut self) {
        self.clear_fade();
        self.playing = false;
    }

    /// Start or shorten a linear fade over `frames` output samples. A second stop
    /// keeps the gain of the next sample, not a rounded number of elapsed frames.
    pub fn begin_fade_out(&mut self, frames: u32) {
        if frames == 0 {
            self.finish();
        } else if self.fade_out_left == 0 || frames < self.fade_out_left {
            self.fade_out_start = self.fade_gain();
            self.fade_out_total = frames;
            self.fade_out_left = frames;
        }
    }

    /// Gain of the next sample in a stop fade, 1 without one.
    #[inline]
    pub fn fade_gain(&self) -> f32 {
        if self.fade_out_left == 0 {
            1.
        } else {
            (f64::from(self.fade_out_left) * self.fade_step()) as f32
        }
    }

    /// Round only the final sample gain to f32, including on the first sample after a cut.
    pub fn fade_step(&self) -> f64 {
        f64::from(self.fade_out_start) / f64::from(self.fade_out_total.max(1))
    }

    /// Consume the part of an active fade rendered or skipped in this block.
    #[inline]
    pub fn advance_fade(&mut self, frames: u32) {
        if self.fade_out_left == 0 {
            return;
        }
        self.fade_out_left = self.fade_out_left.saturating_sub(frames);
        if self.fade_out_left == 0 || !self.playing {
            self.finish();
        }
    }

    /// Keep the scratch block out of the ordinary mixer path. Never run the resampler,
    /// ramps or effects beyond the frame on which the voice stops.
    #[inline(never)]
    pub fn mix_fading(&mut self, output: &mut [Frame], bus: &Bus, params: MixParams) {
        let mut scratch = [[0.; 2]; 256];
        let len = output.len().min(self.fade_out_left as usize);
        let step = self.fade_step();
        for dst in output[..len].chunks_mut(scratch.len()) {
            let sub = &mut scratch[..dst.len()];
            sub.fill([0.; 2]);
            self.mix_prepared_raw(sub, bus, params);
            for (i, (frame, sample)) in dst.iter_mut().zip(sub).enumerate() {
                let gain = (f64::from(self.fade_out_left - i as u32) * step) as f32;
                frame[0] += sample[0] * gain;
                frame[1] += sample[1] * gain;
            }
            self.advance_fade(dst.len() as u32);
            if !self.playing {
                break;
            }
        }
    }
}
