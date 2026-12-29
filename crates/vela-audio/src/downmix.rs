//! A stereo clip with an emitter sounds from one point: its channels become one. Ramp the change
//! along with the gain, so that a voice can get or lose its emitter while it plays.
use crate::{Frame, Ramps, Voice};

impl Voice {
    /// The channels of this clip sound from the one point where its emitter is.
    #[inline]
    pub fn joins_channels(&self) -> bool {
        #[cfg(feature = "spatial")]
        return self.emitter.is_some() && self.clip.mono.is_none();
        #[cfg(not(feature = "spatial"))]
        false
    }
}

impl Ramps {
    /// Share of the single channel in this frame: 0 for stereo, 1 for a point.
    #[inline]
    pub fn mono_share(&self) -> f32 {
        let target = f32::from(u8::from(self.mono));
        if self.gain_left == 0 || self.mono_from == target {
            return target;
        }
        target + (self.mono_from - target) * (self.gain_left as f32 / Self::FRAMES as f32)
    }

    /// [`Ramps::retarget`] for a voice whose channels may also join or part.
    #[inline]
    pub fn retarget_mono(&mut self, last: (Frame, f64), gain: Frame, next: f64, mono: bool) {
        if gain != last.0 || mono != self.mono {
            self.mono_from = self.mono_share();
            self.gain_from = self.gain(last.0);
            self.gain_left = Self::FRAMES;
            self.mono = mono;
        }
        self.retarget((gain, last.1), gain, next);
    }

    /// Mix the channels of a stereo frame with the `point` they join in.
    #[inline]
    pub fn downmix(&self, stereo: Frame, point: f32) -> Frame {
        let share = self.mono_share();
        if share == 0. {
            stereo
        } else if share == 1. {
            [point; 2]
        } else {
            stereo.map(|s| s + (point - s) * share)
        }
    }
}
