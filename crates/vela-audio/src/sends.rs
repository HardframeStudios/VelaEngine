//! The part of a voice that goes to the dry output and to the reverb.
use crate::{Bus, Frame, MixParams, Voice, simd};

/// Dry / auxiliary reverb send gains for a voice or submix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SendGain {
    pub dry: f32,
    pub reverb: f32,
}
impl Default for SendGain {
    fn default() -> Self {
        Self {
            dry: 1.,
            reverb: 0.,
        }
    }
}
impl SendGain {
    pub const fn new(dry: f32, reverb: f32) -> Self {
        Self { dry, reverb }
    }

    /// `[dry, reverb]`, silent where a gain is not finite.
    #[inline]
    pub fn finite(self) -> [f32; 2] {
        [self.dry, self.reverb].map(|gain| if gain.is_finite() { gain } else { 0. })
    }
}

impl Voice {
    /// `[dry, reverb]` of the next block. A change goes on from the gains of the last one.
    #[inline]
    pub fn turn_send(&mut self) -> [f32; 2] {
        let gains = self.send.finite();
        if self.sent != Some(gains) {
            self.change_send(gains);
        }
        gains
    }

    /// Start the ramp from the gains of the last block, if there was one.
    #[inline(never)]
    pub fn change_send(&mut self, gains: [f32; 2]) {
        if let Some(last) = self.sent.replace(gains) {
            self.send_ramp.retarget((last, 0.), gains, 0.);
        }
    }

    /// Largest send gain between now and the end of a change.
    #[inline]
    pub fn send_peak(&self, gains: [f32; 2]) -> f32 {
        let peak = gains[0].abs().max(gains[1].abs());
        if self.send_ramp.gain_left == 0 {
            return peak;
        }
        let [dry, reverb] = self.send_ramp.gain(gains);
        peak.max(dry.abs()).max(reverb.abs())
    }

    /// Add a rendered block to both outputs, of its length, by the gains of `turn_send`.
    #[inline]
    pub fn add_sends(
        &mut self,
        dry: &mut [Frame],
        reverb: &mut [Frame],
        block: &[Frame],
        gains: [f32; 2],
    ) {
        let ramp = if self.send_ramp.gain_left == 0 {
            0
        } else {
            self.ramp_sends(dry, reverb, block, gains)
        };
        if gains[0] != 0. {
            simd::add(&mut dry[ramp..], &block[ramp..], [gains[0]; 2]);
        }
        if gains[1] != 0. {
            simd::add(&mut reverb[ramp..], &block[ramp..], [gains[1]; 2]);
        }
    }

    /// The part of a block in which the gains still change. Returns its frames.
    #[inline(never)]
    pub fn ramp_sends(
        &mut self,
        dry: &mut [Frame],
        reverb: &mut [Frame],
        block: &[Frame],
        gains: [f32; 2],
    ) -> usize {
        let ramp = block.len().min(self.send_ramp.gain_left as usize);
        for ((d, r), &frame) in dry.iter_mut().zip(reverb).zip(&block[..ramp]) {
            self.send_ramp.gain_left -= 1;
            let [to_dry, to_reverb] = self.send_ramp.gain(gains);
            simd::add_frame(d, frame, [to_dry; 2]);
            simd::add_frame(r, frame, [to_reverb; 2]);
        }
        ramp
    }

    /// Render a prepared voice into equally long `dry` and `reverb` outputs, by way of `scratch`.
    #[inline]
    pub fn mix_sends(
        &mut self,
        dry: &mut [Frame],
        reverb: &mut [Frame],
        bus: &Bus,
        params: MixParams,
        scratch: &mut [Frame; 256],
    ) {
        let gains = self.send.finite();
        if gains == [1., 0.] && self.send_ramp.gain_left == 0 {
            if !dry.is_empty() {
                self.mix_prepared(dry, bus, params);
            }
            return;
        }
        for (dry, reverb) in dry
            .chunks_mut(scratch.len())
            .zip(reverb.chunks_mut(scratch.len()))
        {
            if !self.playing {
                break;
            }
            let block = &mut scratch[..dry.len()];
            block.fill([0.; 2]);
            self.mix_prepared(block, bus, params);
            self.add_sends(dry, reverb, block, gains);
        }
    }
}
