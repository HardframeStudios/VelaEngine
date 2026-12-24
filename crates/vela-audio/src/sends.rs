//! Dry and reverb buses: how much of a voice goes where, and the render path that splits them.
use crate::{Frame, Mixer, simd};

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
    /// Gain of the louder route, zero when neither is heard. An invalid gain mutes its own
    /// route only, exactly as in the mix.
    #[inline]
    pub fn level(&self) -> f32 {
        let route = |gain: f32| if gain.is_finite() { gain.abs() } else { 0. };
        route(self.dry).max(route(self.reverb))
    }
}

/// Where a block goes, and so what makes a voice audible.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Routing {
    /// Everything into one buffer. Send gains play no part.
    #[default]
    Output,
    /// Dry and reverb buses, each voice by its [`SendGain`].
    Sends,
}

impl Mixer {
    /// Render voices into separate `dry` and `reverb_send` buses according to each voice's
    /// [`SendGain`] with zero heap allocations, allowing dry close-mic SFX/UI to bypass reverb.
    /// Respects the voice budget. Overwrites both buffers; past the shorter one is silence.
    pub fn render_with_sends(&mut self, dry: &mut [Frame], reverb_send: &mut [Frame]) {
        dry.fill([0.; 2]);
        reverb_send.fill([0.; 2]);
        let len = dry.len().min(reverb_send.len());
        if self.bus.rate == 0 || len == 0 {
            return;
        }
        let (dry, wet) = (&mut dry[..len], &mut reverb_send[..len]);
        let mut scratch = [[0.0f32; 2]; 256];
        self.each_voice(len, Routing::Sends, |voice, bus, params| {
            let send = voice.send;
            // One bus at unity needs no copy.
            if send == SendGain::new(1., 0.) {
                return voice.mix_prepared(dry, bus, params);
            }
            if send == SendGain::new(0., 1.) {
                return voice.mix_prepared(wet, bus, params);
            }
            for (dry, wet) in dry
                .chunks_mut(scratch.len())
                .zip(wet.chunks_mut(scratch.len()))
            {
                if !voice.playing {
                    break;
                }
                let block = &mut scratch[..dry.len()];
                block.fill([0.; 2]);
                voice.mix_prepared(block, bus, params);
                simd::add(dry, block, [send.dry; 2]);
                simd::add(wet, block, [send.reverb; 2]);
            }
        });
        #[cfg(feature = "stream")]
        for music in &mut self.music {
            let gain = self.bus.gain;
            #[cfg(feature = "voices")]
            let gain = gain * self.bus.gains[crate::AudioBus::Music as usize];
            music.mix(dry, gain);
        }
    }
}
