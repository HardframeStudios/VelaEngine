//! Stereo f32 renderer. Prepare clips, voices, music queues and optional HRIRs on
//! the control thread. `Mixer::render` only touches resident memory; even finished
//! voices stay in their slots until the owner recycles them. Units: metres, seconds, Hz.
//!
//! ```
//! use vela_audio::{Mixer, Clip, Voice};
//! let mut mix = Mixer::new(48000, 8);
//! mix.voices.push(Voice::new(Clip::mono(48000, &[0.25, 0.1, 0.0])));
//! let mut out = [[0.; 2]; 256];
//! mix.render(&mut out);
//! assert_eq!(out[0], [0.25; 2]);
//! ```
use std::sync::Arc;
#[cfg(feature = "archive")]
pub mod archive;
#[cfg(any(
    feature = "vorbis",
    feature = "flac",
    feature = "opus",
    feature = "wav"
))]
pub mod decode;
pub mod downmix;
#[cfg(feature = "efx")]
pub mod efx;
pub mod fade;
#[cfg(feature = "hrtf")]
pub mod hrtf;
#[cfg(feature = "occlusion")]
pub mod occlusion;
#[cfg(feature = "output")]
pub mod output;
#[cfg(feature = "archive-qoa")]
pub mod qoa;
pub mod resample;
#[cfg(feature = "reverb")]
pub mod reverb;
#[cfg(feature = "room")]
pub mod room;
pub mod sends;
pub mod simd;
#[cfg(feature = "spatial")]
pub mod spatial;
#[cfg(feature = "stream")]
pub mod stream;
#[cfg(feature = "voices")]
pub mod voices;
pub use sends::*;
#[cfg(feature = "voices")]
pub use voices::*;

pub type Frame = [f32; 2];

#[derive(Clone, Debug)]
pub struct Clip {
    pub rate: u32,
    pub frames: Arc<[Frame]>,
    /// Optional compact mono storage (`50%` RAM vs stereo `frames`). When `Some`, `frames` is
    /// empty and [`Voice`] / [`Clip::resampled`] operate directly on `mono`.
    pub mono: Option<Arc<[f32]>>,
}
impl Clip {
    pub fn new(rate: u32, frames: impl Into<Arc<[Frame]>>) -> Self {
        Self {
            rate,
            frames: frames.into(),
            mono: None,
        }
    }
    pub fn mono(rate: u32, samples: &[f32]) -> Self {
        Self {
            rate,
            frames: samples.iter().map(|&s| [s; 2]).collect(),
            mono: None,
        }
    }
    /// Store mono samples without stereo expansion (`50%` less RAM for spatialized 3D SFX).
    pub fn mono_compact(rate: u32, samples: impl Into<Arc<[f32]>>) -> Self {
        Self {
            rate,
            frames: Arc::from([]),
            mono: Some(samples.into()),
        }
    }
    /// Total frame count regardless of compact mono or interleaved stereo storage.
    #[inline]
    pub fn frame_count(&self) -> usize {
        self.mono.as_ref().map_or(self.frames.len(), |m| m.len())
    }
    /// True when stored in compact 1-channel mono layout (`50%` RAM).
    #[inline]
    pub fn is_compact_mono(&self) -> bool {
        self.mono.is_some()
    }
    /// Stored channel count (`1` for compact mono, `2` for stereo frames).
    #[inline]
    pub fn channels(&self) -> u8 {
        if self.mono.is_some() { 1 } else { 2 }
    }
}

/// Independent linear ramps in output frames. A new target starts from the
/// last rendered value, even if the previous ramp was interrupted.
#[derive(Default)]
pub struct Ramps {
    pub gain_from: Frame,
    pub step_from: f64,
    pub gain_left: u32,
    pub step_left: u32,
    /// Whether the channels go to one, and their share when the gain ramp began.
    pub mono: bool,
    pub mono_from: f32,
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
            let frame = self.downmix(s, s[0].midpoint(s[1]));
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

#[derive(Clone, Copy)]
pub struct MixParams {
    pub target: Frame,
    pub ticks: f64,
    /// Only the ramp down of a voice that is paused, see [`Voice::pause`].
    pub paused: bool,
    #[cfg(feature = "hrtf")]
    pub direction: Option<glam::Vec3>,
}
pub struct Voice {
    pub clip: Clip,
    #[cfg(feature = "voices")]
    pub route: AudioBus,
    #[cfg(feature = "voices")]
    pub priority: u8,
    /// Monotonic onset sequence assigned when the voice starts playing.
    #[cfg(feature = "voices")]
    pub onset: u64,
    #[cfg(all(feature = "voices", feature = "spatial"))]
    pub transmission: f32,
    #[cfg(feature = "occlusion")]
    pub obstruction: occlusion::Obstruction,
    pub cursor: f64,
    /// Source position in units of 1 / bus.rate frames. At unity pitch,
    /// both the increment and loop period are exact integers.
    pub phase_ticks: f64,
    /// Last cursor published by the renderer, for detecting external seeks.
    pub rendered_cursor: f64,
    pub gain: f32,
    pub pitch: f32,
    pub send: SendGain,
    /// Remaining frames in an active click-free stop fade (`0` = no fade active).
    pub fade_out_left: u32,
    /// Duration and first gain of the current linear stop segment.
    pub fade_out_total: u32,
    pub fade_out_start: f32,
    pub looping: bool,
    pub playing: bool,
    /// Played in the last block, so that a pause has something to ramp down.
    pub sounding: bool,
    /// Last target gain and source frames per second (pitch and Doppler).
    pub previous: Option<(Frame, f64)>,
    pub ramps: Ramps,
    #[cfg(feature = "spatial")]
    pub emitter: Option<spatial::Emitter>,
    #[cfg(feature = "hrtf")]
    pub binaural: Option<hrtf::Binaural>,
}
impl Voice {
    pub fn new(clip: Clip) -> Self {
        Self {
            clip,
            #[cfg(feature = "voices")]
            route: AudioBus::Effects,
            #[cfg(feature = "voices")]
            priority: 0,
            #[cfg(feature = "voices")]
            onset: 0,
            #[cfg(all(feature = "voices", feature = "spatial"))]
            transmission: 1.,
            #[cfg(feature = "occlusion")]
            obstruction: Default::default(),
            cursor: 0.,
            phase_ticks: 0.,
            rendered_cursor: 0.,
            gain: 1.,
            pitch: 1.,
            send: SendGain::default(),
            fade_out_left: 0,
            fade_out_total: 0,
            fade_out_start: 1.,
            looping: false,
            playing: true,
            sounding: false,
            previous: None,
            ramps: Ramps::default(),
            #[cfg(feature = "spatial")]
            emitter: None,
            #[cfg(feature = "hrtf")]
            binaural: None,
        }
    }
    pub fn repeat(mut self) -> Self {
        self.looping = true;
        self
    }
    #[cfg(feature = "spatial")]
    pub fn at(mut self, position: glam::Vec3) -> Self {
        self.emitter = Some(spatial::Emitter {
            position,
            ..Default::default()
        });
        self
    }
    pub fn restart(&mut self) {
        self.seek(0.);
        self.clear_fade();
        self.playing = true;
    }

    /// Jump to a fractional source frame without changing the play/pause state.
    /// Unlike editing `cursor`, even a seek to the same frame clears FIR tails.
    pub fn seek(&mut self, frame: f64) {
        let len = self.clip.frame_count() as f64;
        self.cursor = if !frame.is_finite() || frame <= 0. || len == 0. {
            0.
        } else if self.looping {
            frame % len
        } else {
            frame.min(len)
        };
        self.rendered_cursor = self.cursor;
        self.phase_ticks = 0.;
        self.previous = None;
        self.ramps = Ramps::default();
        #[cfg(feature = "occlusion")]
        {
            self.obstruction = Default::default();
        }
        #[cfg(feature = "hrtf")]
        if let Some(filter) = &mut self.binaural {
            filter.reset();
        }
    }
    pub fn mix(&mut self, output: &mut [Frame], bus: &Bus) {
        if !output.is_empty()
            && let Some(params) = self.prepare(bus)
        {
            self.mix_prepared(output, bus, params);
        }
    }
    /// Resolve the controls for one block; `None` leaves the voice out of it.
    /// An invalid control (zero pitch, a non-finite gain or position) only pauses a voice:
    /// it keeps its slot and goes on once the control is valid again. A voice that is already
    /// stopping ends here instead, because nothing would advance its fade to the end.
    #[inline]
    pub fn prepare(&mut self, bus: &Bus) -> Option<MixParams> {
        if !(self.playing || self.sounding) || bus.rate == 0 {
            return None;
        }
        if !self.playing {
            return self.pause();
        }
        let params = self.resolve(bus);
        if params.is_none() && self.fade_out_left > 0 {
            self.finish();
        }
        params
    }
    /// The controls alone, without the stop rule: render through [`Voice::prepare`].
    #[inline]
    pub fn resolve(&mut self, bus: &Bus) -> Option<MixParams> {
        let rate = f64::from(bus.rate);
        if self.clip.frame_count() == 0 || self.clip.rate == 0 {
            self.playing = false;
            return None;
        }
        let volume = self.gain * bus.gain;
        #[cfg(feature = "voices")]
        let volume = volume * bus.gains[self.route as usize];
        #[cfg(all(feature = "voices", feature = "spatial"))]
        let volume = volume * self.transmission;
        // Invalid controls pause only this voice. Never persist them in a
        // ramp, or a restored control would still poison the next block.
        if !volume.is_finite() {
            return None;
        }
        let ticks = f64::from(self.pitch) * f64::from(self.clip.rate);
        #[cfg(feature = "spatial")]
        let field = if let Some(emitter) = self.emitter {
            Some(bus.listener.try_field(emitter)?)
        } else {
            None
        };
        // Use speaker panning until the control thread prepares a compatible
        // bank. Do not retarget or reset the filter until all controls pass.
        #[cfg(feature = "hrtf")]
        let binaural = bus.hrtf_enabled
            && field.is_some()
            && self
                .binaural
                .as_ref()
                .is_some_and(|f| f.bank.rate == bus.rate && f.ready());
        #[cfg(feature = "spatial")]
        let (target, ticks) = field.map_or(([volume; 2], ticks), |source| {
            let gain = volume * source.attenuation;
            let pan = source.pan;
            #[cfg(feature = "hrtf")]
            let pan = if binaural { [1.; 2] } else { pan };
            (pan.map(|p| gain * p), ticks * f64::from(source.doppler))
        });
        #[cfg(not(feature = "spatial"))]
        let target = [volume; 2];
        let step = ticks / rate;
        if !target.into_iter().all(f32::is_finite)
            || !step.is_finite()
            || step <= 0.
            || !self.cursor.is_finite()
            || self.cursor < 0.
        {
            return None;
        }
        if self.cursor != self.rendered_cursor {
            self.seek(self.cursor);
        }
        #[cfg(feature = "occlusion")]
        if self.emitter.is_some() {
            self.obstruction
                .aim(bus.rate, self.transmission, self.previous.is_none());
        } else if self.obstruction.rate != 0 {
            self.obstruction = Default::default();
        }
        let mono = self.joins_channels();
        if let Some(previous) = self.previous.replace((target, ticks)) {
            self.ramps.retarget_mono(previous, target, ticks, mono);
        } else {
            self.ramps.mono = mono;
        }
        self.sounding = true;
        Some(MixParams {
            target,
            ticks,
            paused: false,
            #[cfg(feature = "hrtf")]
            direction: field.filter(|_| binaural).map(|f| f.direction),
        })
    }
    #[inline]
    pub fn mix_prepared(&mut self, output: &mut [Frame], bus: &Bus, params: MixParams) {
        let len = self.audible_len(output.len(), &params);
        let output = &mut output[..len];
        if self.fade_out_left == 0 {
            self.mix_prepared_raw(output, bus, params);
        } else {
            self.mix_fading(output, bus, params);
        }
    }

    #[inline]
    pub fn mix_prepared_raw(&mut self, output: &mut [Frame], bus: &Bus, params: MixParams) {
        if self.clip.mono.is_some() {
            self.mix_mono_prepared(output, bus, params);
            return;
        }
        let MixParams { target, ticks, .. } = params;
        let rate = f64::from(bus.rate);
        let step = ticks / rate;
        #[cfg(feature = "hrtf")]
        let binaural = params.direction.is_some()
            && self
                .binaural
                .as_ref()
                .is_some_and(|f| f.ready() && f.bank.rate == bus.rate);
        #[cfg(feature = "hrtf")]
        if let Some(filter) = &mut self.binaural {
            if let Some(direction) = params.direction {
                filter.aim(direction);
            } else if filter.direction.is_some() {
                // Clear once on valid bypass, including the stereo fast path.
                filter.reset();
            }
        }
        let samples = &self.clip.frames;
        #[cfg(not(feature = "hrtf"))]
        let binaural = false;
        #[cfg(feature = "occlusion")]
        let obstructed = self.obstruction.active();
        #[cfg(not(feature = "occlusion"))]
        let obstructed = false;
        // Skip the resampler at native rate. Leave a final partial span
        // to the filtered loop when it will need to drain an effect tail.
        if !samples.is_empty()
            && step == 1.
            && self.ramps.step_left == 0
            && self.cursor == self.cursor.trunc()
            && (!(binaural || obstructed)
                || self.looping
                || samples.len().saturating_sub(self.cursor as usize) > output.len())
        {
            // Work in whole frames until the block is complete. A clip can
            // also have been replaced by a shorter one between callbacks.
            let mut pos = self.cursor as usize;
            if pos >= samples.len() {
                pos = if self.looping {
                    pos % samples.len()
                } else {
                    samples.len()
                };
            }
            let mut remaining = output;
            while !remaining.is_empty() {
                let source = &samples[pos..];
                let n = remaining.len().min(source.len());
                #[cfg(feature = "spatial")]
                let spatial = self.emitter.is_some();
                #[cfg(not(feature = "spatial"))]
                let spatial = false;
                let dst = &mut remaining[..n];
                let src = &source[..n];
                if !binaural && !obstructed {
                    self.ramps.mix_gain(dst, src, target, spatial);
                } else {
                    #[cfg(feature = "hrtf")]
                    let mut filter = self.binaural.as_mut().filter(|_| binaural);
                    #[cfg(feature = "hrtf")]
                    if let Some(f) = &mut filter {
                        f.tail = f.bank.taps - 1;
                    }
                    for (d, &[l, r]) in dst.iter_mut().zip(src) {
                        let mono = l.midpoint(r);
                        #[cfg(feature = "occlusion")]
                        let mono = if self.obstruction.active() {
                            self.obstruction.process(mono, true)
                        } else {
                            mono
                        };
                        #[cfg(feature = "hrtf")]
                        let frame = filter.as_mut().map_or([mono; 2], |f| f.process(mono));
                        #[cfg(not(feature = "hrtf"))]
                        let frame = [mono; 2];
                        self.ramps.gain_left = self.ramps.gain_left.saturating_sub(1);
                        let frame = if binaural {
                            frame
                        } else {
                            self.ramps.downmix([l, r], frame[0])
                        };
                        simd::add_frame(d, frame, self.ramps.gain(target));
                    }
                }
                pos += n;
                if pos == samples.len() {
                    if !self.looping {
                        self.playing = false;
                        break;
                    }
                    pos = 0;
                }
                remaining = &mut remaining[n..];
            }
            self.cursor = pos as f64;
            self.phase_ticks = self.cursor * rate;
            self.rendered_cursor = self.cursor;
            return;
        }
        self.mix_filtered(
            output,
            bus,
            target,
            ticks,
            #[cfg(feature = "hrtf")]
            binaural,
        );
    }
    /// Render a prepared voice. Keep the resampler's phase table
    /// and register spills out of native stereo callbacks.
    #[inline(never)]
    pub fn mix_filtered(
        &mut self,
        output: &mut [Frame],
        bus: &Bus,
        target: Frame,
        ticks: f64,
        #[cfg(feature = "hrtf")] binaural: bool,
    ) {
        let samples = &self.clip.frames;
        let len = samples.len() as f64;
        let rate = f64::from(bus.rate);
        let step = ticks / rate;
        if samples.is_empty() || !step.is_finite() || step <= 0. {
            return;
        }
        #[cfg(feature = "hrtf")]
        let mut filter = self
            .binaural
            .as_mut()
            .filter(|f| binaural && f.bank.rate == bus.rate && f.ready());
        let mut scratch;
        let phases = if self.ramps.step_left == 0
            && (step != 1. || self.cursor.fract() != 0.)
            && (output.len() >= resample::PHASES || step >= 2.)
        {
            scratch = [[0.; resample::TAPS]; resample::PHASES + 1];
            Some(bus.sinc.prepare(step, &mut scratch))
        } else {
            None
        };
        // Preserve the numerator across callbacks. Only rebase it on an
        // external seek or rate change, not after rounding cursor to f64.
        let period = len * rate;
        let mut phase = self.phase_ticks;
        if phase / rate != self.cursor {
            phase = self.cursor * rate;
        }
        if self.looping && phase >= period {
            phase %= period;
        }
        for dst in output {
            let (gain, increment, delta) = self.ramps.advance(target, step, ticks, rate);
            let active = phase < period;
            let frame = if active {
                let pos = phase / rate;
                let sample = if let Some(table) = phases {
                    resample::Sinc::sample_prepared(table, samples, pos, self.looping)
                } else if increment == 1. && pos.fract() == 0. {
                    samples[pos as usize]
                } else {
                    bus.sinc.sample(samples, pos, increment, self.looping)
                };
                // Reduce whole loops before adding: a huge pitch can have
                // a tick spacing larger than the entire current phase.
                if self.looping {
                    phase += if delta >= period {
                        delta % period
                    } else {
                        delta
                    };
                    if phase >= period {
                        phase -= period;
                    }
                } else {
                    phase += delta;
                }
                sample
            } else {
                [0.; 2]
            };
            #[cfg(feature = "spatial")]
            let stereo = frame;
            #[cfg(feature = "spatial")]
            let frame = if self.emitter.is_some() {
                [frame[0].midpoint(frame[1]); 2]
            } else {
                frame
            };
            // The last transmitted sample is still input to the HRIR.
            #[cfg(all(feature = "occlusion", feature = "hrtf"))]
            let transmitted = self.obstruction.tail > 0;
            #[cfg(feature = "occlusion")]
            let frame = if self.obstruction.active() {
                [self.obstruction.process(frame[0], active); 2]
            } else {
                frame
            };
            #[cfg(feature = "spatial")]
            let frame = if self.ramps.gain_left > 0 {
                let point = frame[0].midpoint(frame[1]);
                self.ramps.downmix(stereo, point)
            } else {
                frame
            };
            #[cfg(all(feature = "occlusion", feature = "hrtf"))]
            let active = active || transmitted;
            #[cfg(feature = "hrtf")]
            let frame = if let Some(f) = &mut filter {
                if active {
                    // Tap zero contributes to this very frame.
                    f.tail = f.bank.taps - 1;
                } else if f.tail > 0 {
                    f.tail -= 1;
                }
                f.process(frame[0])
            } else {
                frame
            };
            // Mute only the contribution, not the phase, ramps or delay line.
            if gain != [0.; 2] {
                simd::add_frame(dst, frame, gain);
            }
            if !self.looping && phase >= period {
                #[cfg(feature = "occlusion")]
                if self.obstruction.tail > 0 {
                    continue;
                }
                #[cfg(feature = "hrtf")]
                if filter.as_ref().is_some_and(|f| f.tail > 0) {
                    continue;
                }
                self.playing = false;
                break;
            }
        }
        if !self.looping {
            phase = phase.min(period);
        }
        self.phase_ticks = phase;
        self.cursor = phase / rate;
        self.rendered_cursor = self.cursor;
    }

    /// Render a compact mono [`Clip`] (`clip.mono = Some(...)`) directly without stereo expansion.
    #[inline]
    pub fn mix_mono_prepared(&mut self, output: &mut [Frame], bus: &Bus, params: MixParams) {
        let Some(mono_arc) = self.clip.mono.clone() else {
            return;
        };
        let samples = &*mono_arc;
        let MixParams { target, ticks, .. } = params;
        let rate = f64::from(bus.rate);
        let step = ticks / rate;
        if samples.is_empty() || !step.is_finite() || step <= 0. {
            return;
        }
        #[cfg(feature = "hrtf")]
        let binaural = params.direction.is_some()
            && self
                .binaural
                .as_ref()
                .is_some_and(|f| f.ready() && f.bank.rate == bus.rate);
        #[cfg(feature = "hrtf")]
        if let Some(filter) = &mut self.binaural {
            if let Some(direction) = params.direction {
                filter.aim(direction);
            } else if filter.direction.is_some() {
                filter.reset();
            }
        }
        #[cfg(not(feature = "hrtf"))]
        let binaural = false;
        #[cfg(feature = "occlusion")]
        let obstructed = self.obstruction.active();
        #[cfg(not(feature = "occlusion"))]
        let obstructed = false;

        // Native-rate fast path using SIMD `simd::add_mono` directly on `&[f32]`!
        if step == 1.
            && self.ramps.step_left == 0
            && self.ramps.gain_left == 0
            && !binaural
            && !obstructed
            && self.cursor == self.cursor.trunc()
        {
            let mut pos = self.cursor as usize;
            if pos >= samples.len() {
                pos = if self.looping {
                    pos % samples.len()
                } else {
                    samples.len()
                };
            }
            let mut remaining = output;
            while !remaining.is_empty() {
                let source = &samples[pos..];
                let n = remaining.len().min(source.len());
                if target != [0.; 2] {
                    simd::add_mono_samples(&mut remaining[..n], &source[..n], target);
                }
                pos += n;
                if pos == samples.len() {
                    if !self.looping {
                        self.playing = false;
                        break;
                    }
                    pos = 0;
                }
                remaining = &mut remaining[n..];
            }
            self.cursor = pos as f64;
            self.phase_ticks = self.cursor * rate;
            self.rendered_cursor = self.cursor;
            return;
        }

        // General resampled / ramped / obstructed / HRTF mono path
        #[cfg(feature = "hrtf")]
        let mut filter = self
            .binaural
            .as_mut()
            .filter(|f| binaural && f.bank.rate == bus.rate && f.ready());
        let len = samples.len() as f64;
        let period = len * rate;
        let mut phase = self.phase_ticks;
        if phase / rate != self.cursor {
            phase = self.cursor * rate;
        }
        if self.looping && phase >= period {
            phase %= period;
        }
        for dst in output {
            let (gain, increment, delta) = self.ramps.advance(target, step, ticks, rate);
            let active = phase < period;
            let s = if active {
                let pos = phase / rate;
                let sample = if increment == 1. && pos.fract() == 0. {
                    samples[pos as usize]
                } else {
                    bus.sinc.sample_mono(samples, pos, increment, self.looping)
                };
                if self.looping {
                    phase += if delta >= period {
                        delta % period
                    } else {
                        delta
                    };
                    if phase >= period {
                        phase -= period;
                    }
                } else {
                    phase += delta;
                }
                sample
            } else {
                0.
            };
            #[cfg(all(feature = "occlusion", feature = "hrtf"))]
            let transmitted = self.obstruction.tail > 0;
            #[cfg(feature = "occlusion")]
            let s = if self.obstruction.active() {
                self.obstruction.process(s, active)
            } else {
                s
            };
            #[cfg(all(feature = "occlusion", feature = "hrtf"))]
            let active = active || transmitted;
            #[cfg(feature = "hrtf")]
            let frame = if let Some(f) = &mut filter {
                if active {
                    f.tail = f.bank.taps - 1;
                } else if f.tail > 0 {
                    f.tail -= 1;
                }
                f.process(s)
            } else {
                [s; 2]
            };
            #[cfg(not(feature = "hrtf"))]
            let frame = [s; 2];
            if gain != [0.; 2] {
                simd::add_frame(dst, frame, gain);
            }
            if !self.looping && phase >= period {
                #[cfg(feature = "occlusion")]
                if self.obstruction.tail > 0 {
                    continue;
                }
                #[cfg(feature = "hrtf")]
                if filter.as_ref().is_some_and(|f| f.tail > 0) {
                    continue;
                }
                self.playing = false;
                break;
            }
        }
        if !self.looping {
            phase = phase.min(period);
        }
        self.phase_ticks = phase;
        self.cursor = phase / rate;
        self.rendered_cursor = self.cursor;
    }
}

pub struct Bus {
    #[cfg(feature = "voices")]
    pub gains: [f32; 4],
    pub rate: u32,
    pub gain: f32,
    pub sinc: &'static resample::Sinc,
    #[cfg(feature = "spatial")]
    pub listener: spatial::Listener,
    /// Runtime HRTF switch (toggled safely via `AudioCommand::Hrtf(bool)` with zero allocations).
    #[cfg(feature = "hrtf")]
    pub hrtf_enabled: bool,
}
pub struct Mixer {
    #[cfg(feature = "voices")]
    pub budget: Option<VoiceBudget>,
    pub bus: Bus,
    pub voices: Vec<Voice>,
    #[cfg(feature = "stream")]
    pub music: Vec<stream::Music>,
    /// Micro-declick ramp duration applied to `AudioCommand::Stop` (default `4 ms`; rounds to
    /// `0` frames at toy sample rates like 8 Hz and `192` frames at 48 kHz).
    pub default_stop_fade_seconds: f32,
}
impl Mixer {
    pub fn new(rate: u32, capacity: usize) -> Self {
        Self {
            #[cfg(feature = "voices")]
            budget: None,
            bus: Bus {
                #[cfg(feature = "voices")]
                gains: [1.; 4],
                rate,
                gain: 1.,
                sinc: &resample::SHARED,
                #[cfg(feature = "spatial")]
                listener: Default::default(),
                #[cfg(feature = "hrtf")]
                hrtf_enabled: true,
            },
            voices: Vec::with_capacity(capacity),
            #[cfg(feature = "stream")]
            music: Vec::with_capacity(2),
            default_stop_fade_seconds: 0.004,
        }
    }
    /// The one loop over voices: every render path goes through it, so none can miss the
    /// optional voice budget. The budget picks who sounds in a block of `frames` by the gain
    /// on `routing`; `sink` mixes each winner with [`Voice::mix_prepared`], wherever it likes.
    #[inline]
    pub fn each_voice(
        &mut self,
        frames: usize,
        routing: Routing,
        mut sink: impl FnMut(&mut Voice, &Bus, MixParams),
    ) {
        #[cfg(feature = "voices")]
        if let Some(budget) = &mut self.budget {
            budget.select(&mut self.voices, frames, &self.bus, routing);
            for c in &budget.candidates {
                sink(&mut self.voices[c.slot], &self.bus, c.params);
            }
            return;
        }
        // Without a budget nobody is left out, whatever the routing.
        let _ = routing;
        if frames == 0 {
            return;
        }
        for voice in &mut self.voices {
            if let Some(params) = voice.prepare(&self.bus) {
                sink(voice, &self.bus, params);
            }
        }
    }

    /// Add resident voices to the block, respecting the optional voice budget.
    #[inline]
    pub fn render_voices(&mut self, output: &mut [Frame]) {
        self.each_voice(output.len(), Routing::Output, |voice, bus, params| {
            voice.mix_prepared(output, bus, params)
        });
    }

    /// Add resident voices to equally sized `dry` and `rev` blocks by each voice's [`SendGain`],
    /// respecting the optional voice budget.
    #[inline]
    pub fn render_voices_with_sends(&mut self, dry: &mut [Frame], rev: &mut [Frame]) {
        #[cfg(feature = "voices")]
        if let Some(budget) = &mut self.budget {
            return budget.mix_with_sends(&mut self.voices, dry, rev, &self.bus);
        }
        let len = dry.len().min(rev.len());
        let (dry, rev) = (&mut dry[..len], &mut rev[..len]);
        let mut scratch = [[0.0f32; 2]; 256];
        for voice in &mut self.voices {
            let dry_g = if voice.send.dry.is_finite() {
                voice.send.dry
            } else {
                0.
            };
            let rev_g = if voice.send.reverb.is_finite() {
                voice.send.reverb
            } else {
                0.
            };
            if rev_g == 0. && dry_g == 1. {
                voice.mix(dry, &self.bus);
                continue;
            }
            let Some(params) = voice.prepare(&self.bus) else {
                continue;
            };
            let mut off = 0usize;
            while off < len {
                let n = (len - off).min(scratch.len());
                let sub = &mut scratch[..n];
                sub.fill([0.; 2]);
                voice.mix_prepared(sub, &self.bus, params);
                if dry_g != 0. {
                    simd::add(&mut dry[off..off + n], sub, [dry_g; 2]);
                }
                if rev_g != 0. {
                    simd::add(&mut rev[off..off + n], sub, [rev_g; 2]);
                }
                if !voice.playing {
                    break;
                }
                off += n;
            }
        }
    }

    /// Overwrite an arbitrary-sized block. Leaves headroom unclipped for downstream effects.
    pub fn render(&mut self, output: &mut [Frame]) {
        output.fill([0.; 2]);
        // A stopped device has no playback clock. Preserve all voice and queue state.
        if self.bus.rate == 0 {
            return;
        }
        self.render_voices(output);
        #[cfg(feature = "stream")]
        for music in &mut self.music {
            let gain = self.bus.gain;
            #[cfg(feature = "voices")]
            let gain = gain * self.bus.gains[AudioBus::Music as usize];
            music.mix(output, gain);
        }
    }

    /// Render voices into separate `dry` and `reverb_send` buses according to each voice's
    /// [`SendGain`] with zero heap allocations, allowing dry close-mic SFX/UI to bypass reverb.
    /// Overwrites both. Past the end of the shorter one the other is silent.
    pub fn render_with_sends(&mut self, dry: &mut [Frame], reverb_send: &mut [Frame]) {
        dry.fill([0.; 2]);
        reverb_send.fill([0.; 2]);
        let len = dry.len().min(reverb_send.len());
        let (dry, rev) = (&mut dry[..len], &mut reverb_send[..len]);
        if self.bus.rate == 0 || len == 0 {
            return;
        }
        self.render_voices_with_sends(dry, rev);
        #[cfg(feature = "stream")]
        for music in &mut self.music {
            let gain = self.bus.gain;
            #[cfg(feature = "voices")]
            let gain = gain * self.bus.gains[AudioBus::Music as usize];
            music.mix(dry, gain);
        }
    }
}
