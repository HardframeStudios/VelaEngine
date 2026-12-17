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
#[cfg(feature = "hrtf")]
pub mod hrtf;
#[cfg(feature = "output")]
pub mod output;
pub mod resample;
#[cfg(feature = "room")]
pub mod room;
pub mod simd;
#[cfg(feature = "spatial")]
pub mod spatial;
#[cfg(feature = "stream")]
pub mod stream;

pub type Frame = [f32; 2];
#[derive(Clone, Debug)]
pub struct Clip {
    pub rate: u32,
    pub frames: Arc<[Frame]>,
}
impl Clip {
    pub fn new(rate: u32, frames: impl Into<Arc<[Frame]>>) -> Self {
        Self {
            rate,
            frames: frames.into(),
        }
    }
    pub fn mono(rate: u32, samples: &[f32]) -> Self {
        Self {
            rate,
            frames: samples.iter().map(|&s| [s; 2]).collect(),
        }
    }
}

pub struct Voice {
    pub clip: Clip,
    pub cursor: f64,
    pub gain: f32,
    pub pitch: f32,
    pub looping: bool,
    pub playing: bool,
    pub previous: Option<(Frame, f64)>,
    #[cfg(feature = "spatial")]
    pub emitter: Option<spatial::Emitter>,
    #[cfg(feature = "hrtf")]
    pub binaural: Option<hrtf::Binaural>,
}
impl Voice {
    pub fn new(clip: Clip) -> Self {
        Self {
            clip,
            cursor: 0.,
            gain: 1.,
            pitch: 1.,
            looping: false,
            playing: true,
            previous: None,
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
        self.cursor = 0.;
        self.previous = None;
        self.playing = true;
        #[cfg(feature = "hrtf")]
        if let Some(filter) = &mut self.binaural {
            filter.reset();
        }
    }
    pub fn mix(&mut self, output: &mut [Frame], bus: &Bus) {
        let samples = &self.clip.frames;
        if !self.playing || output.is_empty() {
            return;
        }
        if samples.is_empty() || self.clip.rate == 0 {
            self.playing = false;
            return;
        }
        let volume = self.gain * bus.gain;
        let step = f64::from(self.pitch) * f64::from(self.clip.rate) / f64::from(bus.rate);
        #[cfg(feature = "spatial")]
        let field = self.emitter.map(|emitter| bus.listener.field(emitter));
        #[cfg(feature = "hrtf")]
        let mut filter = self
            .binaural
            .as_mut()
            .filter(|f| field.is_some() && f.bank.rate == bus.rate);
        #[cfg(feature = "hrtf")]
        if let (Some(f), Some(source)) = (&mut filter, field) {
            f.aim(source.direction);
        }
        #[cfg(feature = "spatial")]
        let (target, step) = field.map_or(([volume; 2], step), |source| {
            let gain = volume * source.attenuation;
            let pan = source.pan;
            #[cfg(feature = "hrtf")]
            let pan = if filter.is_some() { [1.; 2] } else { pan };
            (pan.map(|p| gain * p), step * f64::from(source.doppler))
        });
        #[cfg(not(feature = "spatial"))]
        let target = [volume; 2];
        if !step.is_finite() || step <= 0. || !self.cursor.is_finite() || self.cursor < 0. {
            return;
        }
        let (start, initial) = self
            .previous
            .replace((target, step))
            .unwrap_or((target, step));
        let len = samples.len() as f64;
        #[cfg(feature = "spatial")]
        let stereo = field.is_none();
        #[cfg(not(feature = "spatial"))]
        let stereo = true;
        // Preserve original stereo and bypass resampling at native rate. Split
        // at every wrap, including loops shorter than a single device buffer.
        if stereo && step == 1. && initial == 1. && start == target && self.cursor.fract() == 0. {
            let mut remaining = output;
            while !remaining.is_empty() {
                if self.cursor >= len {
                    if !self.looping {
                        self.playing = false;
                        break;
                    }
                    self.cursor %= len;
                }
                let source = &samples[self.cursor as usize..];
                let n = remaining.len().min(source.len());
                simd::add(&mut remaining[..n], &source[..n], target);
                self.cursor += n as f64;
                remaining = &mut remaining[n..];
            }
            self.playing = self.looping || self.cursor < len;
            return;
        }
        let mut scratch;
        let phases = if initial == step && step != 1. && output.len() >= resample::PHASES {
            scratch = [[0.; resample::TAPS]; resample::PHASES + 1];
            Some(bus.sinc.prepare(step, &mut scratch))
        } else {
            None
        };
        let ramp = output.len().min(128) as f64;
        for (i, dst) in output.iter_mut().enumerate() {
            let t = ((i + 1) as f64 / ramp).min(1.);
            let increment = initial + (step - initial) * t;
            if self.looping && self.cursor >= len {
                self.cursor %= len;
            }
            let active = self.cursor < len;
            let frame = if active {
                let sample = if let Some(table) = phases {
                    resample::Sinc::sample_prepared(table, samples, self.cursor, self.looping)
                } else if increment == 1. && self.cursor.fract() == 0. {
                    samples[self.cursor as usize]
                } else {
                    bus.sinc
                        .sample(samples, self.cursor, increment, self.looping)
                };
                self.cursor += increment;
                sample
            } else {
                [0.; 2]
            };
            #[cfg(feature = "spatial")]
            let frame = if field.is_some() {
                [(frame[0] + frame[1]) * 0.5; 2]
            } else {
                frame
            };
            #[cfg(feature = "hrtf")]
            let frame = if let Some(f) = &mut filter {
                if active {
                    f.tail = f.bank.taps;
                } else if f.tail > 0 {
                    f.tail -= 1;
                }
                f.process(frame[0])
            } else {
                frame
            };
            for channel in 0..2 {
                let gain = start[channel] + (target[channel] - start[channel]) * t as f32;
                dst[channel] += frame[channel] * gain;
            }
            if !self.looping && self.cursor >= len {
                #[cfg(feature = "hrtf")]
                if filter.as_ref().is_some_and(|f| f.tail > 0) {
                    continue;
                }
                self.playing = false;
                break;
            }
        }
    }
}

pub struct Bus {
    pub rate: u32,
    pub gain: f32,
    pub sinc: &'static resample::Sinc,
    #[cfg(feature = "spatial")]
    pub listener: spatial::Listener,
}
pub struct Mixer {
    pub bus: Bus,
    pub voices: Vec<Voice>,
    #[cfg(feature = "stream")]
    pub music: Vec<stream::Music>,
}
impl Mixer {
    pub fn new(rate: u32, capacity: usize) -> Self {
        Self {
            bus: Bus {
                rate,
                gain: 1.,
                sinc: &resample::SHARED,
                #[cfg(feature = "spatial")]
                listener: Default::default(),
            },
            voices: Vec::with_capacity(capacity),
            #[cfg(feature = "stream")]
            music: Vec::with_capacity(2),
        }
    }
    /// Overwrite an arbitrary-sized block. Leaves headroom unclipped for downstream effects.
    pub fn render(&mut self, output: &mut [Frame]) {
        output.fill([0.; 2]);
        for voice in &mut self.voices {
            voice.mix(output, &self.bus);
        }
        #[cfg(feature = "stream")]
        for music in &mut self.music {
            music.mix(output, self.bus.gain);
        }
    }
}
