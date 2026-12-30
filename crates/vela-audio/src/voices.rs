//! Bounded resident playback. Prepare the clip bank and both SPSC queues on
//! the game thread. Only small value commands cross the callback boundary.
use crate::{Bus, Clip, Frame, MixParams, Mixer, Routing, SendGain, Voice};
use rtrb::{Consumer, Producer, RingBuffer};
use std::{
    cmp::Reverse,
    sync::atomic::{AtomicU32, Ordering},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum AudioBus {
    Music,
    #[default]
    Effects,
    Dialogue,
    Ambience,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VoiceStats {
    pub audible: usize,
    pub virtualized: usize,
}

/// How [`VoiceBudget`] breaks ties between voices with identical priority and peak gain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TieBreaker {
    /// Earlier slot index wins (default, deterministic across fixed-slot pools).
    #[default]
    SlotIndex,
    /// More recently started voice (`Voice::onset`) wins (prevents stale ambient loops from starving fresh onsets).
    NewestOnset,
}

pub struct Candidate {
    pub slot: usize,
    pub rank: (u8, u32, u64),
    pub params: MixParams,
}

/// Preallocate two batches of winners. Compact in place by linear selection
/// whenever the scratch fills, so logical voice count is not limited by RAM
/// reserved here. Priorities run high to low, then louder, then [`TieBreaker`].
pub struct VoiceBudget {
    pub limit: usize,
    pub threshold: f32,
    pub tie_breaker: TieBreaker,
    pub stats: VoiceStats,
    pub candidates: Vec<Candidate>,
}
impl VoiceBudget {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            threshold: 0.0001,
            tie_breaker: TieBreaker::default(),
            stats: VoiceStats::default(),
            candidates: Vec::with_capacity(limit * 2),
        }
    }

    pub fn prune(&mut self, voices: &mut [Voice], frames: usize, rate: u32, limit: usize) {
        if self.candidates.len() <= limit {
            return;
        }
        self.candidates
            .select_nth_unstable_by_key(limit, |c| Reverse(c.rank));
        self.stats.virtualized += self.candidates.len() - limit;
        for c in self.candidates.drain(limit..) {
            voices[c.slot].advance_virtual(frames, rate, c.params);
        }
    }

    /// Leave the voices that sound in this block in `candidates` and advance only the
    /// clock of the rest. Under [`Routing::Sends`] a voice ranks by its louder send, so
    /// one that reaches neither bus cannot take the place of one that is heard.
    ///
    /// Not generic and never inlined: a second instance of this loop costs `render` up to
    /// 39 % with thousands of silent voices, because `prepare` stops being inlined.
    #[inline(never)]
    pub fn select(&mut self, voices: &mut [Voice], frames: usize, bus: &Bus, routing: Routing) {
        self.stats = VoiceStats::default();
        self.candidates.clear();
        if frames == 0 || bus.rate == 0 {
            return;
        }
        // Raising the budget beyond the reserved maximum requires a new
        // VoiceBudget on the control thread, never a reserve in the callback.
        let limit = self.limit.min(self.candidates.capacity() / 2);
        for slot in 0..voices.len() {
            let voice = &mut voices[slot];
            let Some(params) = voice.prepare(bus) else {
                continue;
            };
            let [l, r] = params.target;
            // An automated mute still has an audible start. Ranking only
            // the endpoint would turn a 128-frame fade into a hard cut.
            let mut peak = l.abs().max(r.abs());
            if voice.ramps.gain_left > 0 {
                let [a, b] = voice.ramps.gain(params.target);
                peak = peak.max(a.abs()).max(b.abs());
            }
            if voice.fade_out_left > 0 {
                peak *= voice.fade_out_left as f32 / voice.fade_out_total.max(1) as f32;
            }
            if routing == Routing::Sends {
                peak *= voice.send.level();
            }
            if limit == 0 || peak <= self.threshold.max(0.) {
                voice.advance_virtual(frames, bus.rate, params);
                self.stats.virtualized += 1;
            } else {
                let tie = match self.tie_breaker {
                    TieBreaker::SlotIndex => u64::MAX - slot as u64,
                    TieBreaker::NewestOnset => voice.onset,
                };
                // Rank a stopping voice by the remaining envelope, not its pre-stop gain.
                // Nonnegative finite f32 bits sort as unsigned integers.
                self.candidates.push(Candidate {
                    slot,
                    rank: (voice.priority, (peak * voice.fade_gain()).to_bits(), tie),
                    params,
                });
                if self.candidates.len() == self.candidates.capacity() {
                    self.prune(voices, frames, bus.rate, limit);
                }
            }
        }
        self.prune(voices, frames, bus.rate, limit);
        self.stats.audible = self.candidates.len();
    }

    /// Select, then mix the winners into one buffer.
    pub fn mix(&mut self, voices: &mut [Voice], output: &mut [Frame], bus: &Bus) {
        self.select(voices, output.len(), bus, Routing::Output);
        for c in &self.candidates {
            voices[c.slot].mix_prepared(output, bus, c.params);
        }
    }

    /// Budgeted variant of [`crate::Mixer::render_with_sends`], enforcing voice limits, priority
    /// virtualization, and [`VoiceStats`] across separated dry and reverb-send buses.
    pub fn mix_with_sends(
        &mut self,
        voices: &mut [Voice],
        dry: &mut [Frame],
        reverb_send: &mut [Frame],
        bus: &Bus,
    ) {
        self.stats = VoiceStats::default();
        self.candidates.clear();
        let len = dry.len().min(reverb_send.len());
        if len == 0 || bus.rate == 0 {
            return;
        }
        let limit = self.limit.min(self.candidates.capacity() / 2);
        for slot in 0..voices.len() {
            let voice = &mut voices[slot];
            let Some(params) = voice.prepare(bus) else {
                continue;
            };
            let send = voice.send;
            let dry_g = if send.dry.is_finite() {
                send.dry.abs()
            } else {
                0.
            };
            let rev_g = if send.reverb.is_finite() {
                send.reverb.abs()
            } else {
                0.
            };
            let send_scale = dry_g.max(rev_g);
            let [l, r] = params.target;
            let mut peak = l.abs().max(r.abs()) * send_scale;
            if voice.ramps.gain_left > 0 {
                let [a, b] = voice.ramps.gain(params.target);
                peak = peak.max(a.abs().max(b.abs()) * send_scale);
            }
            if limit == 0 || peak <= self.threshold.max(0.) {
                voice.advance_virtual(len, bus.rate, params);
                self.stats.virtualized += 1;
            } else {
                let tie = match self.tie_breaker {
                    TieBreaker::SlotIndex => u64::MAX - slot as u64,
                    TieBreaker::NewestOnset => voice.onset,
                };
                self.candidates.push(Candidate {
                    slot,
                    rank: (voice.priority, (peak * voice.fade_gain()).to_bits(), tie),
                    params,
                });
                if self.candidates.len() == self.candidates.capacity() {
                    self.prune(voices, len, bus.rate, limit);
                }
            }
        }
        self.prune(voices, len, bus.rate, limit);
        self.stats.audible = self.candidates.len();
        let mut scratch = [[0.0f32; 2]; 256];
        for c in &self.candidates {
            let voice = &mut voices[c.slot];
            let send = voice.send;
            let dry_g = if send.dry.is_finite() { send.dry } else { 0. };
            let rev_g = if send.reverb.is_finite() {
                send.reverb
            } else {
                0.
            };
            if rev_g == 0. && dry_g == 1. {
                voice.mix_prepared(&mut dry[..len], bus, c.params);
                continue;
            }
            let mut off = 0usize;
            while off < len {
                let n = (len - off).min(scratch.len());
                let sub = &mut scratch[..n];
                sub.fill([0.; 2]);
                voice.mix_prepared(sub, bus, c.params);
                if dry_g != 0. {
                    crate::simd::add(&mut dry[off..off + n], sub, [dry_g; 2]);
                }
                if rev_g != 0. {
                    crate::simd::add(&mut reverb_send[off..off + n], sub, [rev_g; 2]);
                }
                // The ramp of a pause is shorter than the scratch block.
                if !voice.playing {
                    break;
                }
                off += n;
            }
        }
    }
}

impl Voice {
    /// No sample reads, convolution or resampling. Only the short pitch ramp
    /// needs individual increments; the steady span is one phase advance.
    /// A voice that is stopping ends here: nobody hears the rest of its fade.
    pub fn advance_virtual(&mut self, frames: usize, rate: u32, params: MixParams) {
        if self.fade_out_left > 0 {
            self.finish();
            return;
        }
        let period = self.clip.frame_count() as f64 * f64::from(rate);
        if period == 0. || frames == 0 {
            return;
        }
        let frames = self.audible_len(frames, &params);
        let frames = if self.fade_out_left == 0 {
            frames
        } else {
            frames.min(self.fade_out_left as usize)
        };
        #[cfg(feature = "occlusion")]
        self.obstruction.skip(frames);
        #[cfg(feature = "hrtf")]
        if let Some(filter) = &mut self.binaural
            && filter.direction.is_some()
        {
            filter.reset();
        }
        let rate = f64::from(rate);
        let mut phase = self.phase_ticks;
        if phase / rate != self.cursor {
            phase = self.cursor * rate;
        }
        if self.looping && phase >= period {
            phase %= period;
        }
        let ramp = frames.min(self.ramps.step_left as usize);
        for _ in 0..ramp {
            self.ramps.step_left -= 1;
            let delta = self.ramps.step(params.ticks);
            phase += if self.looping && delta >= period {
                delta % period
            } else {
                delta
            };
            if self.looping && phase >= period {
                phase -= period;
            }
        }
        self.ramps.gain_left = self
            .ramps
            .gain_left
            .saturating_sub(frames.min(u32::MAX as usize) as u32);
        let remaining = (frames - ramp) as f64;
        if self.looping {
            // As in the filtered path, reduce extreme pitches before adding
            // to the phase so that a whole loop never masks a fractional tick.
            let mut step = params.ticks;
            if step >= period {
                step %= period;
            }
            let mut delta = step * remaining;
            if delta >= period {
                delta %= period;
            }
            phase += delta;
            if phase >= period {
                phase -= period;
            }
        } else {
            phase = (phase + params.ticks * remaining).min(period);
            self.playing &= phase < period;
        }
        self.phase_ticks = phase;
        self.cursor = phase / rate;
        self.rendered_cursor = self.cursor;
        self.advance_fade(frames as u32);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AudioHandle {
    pub device: u32,
    pub slot: usize,
    pub generation: u64,
}

/// Scene component. Position is a local offset, velocity is in world m/s.
#[cfg(feature = "spatial")]
#[derive(Clone, Copy, Debug)]
pub struct AudioSource {
    pub handle: AudioHandle,
    pub emitter: crate::spatial::Emitter,
}
#[cfg(feature = "spatial")]
impl AudioSource {
    pub fn new(handle: AudioHandle) -> Self {
        Self {
            handle,
            emitter: Default::default(),
        }
    }
}

/// Scene component. Local head pose relative to a camera or character.
#[cfg(feature = "spatial")]
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioListener(pub crate::spatial::Listener);

#[derive(Clone, Copy, Debug)]
pub struct Playback {
    pub route: AudioBus,
    pub priority: u8,
    pub gain: f32,
    pub pitch: f32,
    pub looping: bool,
    pub send: SendGain,
    #[cfg(feature = "spatial")]
    pub emitter: Option<crate::spatial::Emitter>,
}
impl Default for Playback {
    fn default() -> Self {
        Self {
            route: AudioBus::Effects,
            priority: 0,
            gain: 1.,
            pitch: 1.,
            looping: false,
            send: SendGain::default(),
            #[cfg(feature = "spatial")]
            emitter: None,
        }
    }
}

/// Move the listener and the emitters of some voices at once, for new coordinates of the
/// same places. What an application places itself, in either coordinates, is left out.
#[cfg(feature = "spatial")]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AudioShift {
    pub by: glam::Vec3,
    pub listener: bool,
    /// One bit for each slot that moves.
    pub slots: [u64; 8],
}
#[cfg(feature = "spatial")]
impl AudioShift {
    /// Include `slot`. `false` past the last one that a shift can name.
    pub fn insert(&mut self, slot: usize) -> bool {
        self.slots
            .get_mut(slot / 64)
            .map(|bits| *bits |= 1 << (slot % 64))
            .is_some()
    }
    pub fn contains(&self, slot: usize) -> bool {
        self.slots
            .get(slot / 64)
            .is_some_and(|bits| bits >> (slot % 64) & 1 != 0)
    }
}

#[derive(Debug, Clone, Copy)]
pub enum AudioCommand {
    /// Issued by `AudioControl::play` after reserving a free slot.
    Play(AudioHandle, usize, Playback),
    Stop(AudioHandle),
    /// Smoothly fade out a voice over `seconds` before stopping it (click-free).
    StopFade(AudioHandle, f32),
    Gain(AudioHandle, f32),
    Pitch(AudioHandle, f32),
    Priority(AudioHandle, u8),
    Route(AudioHandle, AudioBus),
    SendGain(AudioHandle, SendGain),
    BusGain(AudioBus, f32),
    #[cfg(feature = "spatial")]
    Listener(crate::spatial::Listener),
    #[cfg(feature = "spatial")]
    Spatial(AudioHandle, crate::spatial::Emitter, f32),
    #[cfg(feature = "spatial")]
    Shift(AudioShift),
    /// Toggle HRTF binaural processing on/off at runtime without rebuilding the renderer.
    #[cfg(feature = "hrtf")]
    Hrtf(bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioError {
    InvalidClip,
    InvalidPlayback,
    NoSlots,
    QueueFull,
    Disconnected,
}
impl std::fmt::Display for AudioError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "audio: {self:?}")
    }
}
impl std::error::Error for AudioError {}

pub struct AudioControl {
    pub device: u32,
    pub clips: usize,
    pub commands: Producer<AudioCommand>,
    pub finished: Consumer<AudioHandle>,
    pub free: Vec<usize>,
    pub live: Box<[Option<AudioHandle>]>,
    pub generation: u64,
}
impl AudioControl {
    pub fn stop(&mut self, handle: AudioHandle) -> Result<(), AudioError> {
        self.send(AudioCommand::Stop(handle))
    }
    pub fn stop_fade(&mut self, handle: AudioHandle, seconds: f32) -> Result<(), AudioError> {
        self.send(AudioCommand::StopFade(handle, seconds))
    }
    pub fn set_send(&mut self, handle: AudioHandle, send: SendGain) -> Result<(), AudioError> {
        self.send(AudioCommand::SendGain(handle, send))
    }
    #[cfg(feature = "hrtf")]
    pub fn set_hrtf(&mut self, enabled: bool) -> Result<(), AudioError> {
        self.send(AudioCommand::Hrtf(enabled))
    }
    pub fn send(&mut self, command: AudioCommand) -> Result<(), AudioError> {
        if self.commands.is_abandoned() {
            return Err(AudioError::Disconnected);
        }
        self.commands
            .push(command)
            .map_err(|_| AudioError::QueueFull)
    }
    pub fn contains(&self, handle: AudioHandle) -> bool {
        self.live.get(handle.slot) == Some(&Some(handle))
    }
    /// Collect natural completions and acknowledged stops. Slots cannot be
    /// reused until their completion crosses the reverse queue.
    pub fn collect(&mut self) {
        while let Ok(handle) = self.finished.pop() {
            if self.contains(handle) {
                self.live[handle.slot] = None;
                self.free.push(handle.slot);
            }
        }
    }
    pub fn play(&mut self, clip: usize, settings: Playback) -> Result<AudioHandle, AudioError> {
        if clip >= self.clips {
            return Err(AudioError::InvalidClip);
        }
        if !settings.gain.is_finite() || !settings.pitch.is_finite() || settings.pitch <= 0. {
            return Err(AudioError::InvalidPlayback);
        }
        self.collect();
        let &slot = self.free.last().ok_or(AudioError::NoSlots)?;
        let generation = self.generation.checked_add(1).ok_or(AudioError::NoSlots)?;
        let handle = AudioHandle {
            device: self.device,
            slot,
            generation,
        };
        self.send(AudioCommand::Play(handle, clip, settings))?;
        self.generation = generation;
        self.free.pop();
        self.live[slot] = Some(handle);
        Ok(handle)
    }
}

pub struct AudioRenderer {
    pub device: u32,
    pub mixer: Mixer,
    /// Keep the bank resident until the callback has stopped. Replacing a
    /// voice's clip can then never release the last sample allocation.
    pub clips: Box<[Clip]>,
    pub commands: Consumer<AudioCommand>,
    pub finished: Producer<AudioHandle>,
    pub live: Box<[Option<AudioHandle>]>,
    pub generation: u64,
}
impl AudioRenderer {
    pub fn channel(
        rate: u32,
        clips: impl Into<Box<[Clip]>>,
        slots: usize,
        budget: usize,
        queue: usize,
    ) -> (AudioControl, Self) {
        static NEXT: AtomicU32 = AtomicU32::new(1);
        let device = NEXT.fetch_add(1, Ordering::Relaxed);
        let clips = clips.into();
        let slots = if clips.is_empty() { 0 } else { slots };
        let (tx, commands) = RingBuffer::new(queue.max(1));
        let (finished, rx) = RingBuffer::new(slots.max(1));
        let mut mixer = Mixer::new(rate, slots);
        mixer.budget = Some(VoiceBudget::new(budget.min(slots)));
        mixer.voices.resize_with(slots, || {
            let mut voice = Voice::new(clips[0].clone());
            voice.playing = false;
            voice
        });
        let live = vec![None; slots].into_boxed_slice();
        (
            AudioControl {
                device,
                clips: clips.len(),
                commands: tx,
                finished: rx,
                free: (0..slots).rev().collect(),
                live: live.clone(),
                generation: 0,
            },
            Self {
                device,
                mixer,
                clips,
                commands,
                finished,
                live,
                generation: 0,
            },
        )
    }
    pub fn voice(&mut self, handle: AudioHandle) -> Option<&mut Voice> {
        if self.live.get(handle.slot) != Some(&Some(handle)) {
            return None;
        }
        self.mixer.voices.get_mut(handle.slot)
    }
    pub fn apply(&mut self, command: AudioCommand) {
        use AudioCommand::*;
        match command {
            Play(h, index, settings) => {
                if h.device != self.device
                    || h.generation <= self.generation
                    || self.live.get(h.slot) != Some(&None)
                {
                    return;
                }
                let Some(clip) = self.clips.get(index) else {
                    return;
                };
                let Some(v) = self.mixer.voices.get_mut(h.slot) else {
                    return;
                };
                self.generation = h.generation;
                self.live[h.slot] = Some(h);
                v.clip = clip.clone();
                v.restart();
                v.looping = settings.looping;
                v.pitch = settings.pitch;
                v.gain = settings.gain;
                v.priority = settings.priority;
                v.onset = h.generation;
                v.route = settings.route;
                v.send = settings.send;
                #[cfg(feature = "spatial")]
                {
                    v.emitter = settings.emitter;
                    v.transmission = 1.;
                }
            }
            Stop(h) => {
                let secs = self.mixer.default_stop_fade_seconds;
                let fade = if secs.is_finite() && secs > 0.0 {
                    (self.mixer.bus.rate as f32 * secs).round() as u32
                } else {
                    0
                };
                if let Some(v) = self.voice(h) {
                    v.begin_fade_out(fade);
                }
            }
            StopFade(h, seconds) => {
                let fade = if seconds.is_finite() && seconds > 0.0 {
                    (self.mixer.bus.rate as f32 * seconds).round() as u32
                } else {
                    0
                };
                if let Some(v) = self.voice(h) {
                    v.begin_fade_out(fade);
                }
            }
            Gain(h, gain) => {
                if let Some(v) = self.voice(h) {
                    v.gain = gain;
                }
            }
            Pitch(h, pitch) => {
                if let Some(v) = self.voice(h) {
                    v.pitch = pitch;
                }
            }
            Priority(h, priority) => {
                if let Some(v) = self.voice(h) {
                    v.priority = priority;
                }
            }
            Route(h, bus) => {
                if let Some(v) = self.voice(h) {
                    v.route = bus;
                }
            }
            BusGain(bus, gain) => self.mixer.bus.gains[bus as usize] = gain,
            #[cfg(feature = "spatial")]
            Listener(listener) => self.mixer.bus.listener = listener,
            SendGain(h, send) => {
                if let Some(v) = self.voice(h) {
                    v.send = send;
                }
            }
            #[cfg(feature = "spatial")]
            Spatial(h, emitter, transmission) => {
                if let Some(v) = self.voice(h) {
                    v.emitter = Some(emitter);
                    v.transmission = transmission;
                }
            }
            #[cfg(feature = "spatial")]
            Shift(shift) => {
                if shift.listener {
                    self.mixer.bus.listener.position += shift.by;
                }
                for (slot, voice) in self.mixer.voices.iter_mut().enumerate() {
                    if let Some(emitter) = voice.emitter.as_mut().filter(|_| shift.contains(slot)) {
                        emitter.position += shift.by;
                    }
                }
            }
            #[cfg(feature = "hrtf")]
            Hrtf(enabled) => {
                self.mixer.bus.hrtf_enabled = enabled;
            }
        }
    }

    /// Pre-attach an HRTF [`crate::hrtf::Bank`] to every voice slot once at setup time so
    /// [`AudioCommand::Hrtf`] can toggle binaural rendering with zero audio-thread allocations.
    #[cfg(feature = "hrtf")]
    pub fn with_hrtf(mut self, bank: std::sync::Arc<crate::hrtf::Bank>) -> Self {
        for v in &mut self.mixer.voices {
            v.binaural = Some(crate::hrtf::Binaural::new(bank.clone()));
        }
        self
    }

    /// Drain queued commands and render into separate `dry` and `reverb_send` buses.
    pub fn render_with_sends(&mut self, dry: &mut [Frame], reverb_send: &mut [Frame]) {
        for _ in 0..self.commands.slots() {
            if let Ok(command) = self.commands.pop() {
                self.apply(command);
            }
        }
        self.mixer.render_with_sends(dry, reverb_send);
        for (slot, voice) in self.live.iter_mut().zip(&self.mixer.voices) {
            if !voice.playing
                && let Some(h) = *slot
                && self.finished.push(h).is_ok()
            {
                *slot = None;
            }
        }
    }
    pub fn render(&mut self, output: &mut [Frame]) {
        // Snapshot the command count: a busy producer can't starve the device.
        for _ in 0..self.commands.slots() {
            if let Ok(command) = self.commands.pop() {
                self.apply(command);
            }
        }
        self.mixer.render(output);
        for (slot, voice) in self.live.iter_mut().zip(&self.mixer.voices) {
            if !voice.playing
                && let Some(h) = *slot
                && self.finished.push(h).is_ok()
            {
                *slot = None;
            }
        }
    }
}
