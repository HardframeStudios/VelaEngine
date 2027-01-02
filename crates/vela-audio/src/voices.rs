//! Bounded resident playback. Prepare the clip bank and both SPSC queues on
//! the game thread. Only small value commands cross the callback boundary.
use crate::{Bus, Clip, Frame, MixParams, Mixer, Ramps, SendGain, Voice};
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
    /// Voices without a place in the budget, with those that lost it just now and ramp down.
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
/// As many voices as fit in the reserved budget ramp down in a block after losing their place.
/// Should more do, which takes blocks shorter than the ramp, the rest stop at once.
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

    /// Keep the best `limit` candidates. The others go on without sound from here on.
    pub fn prune(&mut self, voices: &mut [Voice], frames: usize, rate: u32, limit: usize) {
        self.prune_with(voices, limit, |voice, params| {
            voice.release_left = 0;
            voice.lose_place(frames, rate, params, |_, _, _| ());
        });
    }

    /// Keep the best `limit` candidates and hand the others to `lose`.
    pub fn prune_with(
        &mut self,
        voices: &mut [Voice],
        limit: usize,
        mut lose: impl FnMut(&mut Voice, MixParams),
    ) {
        if self.candidates.len() <= limit {
            return;
        }
        self.candidates
            .select_nth_unstable_by_key(limit, |c| Reverse(c.rank));
        self.stats.virtualized += self.candidates.len() - limit;
        for c in self.candidates.drain(limit..) {
            lose(&mut voices[c.slot], c.params);
        }
    }

    pub fn mix(&mut self, voices: &mut [Voice], output: &mut [Frame], bus: &Bus) {
        self.stats = VoiceStats::default();
        self.candidates.clear();
        if output.is_empty() || bus.rate == 0 {
            return;
        }
        // Raising the budget beyond the reserved maximum requires a new
        // VoiceBudget on the control thread, never a reserve in the callback.
        let limit = self.limit.min(self.candidates.capacity() / 2);
        let frames = output.len();
        let mut tails = self.candidates.capacity() / 2;
        let mut lose = |voice: &mut Voice, params| {
            if voice.release_left == 0 {
                voice.go_virtual(frames, bus.rate, params);
                return;
            }
            voice.take_tail(&mut tails);
            voice.lose_place(frames, bus.rate, params, |voice, frames, params| {
                voice.mix_prepared(&mut output[..frames], bus, params);
            });
        };
        for slot in 0..voices.len() {
            let voice = &mut voices[slot];
            let Some(params) = voice.prepare(bus) else {
                voice.release_left = 0;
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
            let quiet = peak <= self.threshold.max(0.);
            if limit == 0 || quiet {
                if quiet {
                    voice.release_left = 0;
                }
                lose(voice, params);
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
                    self.prune_with(voices, limit, &mut lose);
                }
            }
        }
        self.prune_with(voices, limit, &mut lose);
        self.stats.audible = self.candidates.len();
        for c in &self.candidates {
            let voice = &mut voices[c.slot];
            voice.take_place(bus.rate);
            voice.mix_prepared(output, bus, c.params);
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
        let mut tails = self.candidates.capacity() / 2;
        let mut lose = |voice: &mut Voice, params| {
            if voice.release_left == 0 {
                voice.go_virtual(len, bus.rate, params);
                return;
            }
            voice.take_tail(&mut tails);
            voice.lose_place(len, bus.rate, params, |voice, frames, params| {
                let send = voice.sanitized_send();
                let (dry, rev) = (&mut dry[..frames], &mut reverb_send[..frames]);
                voice.mix_sends_prepared(dry, rev, bus, params, send);
            });
        };
        for slot in 0..voices.len() {
            let voice = &mut voices[slot];
            let Some(params) = voice.prepare(bus) else {
                voice.release_left = 0;
                continue;
            };
            let send_target = voice.retarget_send();
            let mut send_scale = send_target[0].abs().max(send_target[1].abs());
            if voice.send_ramps.gain_left > 0 {
                let [a, b] = voice.send_ramps.gain(send_target);
                send_scale = send_scale.max(a.abs()).max(b.abs());
            }
            let [l, r] = params.target;
            let mut peak = l.abs().max(r.abs()) * send_scale;
            if voice.ramps.gain_left > 0 {
                let [a, b] = voice.ramps.gain(params.target);
                peak = peak.max(a.abs().max(b.abs()) * send_scale);
            }
            let quiet = peak <= self.threshold.max(0.);
            if limit == 0 || quiet {
                if quiet {
                    voice.release_left = 0;
                }
                lose(voice, params);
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
                    self.prune_with(voices, limit, &mut lose);
                }
            }
        }
        self.prune_with(voices, limit, &mut lose);
        self.stats.audible = self.candidates.len();
        for c in &self.candidates {
            let voice = &mut voices[c.slot];
            let target = voice.sanitized_send();
            voice.take_place(bus.rate);
            voice.mix_sends_prepared(
                &mut dry[..len],
                &mut reverb_send[..len],
                bus,
                c.params,
                target,
            );
        }
    }
}

impl Voice {
    /// Take one of the `tails` left in this block to ramp down in. Without one the voice stops at
    /// once.
    #[inline]
    pub fn take_tail(&mut self, tails: &mut usize) {
        if self.release_left > 0 {
            match tails.checked_sub(1) {
                Some(left) => *tails = left,
                None => self.release_left = 0,
            }
        }
    }

    /// Go on without sound. A voice that sounded in the last block first ramps down through
    /// `render`, which gets the frames and the controls of the ramp.
    #[inline]
    pub fn lose_place(
        &mut self,
        frames: usize,
        rate: u32,
        params: MixParams,
        render: impl FnOnce(&mut Self, usize, MixParams),
    ) {
        let ramp = frames.min(usize::from(self.release_left));
        if ramp > 0 {
            let released = self.release(params);
            render(self, ramp, released);
            self.release_left -= ramp as u8;
        }
        if self.release_left == 0 {
            self.go_virtual(frames - ramp, rate, params);
        }
    }

    /// Go on without sound in the rest of the block, with no ramp left.
    #[inline]
    pub fn go_virtual(&mut self, frames: usize, rate: u32, params: MixParams) {
        self.virtualized = true;
        if self.playing {
            self.advance_virtual(frames, rate, params);
        }
    }

    /// Ramp down from the gain of the next frame to silence in the [`Voice::release_left`] frames.
    /// A voice that gets its place back before the end ramps up from the gain reached by then.
    #[cold]
    pub fn release(&mut self, params: MixParams) -> MixParams {
        let target = [0.; 2];
        // The ramp may have begun in the last block: keep its slope instead of starting over.
        let scale = Ramps::FRAMES as f32 / f32::from(self.release_left);
        let gain = self.ramps.gain(params.target);
        self.ramps.gain_from = gain.map(|gain| (gain * scale).clamp(f32::MIN, f32::MAX));
        self.ramps.gain_left = u32::from(self.release_left);
        self.previous = Some((target, params.ticks));
        MixParams { target, ..params }
    }

    /// Sound in this block. A voice that went on without a place ramps up from silence.
    /// Below 8 kHz, the rate of no device, voices change places at once: the ramp would be heard.
    #[inline]
    pub fn take_place(&mut self, rate: u32) {
        let ramp = if rate < 8_000 { 0 } else { Ramps::FRAMES };
        self.release_left = ramp as u8;
        if std::mem::take(&mut self.virtualized) && ramp > 0 {
            self.ramps.gain_from = [0.; 2];
            self.ramps.gain_left = ramp;
        }
    }

    /// No sample reads, convolution or resampling. Only the short pitch ramp
    /// needs individual increments; the steady span is one phase advance.
    pub fn advance_virtual(&mut self, frames: usize, rate: u32, params: MixParams) {
        let period = self.clip.frame_count() as f64 * f64::from(rate);
        if period == 0. || frames == 0 {
            return;
        }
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
        let decay = frames.min(u32::MAX as usize) as u32;
        self.ramps.gain_left = self.ramps.gain_left.saturating_sub(decay);
        self.send_ramps.gain_left = self.send_ramps.gain_left.saturating_sub(decay);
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
            self.playing = phase < period;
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
    /// Atomically translate the listener and all live spatial emitters by `delta` on floating-origin rebase.
    #[cfg(feature = "spatial")]
    ShiftOrigin(glam::Vec3),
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
            ShiftOrigin(delta) => {
                if delta.is_finite() {
                    self.mixer.bus.listener.position += delta;
                    for (live, v) in self.live.iter().zip(&mut self.mixer.voices) {
                        if live.is_some()
                            && let Some(emitter) = &mut v.emitter
                        {
                            emitter.position += delta;
                        }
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
