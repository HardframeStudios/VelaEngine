//! Headphone rendering with diffuse-field equalized measurements. Embedded data:
//! Bill Gardner & Keith Martin, HRTF Measurements of a KEMAR Dummy-Head
//! Microphone, MIT Media Lab, 1994. Copyright 1994 MIT Media Laboratory.
//! Free use provided the authors are cited in research or commercial applications.
//! https://sound.media.mit.edu/resources/KEMAR.html (diffuse.zip, headerless
//! PCM16 stereo, prefixed by signed elevation and unsigned azimuth in degrees).
use crate::{Frame, Ramps, resample::Sinc};
use glam::Vec3;
use std::sync::{Arc, Weak};

/// How the measured directions cover listener space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage {
    /// Use each measured ear pair as recorded, including negative X.
    FullSphere,
    /// Reflect negative X onto the right hemisphere and exchange ears.
    MirroredRight,
}

pub struct Bank {
    pub rate: u32,
    pub taps: usize,
    pub coverage: Coverage,
    pub directions: Vec<Vec3>,
    pub impulses: Vec<Frame>,
}
impl Bank {
    /// Non-panicking constructor returning `None` for invalid device rates outside `1..=768000` Hz.
    pub fn try_measured(rate: u32, sinc: &Sinc) -> Option<Arc<Self>> {
        if !(1..=768000).contains(&rate) {
            return None;
        }
        Some(Self::measured(rate, sinc))
    }
    /// Prepare once per output rate and share across emitters.
    /// Panics for invalid device rates outside 1..=768000 Hz; prefer [`Self::try_measured`].
    pub fn measured(rate: u32, sinc: &Sinc) -> Arc<Self> {
        assert!((1..=768000).contains(&rate), "invalid device sample rate");
        let bytes = include_bytes!("diffuse.bin");
        let records = bytes.as_chunks::<514>().0;
        let taps = (128 * rate as usize).div_ceil(44100);
        let mut directions = Vec::with_capacity(records.len());
        let mut impulses = Vec::with_capacity(records.len() * taps);
        let step = 44100. / f64::from(rate);
        for record in records {
            let (y, r) = f32::from(record[0] as i8).to_radians().sin_cos();
            let (x, z) = f32::from(record[1]).to_radians().sin_cos();
            directions.push(Vec3::new(x * r, y, -z * r));
            let mut frames = [[0.; 2]; 128];
            for (frame, pcm) in frames.iter_mut().zip(record[2..].as_chunks::<4>().0) {
                let &[l, h, a, b] = pcm;
                *frame = [i16::from_le_bytes([l, h]), i16::from_le_bytes([a, b])]
                    .map(|v| f32::from(v) / 32768.);
            }
            impulses.extend((0..taps).map(|i| {
                sinc.sample(&frames, i as f64 * step, step, false)
                    .map(|x| x * step as f32)
            }));
        }
        Arc::new(Self {
            rate,
            taps,
            coverage: Coverage::MirroredRight,
            directions,
            impulses,
        })
    }
    pub fn valid_layout(&self) -> bool {
        self.rate > 0
            && self.taps > 0
            && !self.directions.is_empty()
            && self.directions.len().checked_mul(self.taps) == Some(self.impulses.len())
            && self
                .directions
                .iter()
                .all(|d| d.is_finite() && d.is_normalized())
            && self.impulses.iter().flatten().all(|v| v.is_finite())
    }
    pub fn nearest(&self, dir: Vec3) -> Measurement {
        let mirrored = self.coverage == Coverage::MirroredRight && dir.x < 0.;
        let axis = if mirrored {
            dir.with_x(-dir.x)
        } else if dir == Vec3::ZERO {
            Vec3::NEG_Z
        } else {
            dir
        };
        let mut best = f32::NEG_INFINITY;
        let mut best_idx = 0usize;
        let mut i = 0usize;
        let n = self.directions.len();
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
        {
            use std::arch::aarch64::*;
            // SAFETY: NEON enabled; `Vec3` is 3 tightly packed `f32`s (`size_of::<Vec3>() == 12`).
            const {
                assert!(size_of::<Vec3>() == 12);
            }
            unsafe {
                let ax = vdupq_n_f32(axis.x);
                let ay = vdupq_n_f32(axis.y);
                let az = vdupq_n_f32(axis.z);
                let ptr = self.directions.as_ptr().cast::<f32>();
                while i + 4 <= n {
                    let d = vld3q_f32(ptr.add(i * 3));
                    let dot = vfmaq_f32(vfmaq_f32(vmulq_f32(d.0, ax), d.1, ay), d.2, az);
                    if vmaxvq_f32(dot) > best {
                        let mut scores = [0.0f32; 4];
                        vst1q_f32(scores.as_mut_ptr(), dot);
                        for (lane, &score) in scores.iter().enumerate() {
                            if score > best {
                                best = score;
                                best_idx = i + lane;
                            }
                        }
                    }
                    i += 4;
                }
            }
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        {
            use std::arch::x86_64::*;
            // SAFETY: SSE2 is enabled; `i + 4 <= n` keeps all 4 Vec3 reads in bounds.
            unsafe {
                let ax = _mm_set1_ps(axis.x);
                let ay = _mm_set1_ps(axis.y);
                let az = _mm_set1_ps(axis.z);
                while i + 4 <= n {
                    let d0 = *self.directions.get_unchecked(i);
                    let d1 = *self.directions.get_unchecked(i + 1);
                    let d2 = *self.directions.get_unchecked(i + 2);
                    let d3 = *self.directions.get_unchecked(i + 3);
                    let dx = _mm_setr_ps(d0.x, d1.x, d2.x, d3.x);
                    let dy = _mm_setr_ps(d0.y, d1.y, d2.y, d3.y);
                    let dz = _mm_setr_ps(d0.z, d1.z, d2.z, d3.z);
                    let dot = _mm_add_ps(
                        _mm_add_ps(_mm_mul_ps(dx, ax), _mm_mul_ps(dy, ay)),
                        _mm_mul_ps(dz, az),
                    );
                    if _mm_movemask_ps(_mm_cmpgt_ps(dot, _mm_set1_ps(best))) != 0 {
                        let mut scores = [0.0f32; 4];
                        _mm_storeu_ps(scores.as_mut_ptr(), dot);
                        for (lane, &score) in scores.iter().enumerate() {
                            if score > best {
                                best = score;
                                best_idx = i + lane;
                            }
                        }
                    }
                    i += 4;
                }
            }
        }
        while i < n {
            // SAFETY: `i < n == self.directions.len()`.
            let score = unsafe { self.directions.get_unchecked(i) }.dot(axis);
            if score > best {
                best = score;
                best_idx = i;
            }
            i += 1;
        }
        Measurement {
            offset: best_idx * self.taps,
            mirrored,
        }
    }
    pub fn convolve(&self, key: Measurement, history: &[f32]) -> Frame {
        let Some(impulse) = self
            .impulses
            .get(key.offset..key.offset.saturating_add(self.taps))
        else {
            return [0.; 2];
        };
        let mut sum = crate::simd::dot(impulse, history);
        if key.mirrored {
            sum.swap(0, 1);
        }
        sum
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub struct Measurement {
    pub offset: usize,
    pub mirrored: bool,
}
pub struct Binaural {
    pub bank: Arc<Bank>,
    /// Keeps the prepared bank's allocation identity distinct even if `bank`
    /// is overwritten directly. No reference counting on the render path.
    pub prepared_bank: Weak<Bank>,
    pub history: Box<[f32]>,
    pub head: usize,
    pub direction: Option<Vec3>,
    pub pending: Option<Vec3>,
    pub current: Measurement,
    pub previous: Measurement,
    pub fade: usize,
    pub tail: usize,
    /// Whether the last block went through the filter; `None` if there was none to go on from.
    pub on: Option<bool>,
    /// Shares of the filtered and of the plain sound while the filter comes in or goes out.
    pub shares: Ramps,
    /// The delay line is empty and takes the first frame as its past, not silence.
    pub prime: bool,
}
impl Binaural {
    pub fn new(bank: Arc<Bank>) -> Self {
        Self {
            history: if bank.valid_layout() {
                vec![0.; bank.taps * 2].into_boxed_slice()
            } else {
                Box::default()
            },
            prepared_bank: Arc::downgrade(&bank),
            bank,
            head: 0,
            direction: None,
            pending: None,
            current: Default::default(),
            previous: Default::default(),
            fade: 0,
            tail: 0,
            on: None,
            shares: Ramps::default(),
            prime: false,
        }
    }
    /// Control thread only: allocate a fresh delay line, discarding any
    /// pending direction, crossfade and tail. Invalid banks leave us unchanged.
    pub fn replace_bank(&mut self, bank: Arc<Bank>) -> std::io::Result<()> {
        let next = Self::new(bank);
        if !next.ready() {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        *self = next;
        Ok(())
    }
    #[inline]
    pub fn ready(&self) -> bool {
        let taps = self.bank.taps;
        self.prepared_bank.as_ptr() == Arc::as_ptr(&self.bank)
            && taps > 0
            && taps.checked_mul(2) == Some(self.history.len())
            && self.head < taps
    }
    pub fn reset(&mut self) {
        self.history.fill(0.);
        self.head = 0;
        self.current = Measurement::default();
        self.previous = Measurement::default();
        self.direction = None;
        self.pending = None;
        self.fade = 0;
        self.tail = 0;
        self.on = None;
        self.shares = Ramps::default();
        self.prime = false;
    }
    /// Shares of the filtered and of the plain sound at rest.
    #[inline]
    pub fn shares_at(on: bool) -> Frame {
        if on { [1., 0.] } else { [0., 1.] }
    }
    /// Prepare for a block at `rate`, with or without a direction. False if the block does not
    /// need the filter: one that has just lost its direction still does, until it has faded out.
    pub fn turn(&mut self, direction: Option<Vec3>, rate: u32) -> bool {
        let on = direction.is_some();
        if let Some(was) = self.on.replace(on)
            && was != on
        {
            self.shares
                .retarget((Self::shares_at(was), 0.), Self::shares_at(on), 0.);
            self.prime |= on && self.direction.is_none();
        }
        let usable = self.ready() && self.bank.rate == rate;
        if let Some(direction) = direction {
            self.aim(direction);
        } else if self.direction.is_some() && !(usable && self.shares.gain_left > 0) {
            // Clear once on valid bypass, including the stereo fast path.
            self.reset();
            self.on = Some(false);
        }
        usable && self.direction.is_some()
    }
    /// The whole sound goes through the filter.
    #[inline]
    pub fn steady(&self) -> bool {
        self.shares.gain_left == 0 && self.on != Some(false)
    }
    /// The next frame of the voice, filtered as far as the filter is in.
    #[inline(always)]
    pub fn render(&mut self, frame: Frame) -> Frame {
        if self.steady() {
            // A voice with a direction is mono already.
            return self.process(frame[0]);
        }
        self.render_fading(frame)
    }
    /// [`Self::render`] while the filter comes in or goes out, and after it went out.
    #[inline(never)]
    pub fn render_fading(&mut self, frame: Frame) -> Frame {
        if self.shares.gain_left == 0 {
            return frame;
        }
        let mono = frame[0].midpoint(frame[1]);
        if std::mem::take(&mut self.prime) && mono.is_finite() {
            self.history.fill(mono);
        }
        let filtered = self.process(mono);
        self.shares.gain_left -= 1;
        let [wet, dry] = self.shares.gain(Self::shares_at(self.on != Some(false)));
        std::array::from_fn(|i| filtered[i] * wet + frame[i] * dry)
    }
    /// Finish the current 5 ms crossfade before retargeting the FIR pair.
    pub fn aim(&mut self, direction: Vec3) {
        if !self.ready() {
            self.reset();
            return;
        }
        if self.fade > 0 {
            self.pending = (self.direction != Some(direction)).then_some(direction);
            return;
        }
        if self.direction == Some(direction) {
            return;
        }
        let next = self.bank.nearest(direction);
        if next != self.current && self.direction.is_some() {
            self.previous = self.current;
            self.fade = (self.bank.rate / 200) as usize;
        }
        self.current = next;
        self.direction = Some(direction);
    }
    #[inline]
    pub fn process(&mut self, sample: f32) -> Frame {
        if !self.ready() {
            self.reset();
            return [0.; 2];
        }
        let n = self.bank.taps;
        if self.head == 0 {
            self.head = n;
        }
        self.head -= 1;
        // Mirrored delay line keeps each FIR window contiguous even across wrap.
        let sample = if sample.is_finite() { sample } else { 0. };
        self.history[self.head] = sample;
        self.history[self.head + n] = sample;
        let window = &self.history[self.head..self.head + n];
        let next = self.bank.convolve(self.current, window);
        if self.fade == 0 {
            return next;
        }
        let old = self.bank.convolve(self.previous, window);
        let t = self.fade as f64 / f64::from(self.bank.rate / 200);
        self.fade -= 1;
        if self.fade == 0
            && let Some(direction) = self.pending.take()
        {
            self.aim(direction);
        }
        // Opposite finite endpoints can differ by more than f32::MAX.
        std::array::from_fn(|i| {
            let end = f64::from(next[i]);
            (end + (f64::from(old[i]) - end) * t) as f32
        })
    }
}
