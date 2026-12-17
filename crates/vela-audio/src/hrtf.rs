//! Headphone rendering with diffuse-field equalized measurements. Embedded data:
//! Bill Gardner & Keith Martin, HRTF Measurements of a KEMAR Dummy-Head
//! Microphone, MIT Media Lab, 1994. Copyright 1994 MIT Media Laboratory.
//! Free use provided the authors are cited in research or commercial applications.
//! https://sound.media.mit.edu/resources/KEMAR.html (diffuse.zip, headerless
//! PCM16 stereo, prefixed by signed elevation and unsigned azimuth in degrees).
use crate::{Frame, resample::Sinc};
use glam::Vec3;
use std::sync::Arc;

pub struct Bank {
    pub rate: u32,
    pub taps: usize,
    pub directions: Vec<Vec3>,
    pub impulses: Vec<Frame>,
}
impl Bank {
    /// Prepare once per output rate and share across emitters.
    /// Panics for invalid device rates outside 1..=768000 Hz.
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
            directions,
            impulses,
        })
    }
    pub fn nearest(&self, dir: Vec3) -> Measurement {
        let mirrored = dir.x < 0.;
        let axis = if dir == Vec3::ZERO {
            Vec3::NEG_Z
        } else {
            dir.with_x(dir.x.abs())
        };
        let mut best = f32::NEG_INFINITY;
        let mut offset = 0;
        for (i, &d) in self.directions.iter().enumerate() {
            let score = d.dot(axis);
            if score > best {
                best = score;
                offset = i * self.taps;
            }
        }
        Measurement { offset, mirrored }
    }
    pub fn convolve(&self, key: Measurement, history: &[f32]) -> Frame {
        let mut sum = crate::simd::dot(&self.impulses[key.offset..key.offset + self.taps], history);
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
    pub history: Box<[f32]>,
    pub head: usize,
    pub direction: Option<Vec3>,
    pub pending: Option<Vec3>,
    pub current: Measurement,
    pub previous: Measurement,
    pub fade: usize,
    pub tail: usize,
}
impl Binaural {
    pub fn new(bank: Arc<Bank>) -> Self {
        Self {
            history: vec![0.; bank.taps * 2].into_boxed_slice(),
            bank,
            head: 0,
            direction: None,
            pending: None,
            current: Default::default(),
            previous: Default::default(),
            fade: 0,
            tail: 0,
        }
    }
    pub fn reset(&mut self) {
        self.history.fill(0.);
        self.direction = None;
        self.pending = None;
        self.fade = 0;
        self.tail = 0;
    }
    /// Finish the current 5 ms crossfade before retargeting the FIR pair.
    pub fn aim(&mut self, direction: Vec3) {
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
        let n = self.bank.taps;
        if self.head == 0 {
            self.head = n;
        }
        self.head -= 1;
        // Mirrored delay line keeps each FIR window contiguous even across wrap.
        self.history[self.head] = sample;
        self.history[self.head + n] = sample;
        let window = &self.history[self.head..self.head + n];
        let next = self.bank.convolve(self.current, window);
        if self.fade == 0 {
            return next;
        }
        let old = self.bank.convolve(self.previous, window);
        let t = self.fade as f32 / (self.bank.rate / 200) as f32;
        self.fade -= 1;
        if self.fade == 0
            && let Some(direction) = self.pending.take()
        {
            self.aim(direction);
        }
        std::array::from_fn(|i| next[i] + (old[i] - next[i]) * t)
    }
}
