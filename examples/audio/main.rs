//! Sounding Rooms — cargo run --release --example audio --features audio-demo
//! Click to move the source, right-click to move the stereo probe. D: door,
//! A: absorption, H: compare with dry binaural, Space: freeze, R: replay.
//! --output file.ppm --tick 400 renders without a window or device.
//! --music file.ogg streams a soundtrack with the matching audio-* codec.
//! --benchmark --save measures the renderer and finite-difference solver.
pub mod bench;
#[path = "../garden_sim/report.rs"]
pub mod report;
pub mod view;
pub mod window;
use anyhow::{Context, Result, ensure};
use std::{sync::Arc, time::Instant};
use vela::{
    audio::{
        Clip, Mixer, Voice,
        hrtf::{Bank, Binaural},
        room::{Room, pulse},
        stream::{Music, Producer},
    },
    glam::Vec3,
};

pub const W: usize = 288;
pub const H: usize = 144;
pub const DX: f32 = 0.04;
pub const STEPS: usize = 1920;
pub const STRIDE: usize = 5;
pub const FREQUENCY: f32 = 390.;
pub const SIZE: [usize; 2] = [1200, 800];

pub struct Lab {
    pub room: Room,
    pub source: [usize; 2],
    pub probe: [usize; 2],
    pub door: bool,
    pub soft: bool,
    pub dry: bool,
    pub history: Vec<f32>,
    pub recording: Vec<[f32; 2]>,
    pub elapsed_ms: f32,
    pub mixer: Mixer,
    pub bank: Arc<Bank>,
    pub playback: Vec<[f32; 2]>,
    pub tx: Option<Producer<[f32; 2]>>,
}
impl Lab {
    pub fn new(rate: u32, tx: Option<Producer<[f32; 2]>>) -> Result<Self> {
        let room = Room::new(W, H, DX, 343.).context("invalid room")?;
        let mixer = Mixer::new(rate, 1);
        let bank = Bank::measured(rate, mixer.bus.sinc);
        let mut lab = Self {
            room,
            source: [61, 40],
            probe: [222, 85],
            door: true,
            soft: false,
            dry: false,
            history: Vec::with_capacity(W * H * STEPS / STRIDE),
            recording: Vec::with_capacity(STEPS),
            elapsed_ms: 0.,
            mixer,
            bank,
            playback: vec![[0.; 2]; rate as usize / 5],
            tx,
        };
        lab.simulate();
        Ok(lab)
    }
    pub fn layout(&mut self) {
        for (i, wall) in self.room.walls.iter_mut().enumerate() {
            let (x, y) = (i % W, i / W);
            let border = x < 2 || y < 2 || x >= W - 2 || y >= H - 2;
            let partition = (129..133).contains(&x) && (!self.door || !(55..84).contains(&y));
            let baffle = (61..91).contains(&x) && (90..94).contains(&y);
            let pillar = (x as isize - 197).pow(2) + (y as isize - 44).pow(2) <= 100;
            *wall = (border || partition || baffle || pillar).then_some(if self.soft {
                0.85
            } else {
                0.12
            });
        }
        self.room.prepare();
    }
    pub fn receivers(&self) -> [[usize; 2]; 2] {
        let [x, y] = self.probe;
        [[x.saturating_sub(2), y], [x + 2, y]]
    }
    pub fn simulate(&mut self) {
        let start = Instant::now();
        self.layout();
        self.history.clear();
        self.recording.clear();
        let ears = self.receivers().map(|p| self.room.index(p));
        for i in 0..STEPS {
            self.room
                .step(self.source, pulse(i as f32 * self.room.dt, FREQUENCY));
            if i % STRIDE == 0 {
                self.history.extend_from_slice(&self.room.pressure);
            }
            self.recording
                .push(ears.map(|ear| ear.map_or(0., |e| self.room.pressure[e])));
        }
        self.elapsed_ms = start.elapsed().as_secs_f32() * 1000.;
        self.monitor();
    }
    pub fn monitor(&mut self) {
        let rate = self.room.dt.recip().round() as u32;
        let mut voice = if self.dry {
            let delta = Vec3::new(
                self.source[0] as f32 - self.probe[0] as f32,
                0.,
                self.source[1] as f32 - self.probe[1] as f32,
            ) * DX;
            let mut v = Voice::new(Clip::new(
                rate,
                (0..STEPS)
                    .map(|i| [pulse(i as f32 * self.room.dt, FREQUENCY); 2])
                    .collect::<Vec<_>>(),
            ))
            .at(delta);
            v.binaural = Some(Binaural::new(self.bank.clone()));
            v.gain = 0.7;
            v
        } else {
            let frames = self
                .recording
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let fade = ((STEPS - i) as f32 / 180.).min(1.);
                    p.map(|x| x * fade)
                })
                .collect::<Vec<_>>();
            Voice::new(Clip::new(rate, frames))
        };
        // Fixed monitoring gain preserves relative room levels. Reduce only
        // when close probes would clip, leaving headroom for music.
        voice.gain *= 4.;
        self.mixer.voices.clear();
        self.mixer.voices.push(voice);
        self.mixer.render(&mut self.playback);
        let peak = self
            .playback
            .as_flattened()
            .iter()
            .fold(0.0f32, |v, s| v.max(s.abs()));
        if peak > 0.75 {
            for s in self.playback.as_flattened_mut() {
                *s *= 0.75 / peak;
            }
        }
        self.play();
    }
    pub fn play(&mut self) {
        if let Some(tx) = &mut self.tx
            && tx.slots() >= self.playback.len()
        {
            for &p in &self.playback {
                let _ = tx.push(p);
            }
        }
    }
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut benchmark, mut save, mut output, mut tick, mut music, mut frames) =
        (false, false, None, 400usize, None, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--benchmark" => benchmark = true,
            "--save" => save = true,
            "--output" => output = Some(args.next().context("expected PPM path")?),
            "--music" => music = Some(args.next().context("expected music path")?),
            "--tick" => tick = args.next().context("expected tick")?.parse()?,
            "--frames" => frames = Some(args.next().context("expected frames")?.parse()?),
            _ => anyhow::bail!("unknown option {arg}"),
        }
    }
    if benchmark {
        return bench::run(save);
    }
    if let Some(path) = output {
        ensure!(tick < STEPS, "tick out of range");
        let lab = Lab::new(48000, None)?;
        ensure!(
            lab.playback.iter().flatten().any(|v| v.abs() > 1e-5),
            "silent receiver"
        );
        let mut image = vec![0; SIZE[0] * SIZE[1]];
        view::draw(&lab, tick, 0., true, &mut image);
        let mut bytes = Vec::with_capacity(32 + image.len() * 3);
        bytes.extend_from_slice(format!("P6\n{} {}\n255\n", SIZE[0], SIZE[1]).as_bytes());
        for pixel in image {
            bytes.extend_from_slice(&pixel.to_be_bytes()[1..]);
        }
        std::fs::write(path, bytes)?;
        return Ok(());
    }
    ensure!(frames != Some(0), "expected positive frame count");
    window::run(music, frames)
}
