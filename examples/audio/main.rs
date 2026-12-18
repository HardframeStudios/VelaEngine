//! Echo Labyrinth — cargo run --release --example audio --features audio-demo
//! Click a material, then an interior wall to paint. Right-click a panel to sample.
//! U: fill panels, M: mixed reset, A/T: absorption/transmission, F: pulse frequency.
//! V: show direction of smoothed acoustic power at the panel probes.
//! [ ]: halve/double selected surface mass, -/=: adjust its backed absorption.
//! Backspace: sealed concrete challenge. Reach the probe in <75 ms with <=2 gates.
//! 1/2/3: toggle gate, D: all. Left/right click in air moves source/probe.
//! H: dry binaural, Space: freeze, R: replay.
//! --output file.ppm --tick 950 --gates 13 --walls glass --frequency 195
//! --walls mixed|classic|<material>, --sealed and --no-absorption work live too.
//! --music file.ogg streams a soundtrack with the matching audio-* codec.
//! --benchmark --save measures the renderer and finite-difference solver.
//! The window redraws uncapped; --vsync paces it to the display.
pub mod bench;
pub mod flow;
pub mod materials;
pub mod maze;
#[path = "../garden_sim/report.rs"]
pub mod report;
pub mod view;
pub mod window;
use anyhow::{Context, Result, ensure};
use materials::Walls;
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
pub const SIZE: [usize; 2] = [1512, 800];

pub struct Lab {
    pub room: Room,
    pub source: [usize; 2],
    pub probe: [usize; 2],
    pub gates: [bool; 3],
    pub pickup_ms: Option<f32>,
    pub peak: f32,
    pub walls: Walls,
    pub pointer: Option<[usize; 2]>,
    pub flow: Vec<flow::Flow>,
    pub show_flow: bool,
    pub dry: bool,
    pub history: Vec<f32>,
    pub recording: Vec<[f32; 2]>,
    pub elapsed_ms: f32,
    pub mixer: Mixer,
    pub bank: Arc<Bank>,
    pub playback: Vec<[f32; 2]>,
    pub tx: Option<Producer<[f32; 2]>>,
    pub pending_play: bool,
    pub limited: bool,
}
impl Lab {
    pub fn new(
        rate: u32,
        tx: Option<Producer<[f32; 2]>>,
        gates: [bool; 3],
        walls: Walls,
    ) -> Result<Self> {
        let room = Room::new(W, H, DX, 343.).context("invalid room")?;
        let mixer = Mixer::new(rate, 1);
        let bank = Bank::measured(rate, mixer.bus.sinc);
        let mut lab = Self {
            room,
            source: maze::SOURCE,
            probe: maze::PROBE,
            gates,
            pickup_ms: None,
            peak: 0.,
            walls,
            pointer: None,
            flow: Vec::with_capacity(maze::PLAN.len() * maze::PLAN[0].len() / 2),
            show_flow: true,
            dry: false,
            history: Vec::with_capacity(W * H * STEPS / STRIDE),
            recording: Vec::with_capacity(STEPS),
            elapsed_ms: 0.,
            mixer,
            bank,
            playback: vec![[0.; 2]; rate as usize / 5],
            tx,
            pending_play: false,
            limited: false,
        };
        lab.simulate();
        Ok(lab)
    }
    pub fn receivers(&self) -> [[usize; 2]; 2] {
        let [x, y] = self.probe;
        [[x.saturating_sub(2), y], [x + 2, y]]
    }
    pub fn simulate(&mut self) {
        let start = Instant::now();
        self.layout();
        self.prepare_flow();
        let smoothing = 1. - (-self.room.dt * f32::from(self.walls.hz)).exp();
        self.history.clear();
        self.recording.clear();
        let ears = self.receivers().map(|p| self.room.index(p));
        for i in 0..STEPS {
            self.room.step(
                self.source,
                pulse(i as f32 * self.room.dt, f32::from(self.walls.hz)),
            );
            for flow in &mut self.flow {
                flow.sample(&self.room, i, smoothing);
            }
            if i % STRIDE == 0 {
                self.history.extend_from_slice(&self.room.pressure);
            }
            self.recording
                .push(ears.map(|ear| ear.map_or(0., |e| self.room.pressure[e])));
        }
        self.pickup_ms = self
            .recording
            .iter()
            .position(|pair| pair.iter().any(|v| v.abs() >= maze::PICKUP))
            .map(|i| i as f32 * self.room.dt * 1000.);
        self.peak = self
            .recording
            .as_flattened()
            .iter()
            .fold(0.0f32, |peak, v| peak.max(v.abs()));
        self.elapsed_ms = start.elapsed().as_secs_f32() * 1000.;
        self.monitor();
    }
    pub fn monitor(&mut self) {
        let rate = self.room.dt.recip().round() as u32;
        let voice = if self.dry {
            let delta = Vec3::new(
                self.source[0] as f32 - self.probe[0] as f32,
                0.,
                self.source[1] as f32 - self.probe[1] as f32,
            ) * DX;
            let mut v = Voice::new(Clip::new(
                rate,
                (0..STEPS)
                    .map(|i| [pulse(i as f32 * self.room.dt, f32::from(self.walls.hz)); 2])
                    .collect::<Vec<_>>(),
            ))
            .at(delta);
            v.binaural = Some(Binaural::new(self.bank.clone()));
            v.gain = 2.8;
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
            // The long path through the maze is many dB quieter than a
            // direct source. Keep fixed gain across gate combinations.
            let mut v = Voice::new(Clip::new(rate, frames));
            v.gain = 128.;
            v
        };
        self.mixer.voices.clear();
        self.mixer.voices.push(voice);
        self.mixer.render(&mut self.playback);
        // Fixed calibration across scenes. Only limit loud near-field peaks,
        // linking ears so the interaural level difference survives overload.
        self.limited = false;
        for pair in &mut self.playback {
            let peak = pair[0].abs().max(pair[1].abs());
            if peak > 0.6 {
                self.limited = true;
                let gain = (0.6 + 0.15 * ((peak - 0.6) / 0.15).tanh()) / peak;
                *pair = pair.map(|s| s * gain);
            }
        }
        self.play();
    }
    pub fn play(&mut self) {
        self.pending_play = self.tx.is_some();
        self.flush_playback();
    }
    /// Coalesce rapid edits into the latest response while a pulse is playing.
    pub fn flush_playback(&mut self) {
        if self.pending_play
            && let Some(tx) = &mut self.tx
        {
            self.pending_play = tx.push_entire_slice(&self.playback).is_err();
        }
    }
}
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut benchmark, mut save, mut output, mut tick, mut music, mut frames) =
        (false, false, None, 950usize, None, None);
    let mut gates = [false; 3];
    let mut walls = Walls::default();
    let (mut sealed, mut vsync) = (false, false);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--benchmark" => benchmark = true,
            "--gates" => {
                for g in args
                    .next()
                    .context("expected gate numbers, e.g. 13")?
                    .bytes()
                {
                    ensure!((b'1'..=b'3').contains(&g), "gates are numbered 1, 2, 3");
                    gates[usize::from(g - b'1')] = true;
                }
            }
            "--sealed" => sealed = true,
            "--no-absorption" => walls.absorb = false,
            "--frequency" => {
                walls.hz = args.next().context("expected pulse frequency")?.parse()?;
                ensure!(
                    matches!(walls.hz, 195 | 390 | 585),
                    "expected 195, 390 or 585 Hz"
                );
            }
            "--walls" => {
                let name = args.next().context("expected wall preset")?;
                let preset = match name.as_str() {
                    "mixed" => Walls::default(),
                    "classic" => Walls::classic(),
                    _ => {
                        let id = materials::PRESETS.iter().position(|m| m.name.eq_ignore_ascii_case(&name))
                            .context("expected mixed, classic, concrete, brick, glass, plywood, curtain or felt")?;
                        let mut preset = Walls::default();
                        preset.paint_all(Some(id));
                        preset.brush = id;
                        preset
                    }
                };
                walls = Walls {
                    hz: walls.hz,
                    absorb: walls.absorb,
                    ..preset
                };
            }
            "--save" => save = true,
            "--vsync" => vsync = true,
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
    walls.transmit &= !sealed;
    if let Some(path) = output {
        ensure!(tick < STEPS, "tick out of range");
        let lab = Lab::new(48000, None, gates, walls)?;
        println!(
            "Panels: {} links, {} Hz, pickup: {:?} ms, peak: {:.9}, solved: {}",
            lab.room.panels.len(),
            walls.hz,
            lab.pickup_ms,
            lab.peak,
            lab.solved()
        );
        ensure!(
            lab.peak.is_finite()
                && lab.peak > 0.
                && lab.playback.iter().flatten().all(|v| v.is_finite()),
            "invalid receiver"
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
    window::run(music, frames, vsync, gates, walls)
}
