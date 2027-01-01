//! Single in-flight prediction. The render thread never reads a pipe or
//! waits for the worker after startup. The same backing store makes the trip
//! every time, even when rendering is slower than inference.
use super::protocol::{self, Controls, Layout, Update, View};
use crate::outdoor_fields::Worker;
use anyhow::{Context, Result, ensure};
use std::{
    fmt::Write as _,
    io::{Read, Write},
    sync::mpsc::{self, Receiver, SyncSender, TryRecvError},
    time::Duration,
};
use vela::time::Instant;

/// Startup may compile the model, but an already warm worker must respond
/// within seconds. A completed result always wins over the deadline.
pub const LIVE_TIMEOUT: Duration = Duration::from_secs(10);

pub struct Frame {
    pub layout: Layout,
    pub update: Update,
    pub target: &'static str,
    pub data: Vec<u8>,
    pub model_ms: f64,
    pub round_trip_ms: f64,
}

impl Frame {
    pub fn read(&mut self, source: &mut impl Read) -> Result<()> {
        let mut timing = [0; 8];
        source.read_exact(&mut timing)?;
        self.model_ms = f64::from_le_bytes(timing);
        ensure!(
            self.model_ms.is_finite() && self.model_ms >= 0.,
            "invalid ORT timing"
        );
        source.read_exact(&mut self.data[self.update.bytes(self.layout)])?;
        Ok(())
    }
}

pub struct Control {
    pub update: Update,
    pub weather: Controls,
    pub view: View,
}

pub struct Link {
    pub worker: Worker,
    pub requests: SyncSender<(Control, Vec<u8>)>,
    pub results: Receiver<Result<Frame>>,
    pub idle: Option<Vec<u8>>,
    /// The requested ORT endpoint, not an estimate of hardware utilization.
    pub target: &'static str,
    pub pass: &'static str,
    pub status: String,
    pub since: Instant,
    pub pending_since: Option<Instant>,
    pub updates: u32,
    pub model_ms: f64,
}

impl Link {
    pub fn open(path: &str, preset: u32, view: View) -> Result<(Self, Frame)> {
        let mut worker = Worker::launch(path, "--weather-stream")?;
        let mut input = worker.0.stdin.take().context("missing weather input")?;
        let mut output = worker.0.stdout.take().context("missing weather output")?;
        let (requests, incoming) = mpsc::sync_channel::<(Control, Vec<u8>)>(1);
        let (replies, results) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("weather bridge".into())
            .spawn(move || {
                let mut serve = || -> Result<()> {
                    let mut tag = [0; 4];
                    output.read_exact(&mut tag)?;
                    let target = match tag {
                        protocol::NPU => "NPU",
                        protocol::GPU => "GPU",
                        protocol::CPU => "CPU",
                        _ => anyhow::bail!("unexpected weather stream; rebuild vela-npu"),
                    };
                    let layout = Layout::read(&mut output, preset)?;
                    if layout.transport {
                        input.write_all(view.as_flattened())?;
                    }
                    let mut data = vec![0; layout.bytes()];
                    let mut update = Update::Full;
                    let mut start = Instant::now();
                    loop {
                        let mut frame = Frame {
                            layout,
                            update,
                            target,
                            data,
                            model_ms: 0.,
                            round_trip_ms: 0.,
                        };
                        frame.read(&mut output)?;
                        frame.round_trip_ms = start.elapsed().as_secs_f64() * 1e3;
                        replies.send(Ok(frame)).context("weather closed")?;
                        let Ok((command, returned)) = incoming.recv() else {
                            return Ok(());
                        };
                        data = returned;
                        start = Instant::now();
                        update = command.update;
                        if layout.split {
                            input.write_all(&[update as u8])?;
                        }
                        if update == Update::Full {
                            input.write_all(command.weather.as_flattened())?;
                        }
                        if layout.transport {
                            input.write_all(command.view.as_flattened())?;
                        }
                    }
                };
                if let Err(error) = serve() {
                    let _ = replies.send(Err(error));
                }
            })?;
        let initial = results.recv_timeout(Duration::from_secs(60))??;
        let mut status = String::with_capacity(40);
        let pass = if initial.layout.transport {
            "LIGHT"
        } else {
            "ORT"
        };
        write!(status, "{pass}/{}  READY", initial.target)?;
        Ok((
            Self {
                worker,
                requests,
                results,
                idle: None,
                target: initial.target,
                pass,
                status,
                since: Instant::now(),
                pending_since: None,
                updates: 0,
                model_ms: 0.,
            },
            initial,
        ))
    }

    pub fn receive(&mut self) -> Result<Option<Frame>> {
        let frame = match self.results.try_recv() {
            Ok(result) => {
                let frame = result.context("receiving live weather")?;
                self.pending_since = None;
                self.updates += 1;
                self.model_ms += frame.model_ms;
                Some(frame)
            }
            Err(TryRecvError::Empty) => None,
            Err(error) => return Err(error.into()),
        };
        // Use real time, not the clamped animation delta. Count only completed
        // maps received by the renderer, and exclude the startup prediction.
        let elapsed = self.since.elapsed().as_secs_f64();
        if elapsed >= 1.0 {
            if let Some(status) = self.worker.0.try_wait()? {
                anyhow::bail!("weather worker exited: {status}");
            }
            if let Some(start) = self.pending_since {
                ensure!(
                    start.elapsed() < LIVE_TIMEOUT,
                    "weather prediction timed out"
                );
            }
            let hz = f64::from(self.updates) / elapsed;
            self.status.clear();
            write!(self.status, "{}/{}  {hz:.1} HZ", self.pass, self.target)?;
            if self.updates > 0 {
                write!(
                    self.status,
                    "  {:.1} MS",
                    self.model_ms / f64::from(self.updates)
                )?;
            }
            self.updates = 0;
            self.model_ms = 0.;
            self.since = Instant::now();
        }
        Ok(frame)
    }
}
