//! Lightweight non-blocking Vela DevTools + MCP bridge for `examples/shaders.rs`.
//! Captures the live `Scene`, `RenderList`, `Time`, compiler timings, and visual parity metrics.

use crate::readback::ParityReport;
use std::{
    sync::mpsc,
    time::{Duration, Instant},
};
use vela::{
    devtools::{Action, Command, Error, Inspector, Reply, edit, json, web},
    prelude::*,
};

pub struct ShaderSnapshot<'a> {
    pub scene: &'a Scene,
    pub time: Time,
    pub camera: Object,
    pub view: &'a RenderList,
    pub mode_label: &'static str,
    pub glsl_compile_us: f64,
    pub tsl_compile_us: f64,
    pub glsl_wgsl_bytes: usize,
    pub tsl_wgsl_bytes: usize,
    pub gpu_ms: Option<f64>,
    pub wall_ms: f64,
    pub cpu_ms: f64,
    pub parity: Option<ParityReport>,
}

pub struct ShaderDevtools {
    pub inspector: Inspector,
    pub server: Option<web::Server>,
    pub last_publish: Instant,
    pub pending_reply: Option<mpsc::SyncSender<Reply>>,
    pub force_publish: bool,
}

impl ShaderDevtools {
    pub fn start(port: Option<u16>, headless: bool) -> Self {
        let inspector = Inspector::new(90);
        let server = if headless {
            None
        } else {
            match web::listen_with_fallback(inspector.hub(), port) {
                Ok(s) => {
                    eprintln!("DevTools UI: http://{}/", s.addr);
                    eprintln!("DevTools MCP: http://{}/mcp", s.addr);
                    Some(s)
                }
                Err(e) => {
                    eprintln!("DevTools listener skipped: {e}");
                    None
                }
            }
        };
        Self {
            inspector,
            server,
            last_publish: Instant::now() - Duration::from_secs(1),
            pending_reply: None,
            force_publish: false,
        }
    }

    /// Consume at most one queued DevTools control or edit command before stepping/extracting.
    /// Returns `(step_once, edited_object)`.
    pub fn poll_command(&mut self, scene: &mut Scene, paused: &mut bool) -> (bool, Option<Object>) {
        let Some(req) = self.inspector.recorder.pending() else {
            return (false, None);
        };
        match req.command {
            Command::Control(Action::Pause) => {
                *paused = true;
                self.force_publish = true;
                self.pending_reply = Some(req.reply);
                (false, None)
            }
            Command::Control(Action::Resume) => {
                *paused = false;
                self.force_publish = true;
                self.pending_reply = Some(req.reply);
                (false, None)
            }
            Command::Control(Action::Step) => {
                *paused = true;
                self.force_publish = true;
                self.pending_reply = Some(req.reply);
                (true, None)
            }
            Command::Edit(patch) => match edit(scene, &patch) {
                Ok(id) => {
                    *paused = true;
                    self.force_publish = true;
                    self.pending_reply = Some(req.reply);
                    (false, Some(id))
                }
                Err(msg) => {
                    let _ = req.reply.send(Err(Error::msg(msg)));
                    (false, None)
                }
            },
            Command::Custom { name, .. } => {
                let _ = req
                    .reply
                    .send(Err(Error::msg(format!("unknown custom command: {name}"))));
                (false, None)
            }
        }
    }

    /// Capture the live `Scene` & `RenderList` when due and acknowledge any pending command.
    pub fn publish(&mut self, paused: bool, snap: &ShaderSnapshot<'_>) {
        let reply = self.pending_reply.take();
        if self.server.is_none() && reply.is_none() {
            self.force_publish = false;
            return;
        }
        let due = self.force_publish
            || reply.is_some()
            || self.inspector.recorder.sequence == 0
            || (self.inspector.recorder.hub.watch.watched()
                && !paused
                && self.last_publish.elapsed() >= Duration::from_millis(100));
        self.force_publish = false;
        if due {
            self.last_publish = Instant::now();
            match self
                .inspector
                .probe
                .capture_scene(snap.scene, snap.time, snap.camera, snap.view)
            {
                Ok(mut frame) => {
                    let speedup = snap.glsl_compile_us / snap.tsl_compile_us.max(0.001);
                    frame.sample.wall_ms = snap.wall_ms;
                    frame.sample.render_ms = snap.gpu_ms.unwrap_or(snap.cpu_ms);
                    frame.sample.extract_ms = snap.cpu_ms;
                    frame
                        .metric("Application", "Shader Lab · GLSL 450 <-> TSL NodeMaterial")
                        .metric("View mode", snap.mode_label)
                        .metric("GLSL compile (us)", snap.glsl_compile_us)
                        .metric("TSL compile (us)", snap.tsl_compile_us)
                        .metric("TSL speedup vs GLSL (x)", speedup)
                        .metric("GLSL WGSL bytes", snap.glsl_wgsl_bytes)
                        .metric("TSL WGSL bytes", snap.tsl_wgsl_bytes);
                    if let Some(ms) = snap.gpu_ms {
                        frame.metric("GPU pass (ms)", ms);
                    }
                    if let Some(parity) = snap.parity {
                        frame
                            .metric("Parity PSNR", parity.psnr().to_string())
                            .metric("Parity mean abs diff", parity.mean_abs_diff)
                            .metric(
                                "Parity max channel diff",
                                u64::from(parity.max_channel_diff),
                            )
                            .metric("Parity pixels", parity.pixels)
                            .metric("Non-black coverage (%)", parity.non_black_pct);
                    }
                    self.inspector.recorder.publish(frame, paused);
                }
                Err(e) => {
                    if let Some(tx) = reply {
                        let _ = tx.send(Err(Error::msg(e.to_string())));
                    }
                    return;
                }
            }
        }
        if let Some(tx) = reply {
            let _ = tx.send(Ok(json!({
                "paused": paused,
                "capture": self.inspector.recorder.sequence,
                "frame": snap.time.frame()
            })));
        }
    }
}
