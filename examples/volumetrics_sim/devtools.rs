//! Non-blocking Vela DevTools + MCP bridge for `examples/volumetrics.rs`.

use std::{
    sync::mpsc,
    time::{Duration, Instant},
};
use vela::{
    devtools::{Action, Command, Error, Inspector, Reply, edit, json, web},
    lighting::{LightingSettings, LightingTelemetry, simd_fog::VolumetricSimdIsa},
    prelude::*,
};

pub struct VolumetricDevtoolsSnapshot<'a> {
    pub scene: &'a Scene,
    pub time: Time,
    pub camera: Object,
    pub view: &'a RenderList,
    pub settings: &'a LightingSettings,
    pub telemetry: LightingTelemetry,
    pub preset_label: &'static str,
    pub post_label: &'static str,
    pub droplet_um: f32,
    pub fps: f64,
    pub cpu_ms: f64,
}

pub struct VolumetricsDevtools {
    pub inspector: Inspector,
    pub server: Option<web::Server>,
    pub last_publish: Instant,
    pub pending_reply: Option<mpsc::SyncSender<Reply>>,
    pub force_publish: bool,
}

impl VolumetricsDevtools {
    pub fn start(port: Option<u16>, headless: bool) -> Self {
        let inspector = Inspector::new(90);
        let server = if headless {
            None
        } else {
            match web::listen_with_fallback(inspector.hub(), port) {
                Ok(s) => {
                    eprintln!("DevTools UI:  http://{}/", s.addr);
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

    pub fn poll_command(&mut self, scene: &mut Scene, paused: &mut bool) -> bool {
        let Some(req) = self.inspector.recorder.pending() else {
            return false;
        };
        match req.command {
            Command::Control(Action::Pause) => {
                *paused = true;
                self.force_publish = true;
                self.pending_reply = Some(req.reply);
                false
            }
            Command::Control(Action::Resume) => {
                *paused = false;
                self.force_publish = true;
                self.pending_reply = Some(req.reply);
                false
            }
            Command::Control(Action::Step) => {
                *paused = true;
                self.force_publish = true;
                self.pending_reply = Some(req.reply);
                true
            }
            Command::Edit(patch) => match edit(scene, &patch) {
                Ok(_) => {
                    *paused = true;
                    self.force_publish = true;
                    self.pending_reply = Some(req.reply);
                    false
                }
                Err(msg) => {
                    let _ = req.reply.send(Err(Error::msg(msg)));
                    false
                }
            },
            Command::Custom { name, .. } => {
                let _ = req
                    .reply
                    .send(Err(Error::msg(format!("unknown custom command: {name}"))));
                false
            }
        }
    }

    /// Capture the real `Scene` & `RenderList` (throttled to 120 ms, immediate after a
    /// command) and acknowledge any pending command.
    pub fn maybe_publish(&mut self, paused: bool, snap: &VolumetricDevtoolsSnapshot<'_>) {
        let reply = self.pending_reply.take();
        if self.server.is_none() && reply.is_none() {
            self.force_publish = false;
            return;
        }
        let due = self.force_publish
            || reply.is_some()
            || self.inspector.recorder.sequence == 0
            || (self.inspector.recorder.hub.watch.watched()
                && self.last_publish.elapsed() >= Duration::from_millis(120));
        self.force_publish = false;
        if due {
            self.last_publish = Instant::now();
            match self
                .inspector
                .probe
                .capture_scene(snap.scene, snap.time, snap.camera, snap.view)
            {
                Ok(mut frame) => {
                    let t = snap.telemetry.timings;
                    frame.sample.wall_ms = snap.cpu_ms;
                    frame.sample.render_ms = t.total_ms().unwrap_or(snap.cpu_ms);
                    frame
                        .metric("Application", "Volumetrics")
                        .metric("Preset", snap.preset_label)
                        .metric("Post", snap.post_label)
                        .metric("SIMD ISA", VolumetricSimdIsa::active().label())
                        .metric("Mie droplet um", f64::from(snap.droplet_um))
                        .metric("Stages mask", snap.settings.stages)
                        .metric("Debug view", snap.settings.debug_view.label())
                        .metric("FPS", snap.fps)
                        .metric("CPU ms", snap.cpu_ms)
                        .metric("Visible fog volumes", snap.telemetry.visible_fog_volumes)
                        .metric("Active froxels", snap.telemetry.active_froxels)
                        .metric("GPU God rays ms", t.god_rays_ms)
                        .metric("GPU Froxel fog ms", t.froxel_fog_ms)
                        .metric("GPU Forward+ Lit ms", t.lighting_ms)
                        .metric("GPU Total ms", t.total_ms());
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
                "frame": snap.time.frame
            })));
        }
    }
}
