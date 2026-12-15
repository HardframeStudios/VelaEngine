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
                Ok(summary) => {
                    let _ = req.reply.send(Ok(json!({ "ok": true, "edit": summary })));
                    self.force_publish = true;
                    false
                }
                Err(msg) => {
                    let _ = req.reply.send(Err(Error::invalid(msg)));
                    false
                }
            },
            Command::Screenshot => {
                let _ = req
                    .reply
                    .send(Err(Error::invalid("use --headless --output for PPM capture")));
                false
            }
        }
    }

    pub fn maybe_publish(&mut self, snap: &VolumetricDevtoolsSnapshot<'_>) {
        if self.server.is_none() && self.pending_reply.is_none() {
            return;
        }
        let due = self.last_publish.elapsed() >= Duration::from_millis(120);
        if !self.force_publish && !due {
            return;
        }
        self.last_publish = Instant::now();
        self.force_publish = false;

        let t = snap.telemetry.timings;
        let frame = self
            .inspector
            .frame(snap.scene, snap.time)
            .with_camera(snap.camera)
            .with_view(snap.view)
            .metric("preset", snap.preset_label)
            .metric("simd_isa", VolumetricSimdIsa::active().label())
            .metric("droplet_um", f64::from(snap.droplet_um))
            .metric("stages_mask", snap.settings.stages)
            .metric("fps", snap.fps)
            .metric("cpu_ms", snap.cpu_ms)
            .metric("visible_fog_volumes", snap.telemetry.visible_fog_volumes)
            .metric("active_froxels", snap.telemetry.active_froxels)
            .metric("god_rays_ms", t.god_rays_ms.unwrap_or(0.0))
            .metric("froxel_fog_ms", t.froxel_fog_ms.unwrap_or(0.0))
            .metric("lighting_ms", t.lighting_ms.unwrap_or(0.0))
            .metric("gpu_total_ms", t.total_ms().unwrap_or(0.0))
            .build();
        self.inspector.publish(frame);

        if let Some(reply) = self.pending_reply.take() {
            let _ = reply.send(Ok(json!({ "ok": true, "frame": snap.time.frame })));
        }
    }
}
