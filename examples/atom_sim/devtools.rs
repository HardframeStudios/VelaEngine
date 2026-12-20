//! Lightweight non-blocking Vela DevTools + MCP bridge for `examples/atom.rs`.
//! Captures the real `Scene`, `RenderList`, and `Time` with incremental `Arc<Node>` caching.
use crate::lattice::Crystal;
use std::{
    sync::mpsc,
    time::{Duration, Instant},
};
use vela::{
    devtools::{Action, Command, Error, Inspector, Reply, edit, json, web},
    gpu::CloudStats,
    prelude::*,
};

pub struct AtomSnapshot<'a> {
    pub scene: &'a Scene,
    pub time: Time,
    pub camera: Object,
    pub view: &'a RenderList,
    pub crystal: &'a Crystal,
    pub logical_particles: u64,
    pub physics_step: u64,
    pub stats: CloudStats,
    pub gpu_ms: Option<f64>,
    pub wall_ms: f64,
    pub cpu_ms: f64,
}

pub struct AtomDevtools {
    pub inspector: Inspector,
    pub server: Option<web::Server>,
    pub last_publish: Instant,
    pub pending_reply: Option<mpsc::SyncSender<Reply>>,
    pub force_publish: bool,
}

impl AtomDevtools {
    pub fn start(port: Option<u16>, headless: bool) -> Self {
        let inspector = Inspector::new(90);
        let server = if headless {
            None
        } else {
            match web::listen_with_fallback(inspector.hub(), port) {
                Ok(s) => {
                    eprintln!("Interface: http://{}/", s.addr);
                    eprintln!("MCP: http://{}/mcp", s.addr);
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

    /// Consume at most one queued DevTools control or edit command before simulation/extraction.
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

    /// Capture the real `Scene` & `RenderList` when due and acknowledge any pending command.
    pub fn publish(&mut self, paused: bool, snap: &AtomSnapshot<'_>) {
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
                && self.last_publish.elapsed() >= Duration::from_millis(50));
        self.force_publish = false;
        if due {
            self.last_publish = Instant::now();
            match self
                .inspector
                .probe
                .capture_scene(snap.scene, snap.time, snap.camera, snap.view)
            {
                Ok(mut frame) => {
                    frame.sample.wall_ms = snap.wall_ms;
                    frame.sample.render_ms = snap.gpu_ms.unwrap_or(snap.cpu_ms);
                    frame.sample.extract_ms = snap.cpu_ms;
                    frame
                        .metric("Application", "Atom · FCC crystal + QAVR v3")
                        .metric("Backend", "Vela QAVR v3 (wgpu)")
                        .metric("Isotope", snap.crystal.element.isotope)
                        .metric("Physical atoms", snap.crystal.positions.len())
                        .metric("Lattice step", snap.crystal.steps)
                        .metric("Temperature (K)", snap.crystal.temperature())
                        .metric("Energy (meV/atom)", snap.crystal.energy_mev_per_atom())
                        .metric("Logical particles", snap.logical_particles)
                        .metric("Cloud step", snap.physics_step)
                        .metric("Visible atom instances", snap.stats.instances_visible)
                        .metric("Scheduled particles (LOD)", snap.stats.particles_scheduled)
                        .metric("Macro ray-sphere quads", snap.stats.macro_spheres)
                        .metric("Compute micro-splats", snap.stats.micro_splats)
                        .metric("Indirect work tiles", snap.stats.work_tiles);
                    if let Some(ms) = snap.gpu_ms {
                        frame.metric("GPU pass ms", ms);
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
