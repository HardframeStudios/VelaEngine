//! Lightweight non-blocking Vela DevTools + MCP bridge for `examples/atom.rs`.
//! Publishes QAVR v3 & TDDFT telemetry without GPU readback stalls.
use crate::lattice::Crystal;
use std::time::{Duration, Instant};
use vela::{
    devtools::{Action, Command, Inspector, json, web},
    gpu::CloudStats,
    prelude::*,
};

pub struct AtomSnapshot<'a> {
    pub scene: &'a Scene,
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
}

impl AtomDevtools {
    pub fn start(port: Option<u16>, headless: bool) -> Self {
        let inspector = Inspector::new(90);
        let server = if headless {
            None
        } else {
            let bind_port = port.unwrap_or(web::DEFAULT_PORT);
            let started = web::listen(inspector.hub(), bind_port).or_else(|_| {
                if port.is_none() {
                    web::listen(inspector.hub(), 0)
                } else {
                    Err(std::io::Error::other("port busy"))
                }
            });
            match started {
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
        }
    }

    pub fn poll_and_publish(&mut self, paused: &mut bool, snap: &AtomSnapshot<'_>) {
        let mut stepped = false;
        let mut reply = None;
        if let Some(req) = self.inspector.recorder.pending() {
            match req.command {
                Command::Control(Action::Pause) => *paused = true,
                Command::Control(Action::Resume) => *paused = false,
                Command::Control(Action::Step) => {
                    *paused = true;
                    stepped = true;
                }
                Command::Edit(_) => {}
            }
            reply = Some(req.reply);
        }
        let due = self.last_publish.elapsed() >= Duration::from_millis(50)
            || stepped
            || reply.is_some()
            || self.inspector.recorder.sequence == 0;
        if due {
            self.last_publish = Instant::now();
            let mut app = App::new();
            let cam = app
                .world
                .scene
                .add("camera")
                .with(
                    snap.scene
                        .get::<Camera>(snap.camera)
                        .copied()
                        .unwrap_or_default(),
                )
                .id();
            if let Ok(tr) = snap.scene.transform(snap.camera)
                && let Ok(dst) = app.world.scene.transform_mut(cam)
            {
                *dst = *tr;
            }
            app.world.scene.add(snap.crystal.element.isotope);
            app.world.scene.update_world();
            if let Ok(mut frame) = self.inspector.probe.capture(&app.world, cam, snap.view) {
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
                self.inspector.recorder.publish(frame, *paused);
            }
        }
        if let Some(tx) = reply {
            let _ = tx.send(Ok(json!({
                "paused": *paused,
                "capture": self.inspector.recorder.sequence,
                "frame": self.inspector.recorder.sequence
            })));
        }
    }
}
