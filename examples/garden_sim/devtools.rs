//! Non-blocking Vela DevTools + MCP bridge for `examples/garden.rs`.
//! Captures the real `Scene`, `RenderList`, and `Time` with incremental `Arc<Node>` caching.

use crate::world::GardenWorld;
use std::{
    sync::mpsc,
    time::{Duration, Instant},
};
use vela::{
    devtools::{Action, Command, Error, Inspector, Reply, edit, json, web},
    lighting::{
        LightingSettings, LightingTelemetry, STAGE_BENT_NORMAL, STAGE_CLUSTERED_LIGHTS,
        STAGE_CONTACT_SHADOWS, STAGE_CSM, STAGE_GTAO, STAGE_HDR, STAGE_SHADOW_CACHE,
    },
    prelude::*,
};

pub struct GardenSnapshot<'a> {
    pub world: &'a GardenWorld,
    pub time: Time,
    pub view: &'a RenderList,
    pub settings: &'a LightingSettings,
    pub telemetry: &'a LightingTelemetry,
    pub wall_ms: f64,
    pub extract_ms: f64,
}

pub struct GardenDevtools {
    pub inspector: Inspector,
    pub server: Option<web::Server>,
    pub last_publish: Instant,
    pub pending_reply: Option<mpsc::SyncSender<Reply>>,
    pub force_publish: bool,
}

impl GardenDevtools {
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

    /// Consume at most one queued DevTools command before stepping/extracting.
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

    /// Capture the real `Scene` & `RenderList` (every 250 ms while running and a client is
    /// asking, immediate on first frame, Pause, Step, or Edit) and acknowledge any pending
    /// command. With ~95k nodes one capture costs several frames: nobody watching, none taken.
    pub fn publish(&mut self, paused: bool, snap: &GardenSnapshot<'_>) {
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
                && self.last_publish.elapsed() >= Duration::from_millis(250));
        self.force_publish = false;
        if due {
            self.last_publish = Instant::now();
            match self.inspector.probe.capture_scene(
                &snap.world.scene,
                snap.time,
                snap.world.camera,
                snap.view,
            ) {
                Ok(mut frame) => {
                    let t = snap.telemetry;
                    let gpu_total = t.timings.total_ms();
                    frame.sample.wall_ms = snap.wall_ms;
                    frame.sample.extract_ms = snap.extract_ms;
                    frame.sample.render_ms = gpu_total.unwrap_or(snap.extract_ms);

                    frame
                        .metric("Application", "Garden · Wildwood")
                        .metric("Debug view", snap.settings.debug_view.label())
                        .metric(
                            "Virtual terrain, granite and trunks",
                            snap.world.virtualized,
                        )
                        .metric("DAG levels", usize::from(snap.world.dag_levels))
                        .metric("DAG groups", snap.world.dag_groups)
                        .metric("Selected crown LODs", snap.world.crown_levels(snap.view))
                        .metric("Meshes blending LODs", snap.view.stats().fading)
                        .metric("Static meshes", snap.world.stats.static_meshes)
                        .metric("Movable meshes", snap.world.stats.movable_meshes)
                        .metric("Local lights (total)", snap.world.stats.local_lights)
                        .metric("Local lights (visible)", t.visible_local_lights)
                        .metric("Froxel cells", t.grid_cells)
                        .metric("Stage 1 CSM", snap.settings.stage_enabled(STAGE_CSM))
                        .metric(
                            "Stage 2 Shadow Cache",
                            snap.settings.stage_enabled(STAGE_SHADOW_CACHE),
                        )
                        .metric("Stage 3 HDR Split", snap.settings.stage_enabled(STAGE_HDR))
                        .metric("Stage 4 GTAO", snap.settings.stage_enabled(STAGE_GTAO))
                        .metric(
                            "Stage 4 Bent Normals",
                            snap.settings.stage_enabled(STAGE_BENT_NORMAL),
                        )
                        .metric(
                            "Stage 5 Contact Shadows",
                            snap.settings.stage_enabled(STAGE_CONTACT_SHADOWS),
                        )
                        .metric(
                            "Stage 6 Forward+ Lights",
                            snap.settings.stage_enabled(STAGE_CLUSTERED_LIGHTS),
                        )
                        .metric("Shadow cache hits (frame)", t.cache_hits_frame)
                        .metric("Shadow cache misses (frame)", t.cache_misses_frame)
                        .metric("Shadow static instances", t.static_shadow_instances)
                        .metric("Shadow movable instances", t.movable_shadow_instances)
                        .metric("GPU Shadows ms", t.timings.shadows_ms)
                        .metric("GPU Sun Shafts ms", t.timings.god_rays_ms)
                        .metric("GPU Occl Early ms", t.timings.occlusion_early_ms)
                        .metric("GPU Prepass ms", t.timings.prepass_ms)
                        .metric("GPU Pyramid ms", t.timings.pyramid_ms)
                        .metric("GPU Occl Late ms", t.timings.occlusion_late_ms)
                        .metric("GPU Prepass Late ms", t.timings.prepass_late_ms)
                        .metric("GPU LightGrid ms", t.timings.light_grid_ms)
                        .metric("GPU GTAO+Bent ms", t.timings.gtao_ms)
                        .metric("GPU Contact ms", t.timings.contact_ms)
                        .metric("GPU Forward+ Lit ms", t.timings.lighting_ms)
                        .metric("GPU Tonemap ms", t.timings.tonemap_ms)
                        .metric("GPU Total ms", gpu_total)
                        .metric("Occlusion candidates", t.occlusion.candidates)
                        .metric("Occlusion skipped", t.occlusion.skipped);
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
