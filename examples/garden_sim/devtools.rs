//! Non-blocking Vela DevTools + MCP bridge for `examples/garden.rs`.
//! Uses a lightweight proxy scene so 55k-110k world meshes never stall frame pacing.

use crate::world::GardenWorld;
use std::time::{Duration, Instant};
use vela::{
    devtools::{Action, Command, Inspector, json, web},
    lighting::{
        LightingSettings, LightingTelemetry, STAGE_BENT_NORMAL, STAGE_CLUSTERED_LIGHTS,
        STAGE_CONTACT_SHADOWS, STAGE_CSM, STAGE_GTAO, STAGE_HDR, STAGE_SHADOW_CACHE,
    },
    prelude::*,
};

pub struct GardenSnapshot<'a> {
    pub world: &'a GardenWorld,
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
}

impl GardenDevtools {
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
        }
    }

    pub fn poll_and_publish(&mut self, paused: &mut bool, snap: &GardenSnapshot<'_>) {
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
        let due = self.last_publish.elapsed() >= Duration::from_millis(100)
            || stepped
            || reply.is_some()
            || self.inspector.recorder.sequence == 0;
        if due {
            self.last_publish = Instant::now();
            let mut proxy = App::new();
            let cam_comp = snap
                .world
                .scene
                .get::<Camera>(snap.world.camera)
                .copied()
                .unwrap_or_default();
            let cam = proxy.world.scene.add("camera").with(cam_comp).id();
            if let Ok(tr) = snap.world.scene.transform(snap.world.camera)
                && let Ok(dst) = proxy.world.scene.transform_mut(cam)
            {
                *dst = *tr;
            }
            proxy.world.scene.add("sanctuary_static");
            proxy.world.scene.add("kinetic_movable");
            proxy.world.scene.add("clustered_local_lights");
            proxy.world.scene.update_world();

            let mut proxy_view = RenderList::new();
            let _ = proxy_view.extract(&proxy.world.scene, cam, 1280, 720);
            if let Ok(mut frame) = self.inspector.probe.capture(&proxy.world, cam, &proxy_view) {
                let st = snap.view.stats();
                let t = snap.telemetry;
                let gpu_total = t.timings.total_ms();
                frame.sample.wall_ms = snap.wall_ms;
                frame.sample.extract_ms = snap.extract_ms;
                frame.sample.render_ms = gpu_total.unwrap_or(snap.extract_ms);
                frame.sample.objects = snap.world.scene.len();
                frame.sample.considered = st.considered;
                frame.sample.visible = snap.view.instances().len();
                frame.sample.culled = st.culled;
                frame.sample.simplified = st.simplified;
                frame.sample.triangles = st.triangles;
                frame.sample.draws = snap.view.batches().len();

                frame
                    .metric("Application", "Garden · UE Stages 1-6 Stress Benchmark")
                    .metric("Debug view", snap.settings.debug_view.label())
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
                    .metric("GPU Prepass ms", t.timings.prepass_ms)
                    .metric("GPU LightGrid ms", t.timings.light_grid_ms)
                    .metric("GPU GTAO+Bent ms", t.timings.gtao_ms)
                    .metric("GPU Contact ms", t.timings.contact_ms)
                    .metric("GPU Forward+ Lit ms", t.timings.lighting_ms)
                    .metric("GPU Tonemap ms", t.timings.tonemap_ms)
                    .metric("GPU Total ms", gpu_total);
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
