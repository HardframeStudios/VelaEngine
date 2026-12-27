//! Non-blocking Vela DevTools + MCP metrics publisher for `examples/garden.rs`.
use crate::world::GardenWorld;
use vela::{
    devtools::{LiveBridge, LiveTarget},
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

pub fn publish(bridge: &mut LiveBridge, paused: bool, snap: &GardenSnapshot<'_>) {
    let target = LiveTarget {
        scene: &snap.world.scene,
        time: snap.time,
        camera: snap.world.camera,
        view: snap.view,
        paused,
    };
    bridge.publish(&target, |frame| {
        let t = snap.telemetry;
        let gpu_total = t.timings.total_ms();
        frame.sample.wall_ms = snap.wall_ms;
        frame.sample.extract_ms = snap.extract_ms;
        frame.sample.render_ms = gpu_total.unwrap_or(snap.extract_ms);
        vela::devtools::lost_triangle_metrics(frame, t.lost_triangles);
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
    });
}
