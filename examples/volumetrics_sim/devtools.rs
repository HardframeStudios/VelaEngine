//! Non-blocking Vela DevTools + MCP metrics publisher for `examples/volumetrics.rs`.
use vela::{
    devtools::{LiveBridge, LiveTarget},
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

pub fn publish(bridge: &mut LiveBridge, paused: bool, snap: &VolumetricDevtoolsSnapshot<'_>) {
    let target = LiveTarget {
        scene: snap.scene,
        time: snap.time,
        camera: snap.camera,
        view: snap.view,
        paused,
    };
    bridge.publish(&target, |frame| {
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
        if snap.telemetry.lost_fog_volumes > 0 {
            frame.metric("Fog volumes lost", snap.telemetry.lost_fog_volumes);
        }
    });
}
