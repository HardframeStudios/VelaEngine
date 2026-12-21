//! Non-blocking Vela DevTools + MCP metrics publisher for `examples/shaders.rs`.
use crate::readback::ParityReport;
use vela::{
    devtools::{LiveBridge, LiveTarget},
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

pub fn publish(bridge: &mut LiveBridge, paused: bool, snap: &ShaderSnapshot<'_>) {
    let target = LiveTarget {
        scene: snap.scene,
        time: snap.time,
        camera: snap.camera,
        view: snap.view,
        paused,
    };
    bridge.publish(&target, |frame| {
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
    });
}
