//! Shared demo controls for the engine's built-in scene lighting pass.
use anyhow::{Result, ensure};
use std::fmt::{self, Write};
use vela::{
    lighting::{LightingPipeline, NeuralLighting, NeuralStatus, neural::Lighting},
    onnx::Target,
};

pub fn install(
    pipeline: &mut LightingPipeline,
    target: &Target,
    plugins: &[(String, String)],
) -> Result<()> {
    #[cfg(target_arch = "wasm32")]
    ensure!(
        plugins.is_empty(),
        "native plugins are unavailable in a browser"
    );
    #[cfg(not(target_arch = "wasm32"))]
    if let Err(error) = vela_npu::cli::runtime::example(target, plugins) {
        if target != &Target::Auto || !plugins.is_empty() {
            return Err(error);
        }
        eprintln!("NPU runtime unavailable: {error:#}");
    }
    let status = pipeline.enable_neural_lighting(NeuralLighting {
        target: target.clone(),
        ..Default::default()
    })?;
    println!("Volumetric ONNX pid={} {status:?}", std::process::id());
    Ok(())
}

/// A selected device is not necessarily the source of the current frame.
pub fn readout(title: &mut String, pass: &Lighting) -> fmt::Result {
    match &pass.status {
        NeuralStatus::Fallback(_) => title.push_str("FOG / NATIVE FALLBACK"),
        NeuralStatus::Ready(_) if pass.paused => title.push_str("N: NATIVE GPU / RESUME"),
        NeuralStatus::Ready(device) if pass.stats.using_onnx => {
            write!(
                title,
                "N: {} / ORT {:.2} MS",
                device.kind,
                pass.stats.last_inference.as_secs_f64() * 1e3
            )?;
        }
        NeuralStatus::Ready(_) => title.push_str("N: NATIVE / WAITING"),
    }
    Ok(())
}

/// Never silently benchmark native fog when the requested provider failed.
pub fn report(pipeline: &LightingPipeline, target: Option<&Target>) -> Result<()> {
    if let Some(pass) = &pipeline.neural {
        println!("Volumetric ONNX {:?} {:?}", pass.status, pass.stats);
        if target != Some(&Target::Auto) {
            ensure!(
                pass.stats.accelerated_frames > 0 && matches!(pass.status, NeuralStatus::Ready(_)),
                "no successful ONNX lighting frame; increase --frames or check provider status"
            );
        }
    }
    Ok(())
}
