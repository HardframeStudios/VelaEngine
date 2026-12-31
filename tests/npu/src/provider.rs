//! Discover (execution provider, hardware) pairs, not just linked libraries. A GPU
//! and an NPU can have the same EP. Never silently retry on the ORT CPU provider.
use anyhow::{Context, Result, ensure};
use ort::{device::Device, environment::Environment, session::Session};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Endpoint {
    pub provider: String,
    pub vendor: String,
    pub kind: String,
    pub id: u32,
}

impl Endpoint {
    pub fn describe(device: &Device<'_>) -> ort::Result<Self> {
        let hardware = device.hardware_device();
        Ok(Self {
            provider: device.ep()?.into(),
            vendor: hardware.vendor()?.into(),
            kind: format!("{:?}", hardware.ty()),
            id: hardware.id(),
        })
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Selection {
    /// None is the ORT CPU reference. A requested endpoint must actually exist.
    pub endpoint: Option<Endpoint>,
    pub coreml_cpu: bool,
    pub options: Vec<(String, String)>,
}

impl Selection {
    pub fn session(&self, env: &Environment, path: &Path, threads: usize) -> Result<Session> {
        ensure!(threads > 0, "threads must be positive");
        let builder = Session::builder(env)?
            .with_intra_threads(threads)
            .map_err(ort::Error::<()>::from)?
            .with_intra_op_spinning(false)
            .map_err(ort::Error::<()>::from)?;
        let Some(endpoint) = &self.endpoint else {
            ensure!(
                !self.coreml_cpu && self.options.is_empty(),
                "CPU reference takes no EP options"
            );
            // An empty ort SessionBuilder requests MaxEfficiency (often NPU).
            // Explicitly bind MLAS or the supposed baseline can run on the ANE!
            let cpu = env
                .devices()
                .find(|device| matches!(device.ep(), Ok("CPUExecutionProvider")))
                .context("use ONNX Runtime >= 1.23 with a discoverable CPUExecutionProvider")?;
            return Ok(builder
                .with_devices([cpu], None)
                .map_err(ort::Error::<()>::from)?
                .commit_from_file(path)?);
        };
        let device = env
            .devices()
            .find(|device| Endpoint::describe(device).is_ok_and(|found| found == *endpoint))
            .context("requested device disappeared")?;
        let ep = &endpoint.provider;
        let mut options = Vec::with_capacity(self.options.len() + 4);
        if ep == "CoreMLExecutionProvider" {
            // CPUAndNeuralEngine excludes Metal, NOT Core ML's own CPU. The plan
            // on stderr is evidence about scheduling, not a hardware trace.
            let units = match (self.coreml_cpu, endpoint.kind.as_str()) {
                (true, _) => "CPUOnly",
                (_, "NPU") => "CPUAndNeuralEngine",
                (_, "GPU") => "CPUAndGPU",
                _ => anyhow::bail!("unexpected Core ML endpoint: {endpoint:?}"),
            };
            for (key, value) in [
                ("MLComputeUnits", units),
                ("RequireStaticInputShapes", "1"),
                ("ModelFormat", "MLProgram"),
                ("ProfileComputePlan", "1"),
            ] {
                options.push((format!("{ep}.{key}"), value.to_string()));
            }
        } else {
            ensure!(!self.coreml_cpu, "CPUOnly is a Core ML control");
        }
        for (key, value) in &self.options {
            let name = format!("{ep}.{key}");
            ensure!(
                !options.iter().any(|(k, _)| *k == name),
                "duplicate option {key}"
            );
            options.push((name, value.clone()));
        }
        Ok(builder
            .with_devices([device], Some(&options))
            .map_err(ort::Error::<()>::from)?
            .with_disable_cpu_fallback()
            .map_err(ort::Error::<()>::from)?
            .commit_from_file(path)?)
    }
}
