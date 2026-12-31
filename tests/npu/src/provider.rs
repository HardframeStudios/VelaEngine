//! Lab-only profiling controls around the same device binding games use.
use anyhow::{Context, Result};
use ort::{environment::Environment, session::Session};
use serde::{Deserialize, Serialize};
use std::path::Path;
pub use vela_onnx::Endpoint;

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Selection {
    /// None is the ORT CPU reference. A requested endpoint must actually exist.
    pub endpoint: Option<Endpoint>,
    pub coreml_cpu: bool,
    pub options: Vec<(String, String)>,
}

impl Selection {
    pub fn session(&self, env: &Environment, path: &Path, threads: usize) -> Result<Session> {
        let cpu;
        let endpoint = if let Some(endpoint) = self.endpoint.as_ref() {
            endpoint
        } else {
            let device = env
                .devices()
                .find(|d| matches!(d.ep(), Ok(vela_onnx::CPU_PROVIDER)))
                .context("use ONNX Runtime >= 1.23 with a discoverable CPUExecutionProvider")?;
            cpu = Endpoint::describe(&device)?;
            &cpu
        };
        let mut options = Vec::with_capacity(self.options.len() + 1);
        if endpoint.provider == "CoreMLExecutionProvider"
            && std::env::var_os("VELA_NPU_PROFILE").is_some()
        {
            eprintln!("Vela Core ML graph: {}", path.display());
            options.push(("ProfileComputePlan".into(), "1".into()));
        }
        options.extend_from_slice(&self.options);
        Ok(endpoint
            .builder(env, threads, &options, self.coreml_cpu)?
            .commit_from_file(path)?)
    }
}
