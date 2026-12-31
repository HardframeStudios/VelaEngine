//! Validate each candidate in a fresh process. Selecting the Core ML endpoint
//! alone is not enough: reject missing or CPU-only plans for each live graph.
use super::{Case, Selection};
use crate::{
    Endpoint,
    weather::protocol::{self, Layout},
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{
    env, fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};
use vela_onnx::Target;

#[derive(Clone, Copy)]
pub enum Mode {
    Sci,
    Weather(Layout),
}

pub struct Lab {
    pub directory: PathBuf,
    pub runtime: PathBuf,
    pub plugins: Vec<(String, PathBuf)>,
    pub selections: Vec<Selection>,
    pub threads: usize,
}

pub struct Sample {
    pub request: PathBuf,
    pub response: Vec<u8>,
}

pub fn candidates(
    devices: Vec<Endpoint>,
    target: Target,
    ep: Option<&str>,
    options: Vec<(String, String)>,
) -> Result<Vec<Selection>> {
    let mut selections = Vec::with_capacity(devices.len() + 1);
    for device in devices {
        let matches = match &target {
            Target::Auto | Target::Npu => device.kind == "NPU",
            Target::Gpu => device.kind == "GPU",
            Target::Cpu => false,
            Target::Exact(d) => d == &device,
        };
        if matches && ep.is_none_or(|name| name == device.provider) {
            selections.push(Selection {
                endpoint: Some(device),
                options: options.clone(),
                ..Default::default()
            });
        }
    }
    if matches!(target, Target::Auto | Target::Cpu) {
        selections.push(Selection::default());
    }
    ensure!(
        !selections.is_empty(),
        "no {target:?} endpoint; check `cargo npu devices`, --runtime and --plugin"
    );
    Ok(selections)
}

impl Lab {
    pub fn case(&self, model: PathBuf, input: PathBuf) -> Case {
        Case {
            model,
            input,
            output: self.directory.join("output.raw"),
            selection: Selection::default(),
            threads: self.threads,
            warmup: 0,
            samples: 1,
            staging: false,
            worker_hz: None,
            weather_preset: None,
            transport: None,
            fog_transport: None,
        }
    }

    pub fn select(&self, name: &str, case: &mut Case, mode: Mode) -> Result<Sample> {
        let mut errors = Vec::with_capacity(self.selections.len());
        for (index, selection) in self.selections.iter().enumerate() {
            let device = selection.endpoint.as_ref();
            let kind = device.map_or("CPU", |d| d.kind.as_str());
            let label = device.map_or(vela_onnx::CPU_PROVIDER, |d| d.provider.as_str());
            case.selection = selection.clone();
            let request = self.directory.join(format!("{name}-{kind}-{index}.json"));
            let data = json!({"runtime": self.runtime, "plugins": self.plugins, "case": case});
            fs::write(&request, serde_json::to_vec_pretty(&data)?)?;
            match run(&request, selection, mode) {
                Ok(response) => {
                    eprintln!("{name}: {kind} ({label}), {}", request.display());
                    return Ok(Sample { request, response });
                }
                Err(error) => {
                    eprintln!("{label} {kind} rejected: {error:#}");
                    errors.push(format!("{label}: {error:#}"));
                }
            }
        }
        anyhow::bail!("no endpoint accepted {name}: {}", errors.join("; "))
    }
}

pub fn run(path: &Path, selection: &Selection, mode: Mode) -> Result<Vec<u8>> {
    let mut cmd = Command::new(env::current_exe()?);
    // Collect the plan here, not again in the interactive renderer's worker.
    cmd.env("VELA_NPU_PROFILE", "1").arg(path);
    match mode {
        Mode::Sci => {
            cmd.arg("--sci-stream");
        }
        Mode::Weather(_) => {
            cmd.arg("--weather-stream");
        }
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let write = if let Mode::Weather(layout) = mode
        && layout.transport
    {
        // Initial view: eye, normalized sun direction and three RGB light sources.
        let view = [
            0.0_f32, 1.6, 0., 0., 1., 0., 1., 1., 1., 0.5, 0.5, 0.5, 0.2, 0.2, 0.2,
        ];
        child
            .stdin
            .take()
            .context("missing probe stdin")?
            .write_all(view.map(f32::to_le_bytes).as_flattened())
    } else {
        Ok(())
    };
    // wait_with_output closes stdin and drains both pipes, including verbose Core ML diagnostics.
    let output = child.wait_with_output()?;
    let log = path.with_extension("log");
    fs::write(&log, &output.stderr)?;
    let text = String::from_utf8_lossy(&output.stderr);
    ensure!(
        output.status.success(),
        "{} (see {})",
        text.lines().last().unwrap_or("worker failed"),
        log.display()
    );
    write?;
    let device = selection.endpoint.as_ref();
    let target = match device.map(|d| d.kind.as_str()) {
        Some("NPU") => protocol::NPU,
        Some("GPU") => protocol::GPU,
        _ => protocol::CPU,
    };
    if device.is_some_and(|d| d.provider == "CoreMLExecutionProvider") {
        let expected = if target == protocol::NPU {
            "Device Usage: <MLNeuralEngineComputeDevice"
        } else {
            "Device Usage: <MLGPUComputeDevice"
        };
        let graphs = match mode {
            Mode::Weather(l) => 1 + usize::from(l.transport) + usize::from(l.split),
            _ => 1,
        };
        let placed = text
            .split("Vela Core ML graph: ")
            .skip(1)
            .filter(|s| s.contains(expected))
            .count();
        ensure!(
            placed == graphs,
            "Core ML plan includes requested device for {placed}/{graphs} graphs (see {})",
            log.display()
        );
    }
    let bytes = output.stdout;
    match mode {
        Mode::Sci => ensure!(bytes == b"SCI1", "invalid SCI probe response"),
        Mode::Weather(layout) => {
            let header = 4 + protocol::HEADER;
            ensure!(
                bytes.len() == header + 8 + layout.bytes()
                    && bytes[..4] == target
                    && bytes[4..header] == *layout.header().as_flattened(),
                "wrong weather target, layout or payload size"
            );
            let ms = f64::from_le_bytes(bytes[header..header + 8].try_into()?);
            ensure!(ms.is_finite() && ms > 0., "invalid ORT timing");
        }
    }
    Ok(bytes)
}
