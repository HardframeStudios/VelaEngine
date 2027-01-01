//! Validate each candidate in a fresh process. Selecting the Core ML endpoint
//! alone is not enough: reject missing or CPU-only plans for each live graph.
use super::{Case, Selection};
use crate::{
    Endpoint,
    weather::protocol::{self, Layout},
};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::json;
use std::{
    env, fs,
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
    process::{Command, ExitStatus},
    thread,
    time::{Duration, Instant},
};
use vela_onnx::Target;

/// Per-process deadline, including provider registration and model compilation.
pub const DEFAULT_TIMEOUT_SECS: u64 = 20;
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(DEFAULT_TIMEOUT_SECS);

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
    pub timeout: Duration,
}

pub struct Sample {
    pub request: PathBuf,
    pub response: Vec<u8>,
}

#[derive(Deserialize)]
pub struct Inventory {
    pub devices: Vec<Endpoint>,
    #[serde(default)]
    pub build: String,
}

pub struct Captured {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub timed_out: bool,
}

/// Reject controls that the selected target would otherwise ignore.
pub fn validate(target: &Target, ep: Option<&str>, options: &[(String, String)]) -> Result<()> {
    if matches!(target, Target::Cpu) {
        ensure!(
            ep.is_none() && options.is_empty(),
            "--ep and --option configure an accelerator and do not apply to --target cpu"
        );
    }
    if let Some(name) = ep {
        ensure!(!name.trim().is_empty(), "--ep requires a provider name");
    }
    for (key, _) in options {
        ensure!(!key.trim().is_empty(), "accelerator option requires a name");
    }
    Ok(())
}

/// Filter the discovered endpoints for `cargo npu devices` without dropping constraints.
pub fn filter_devices(
    devices: Vec<Endpoint>,
    target: Target,
    ep: Option<&str>,
    options: &[(String, String)],
) -> Result<Vec<Endpoint>> {
    validate(&target, ep, options)?;
    ensure!(
        options.is_empty(),
        "--option applies only to model jobs, not device discovery"
    );
    let unfiltered = matches!(&target, Target::Auto) && ep.is_none();
    let visible = devices
        .into_iter()
        .filter(|device| {
            let matches = match &target {
                Target::Auto => true,
                Target::Npu => device.kind == "NPU",
                Target::Gpu => device.kind == "GPU",
                Target::Cpu => device.provider == vela_onnx::CPU_PROVIDER,
                Target::Exact(want) => want == device,
            };
            matches && ep.is_none_or(|name| name == device.provider)
        })
        .collect::<Vec<_>>();
    ensure!(
        unfiltered || !visible.is_empty(),
        "no {target:?} endpoint matches --target or --ep; check `cargo npu devices`, --runtime and --plugin"
    );
    Ok(visible)
}

pub fn candidates(
    devices: Vec<Endpoint>,
    target: Target,
    ep: Option<&str>,
    options: Vec<(String, String)>,
) -> Result<Vec<Selection>> {
    validate(&target, ep, &options)?;
    let constrained = ep.is_some() || !options.is_empty();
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
    if matches!(target, Target::Gpu) {
        selections.sort_by_key(|s| s.endpoint.as_ref().map_or(u8::MAX, vela_onnx::gpu_priority));
    }
    let cpu_fallback = match &target {
        Target::Cpu => true,
        Target::Auto => !constrained || (ep == Some(vela_onnx::CPU_PROVIDER) && options.is_empty()),
        _ => false,
    };
    if cpu_fallback {
        selections.push(Selection::default());
    }
    let message = if constrained {
        format!(
            "no {target:?} endpoint matches --ep or --option; check `cargo npu devices`, --runtime and --plugin"
        )
    } else {
        format!("no {target:?} endpoint; check `cargo npu devices`, --runtime and --plugin")
    };
    ensure!(!selections.is_empty(), "{message}");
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
            case.output = request.with_extension("raw");
            let data = json!({"runtime": self.runtime, "plugins": self.plugins, "case": case});
            fs::write(&request, serde_json::to_vec_pretty(&data)?)?;
            match run(&request, selection, mode, self.timeout) {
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

/// Write the same inventory request the replay mode accepts, then discover in a child.
pub fn inventory(
    path: &Path,
    runtime: &Path,
    plugins: &[(String, PathBuf)],
    timeout: Duration,
) -> Result<Inventory> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let request = json!({"runtime": runtime, "plugins": plugins});
    fs::write(path, serde_json::to_vec_pretty(&request)?)?;
    let mut cmd = Command::new(env::current_exe()?);
    cmd.arg(path).arg("--inventory");
    let captured = execute(&mut cmd, &[], timeout)?;
    let log = path.with_extension("log");
    captured.check("discovery", timeout, &log)?;
    parse_inventory(&captured.stdout).with_context(|| format!("see {}", log.display()))
}

impl Captured {
    pub fn check(&self, stage: &str, timeout: Duration, log: &Path) -> Result<()> {
        fs::write(log, &self.stderr)?;
        let text = String::from_utf8_lossy(&self.stderr);
        let last = text.lines().last().filter(|line| !line.is_empty());
        ensure!(
            !self.timed_out,
            "{stage} timed out after {:.1}s and was killed (see {})",
            timeout.as_secs_f64(),
            log.display()
        );
        ensure!(
            self.status.success(),
            "{stage} failed ({}): {} (see {})",
            self.status,
            last.unwrap_or("no driver diagnostics"),
            log.display()
        );
        Ok(())
    }
}

pub fn parse_inventory(bytes: &[u8]) -> Result<Inventory> {
    serde_json::from_slice(bytes).context("invalid discovery response")
}

/// One-shot probes do not need interactive pipes. Anonymous files keep long
/// Core ML plans and multi-MiB fields from filling a pipe, and a descendant
/// inheriting a handle cannot keep the parent blocked in a reader after timeout.
pub fn execute(command: &mut Command, input: &[u8], timeout: Duration) -> Result<Captured> {
    ensure!(!timeout.is_zero(), "probe timeout must be positive");
    let mut stdin = tempfile::tempfile()?;
    stdin.write_all(input)?;
    stdin.rewind()?;
    let stdout = tempfile::tempfile()?;
    let stderr = tempfile::tempfile()?;
    let deadline = Instant::now()
        .checked_add(timeout)
        .context("probe timeout is too large")?;
    let mut child = command
        .stdin(stdin)
        .stdout(stdout.try_clone()?)
        .stderr(stderr.try_clone()?)
        .spawn()?;
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    timed_out = true;
                    break child.wait().context("reaping timed-out probe")?;
                }
                thread::sleep((deadline - now).min(Duration::from_millis(10)));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error).context("waiting for probe");
            }
        }
    };
    // Bound even malformed responses. A high-quality six-layer atlas is 6 MiB.
    let capture = |mut file: fs::File| -> Result<Vec<u8>> {
        const MAX_CAPTURE: u64 = 32 * 1024 * 1024;
        let capacity = file.metadata()?.len().min(MAX_CAPTURE) as usize;
        let mut bytes = Vec::with_capacity(capacity);
        file.rewind()?;
        file.take(MAX_CAPTURE + 1).read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 <= MAX_CAPTURE,
            "probe output exceeded {MAX_CAPTURE} bytes"
        );
        Ok(bytes)
    };
    Ok(Captured {
        status,
        stdout: capture(stdout)?,
        stderr: capture(stderr)?,
        timed_out,
    })
}

pub fn run(path: &Path, selection: &Selection, mode: Mode, timeout: Duration) -> Result<Vec<u8>> {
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
    let input = match mode {
        Mode::Weather(layout) if layout.transport => {
            // Initial view: eye, normalized sun direction and three RGB light sources.
            let view = [
                0.0_f32, 1.6, 0., 0., 1., 0., 1., 1., 1., 0.5, 0.5, 0.5, 0.2, 0.2, 0.2,
            ];
            view.map(f32::to_le_bytes).as_flattened().to_vec()
        }
        _ => Vec::new(),
    };
    let captured = execute(&mut cmd, &input, timeout)?;
    let log = path.with_extension("log");
    captured.check("probe", timeout, &log)?;
    let text = String::from_utf8_lossy(&captured.stderr);
    validate_response(mode, selection, &captured.stdout, &text, &log)?;
    Ok(captured.stdout)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoreMlPlan {
    pub ane_ops: usize,
    pub gpu_ops: usize,
    pub cpu_ops: usize,
    pub elided_ops: usize,
    pub other_ops: usize,
}

impl CoreMlPlan {
    /// Parse one Core ML `ProfileComputePlan` graph section emitted after
    /// `Vela Core ML graph: `.
    pub fn parse(section: &str) -> Self {
        let mut plan = Self::default();
        for line in section.lines() {
            let Some((_, usage)) = line.split_once("Device Usage: ") else {
                continue;
            };
            let usage = usage.trim_start();
            if usage.starts_with("<MLNeuralEngineComputeDevice") {
                plan.ane_ops += 1;
            } else if usage.starts_with("<MLGPUComputeDevice") {
                plan.gpu_ops += 1;
            } else if usage.starts_with("<MLCPUComputeDevice") {
                plan.cpu_ops += 1;
            } else if usage.starts_with("(null)") {
                plan.elided_ops += 1;
            } else {
                plan.other_ops += 1;
            }
        }
        plan
    }

    pub fn active_ops(self) -> usize {
        self.ane_ops + self.gpu_ops + self.cpu_ops + self.other_ops
    }

    /// Reject missing plans and any graph that falls back active ops to CPU or
    /// another compute device when a specific accelerator was requested.
    pub fn check_residency(self, target: [u8; 4], graph_index: usize, log: &Path) -> Result<()> {
        let active = self.active_ops();
        let (requested, label) = if target == protocol::NPU {
            (self.ane_ops, "ANE")
        } else if target == protocol::GPU {
            (self.gpu_ops, "GPU")
        } else {
            (self.cpu_ops, "CPU")
        };
        ensure!(
            active > 0 && requested == active,
            "Core ML graph #{graph_index} placed {requested}/{active} active ops on {label} \
             (ane={}, gpu={}, cpu={}, other={}, elided={}; see {})",
            self.ane_ops,
            self.gpu_ops,
            self.cpu_ops,
            self.other_ops,
            self.elided_ops,
            log.display()
        );
        Ok(())
    }
}

/// Verify every Core ML graph emitted a compute plan whose active operations
/// all execute on the requested hardware device.
pub fn check_coreml_plans(
    text: &str,
    target: [u8; 4],
    expected_graphs: usize,
    log: &Path,
) -> Result<()> {
    let mut count = 0usize;
    for (index, section) in text.split("Vela Core ML graph: ").skip(1).enumerate() {
        CoreMlPlan::parse(section).check_residency(target, index, log)?;
        count += 1;
    }
    ensure!(
        count == expected_graphs,
        "Core ML plan logged {count}/{expected_graphs} graphs (see {})",
        log.display()
    );
    Ok(())
}

/// Keep stdout validation and stderr plan diagnostics separate from process I/O.
pub fn validate_response(
    mode: Mode,
    selection: &Selection,
    bytes: &[u8],
    text: &str,
    log: &Path,
) -> Result<()> {
    let device = selection.endpoint.as_ref();
    let target = match (selection.coreml_cpu, device.map(|d| d.kind.as_str())) {
        (true, _) => protocol::CPU,
        (false, Some("NPU")) => protocol::NPU,
        (false, Some("GPU")) => protocol::GPU,
        _ => protocol::CPU,
    };
    if device.is_some_and(|d| d.provider == "CoreMLExecutionProvider") {
        let graphs = match mode {
            Mode::Weather(l) => 1 + usize::from(l.transport) + usize::from(l.split),
            _ => 1,
        };
        check_coreml_plans(text, target, graphs, log)?;
    }
    match mode {
        Mode::Sci => ensure!(bytes == b"SCI1".as_slice(), "invalid SCI probe response"),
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
    Ok(())
}
