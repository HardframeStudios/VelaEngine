//! The Cargo launcher and standalone examples share scene inputs, endpoint
//! validation and the isolated inference process. No nested build in examples.
pub mod probe;
pub mod runtime;
pub mod scene;

use crate::{
    Case, Selection,
    weather::protocol::{HEADER, Layout, TERRAIN},
};
use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand, ValueEnum};
use probe::{Lab, Mode};
use scene::{ASSETS, Scene};
use serde_json::json;
use std::{
    env,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use vela_onnx::{Runtime, Target};

#[derive(Parser)]
#[command(
    name = "cargo npu",
    about = "Vela ONNX experiments. First launch fetches a pinned native runtime unless supplied.",
    after_help = "Use cargo river for the animated river preset. Pass extra example flags after --.\nReplay a trusted request with cargo npu REQUEST.json [RUNTIME]."
)]
pub struct Cli {
    #[command(subcommand)]
    pub job: Job,
    /// auto tries NPU then CPU. An explicit target never falls back.
    #[arg(long, global = true, default_value = "auto")]
    pub target: Target,
    /// Trusted ONNX Runtime library (also accepts ORT_DYLIB_PATH).
    #[arg(long, global = true)]
    pub runtime: Option<PathBuf>,
    /// Do not download ONNX Runtime.
    #[arg(long, global = true)]
    pub offline: bool,
    /// Register a trusted provider library, NAME=PATH. Repeatable.
    #[arg(long, global = true, value_parser = pair)]
    pub plugin: Vec<(String, String)>,
    /// Restrict accelerator discovery to an exact execution provider name.
    #[arg(long, global = true)]
    pub ep: Option<String>,
    /// Additional accelerator option, KEY=VALUE. Repeatable.
    #[arg(long, global = true, value_parser = pair)]
    pub option: Vec<(String, String)>,
    /// Keep generated tensors, native request and logs here for replay.
    #[arg(long, global = true)]
    pub out: Option<PathBuf>,
    #[arg(long, global = true, default_value_t = 1)]
    pub threads: usize,
}

#[derive(Subcommand)]
pub enum Job {
    /// List endpoints reported by the installed runtime and plugins.
    Devices,
    /// Garden by the stream: live mist, lighting and ambient visibility, 24 Hz.
    River(Weather),
    /// Garden with world-space weather.
    Garden(Weather),
    /// Mountain snow, light and mist.
    Terrain(Weather),
    /// Live Garden low-light correction. Supply a static FP16 SCI illumination graph.
    Sci {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        sync: bool,
        #[command(flatten)]
        demo: Demo,
    },
}

#[derive(Clone, Copy, ValueEnum)]
pub enum Quality {
    Balanced,
    High,
}

impl Scene {
    pub fn weather_case(&self, lab: &Lab, quality: Quality) -> Result<(Case, Layout)> {
        let (folder, side) = match quality {
            Quality::High => ("high", 512),
            Quality::Balanced => ("balanced", 256),
        };
        let assets = Path::new(ASSETS).join(folder);
        let input = self.weather(&assets, side)?;
        let mut case = lab.case(
            assets.join(format!("{}.onnx", Self::name(self.preset))),
            input,
        );
        case.weather_preset = Some(self.preset);
        Ok((case, Layout::new(self.preset, side as u32)?))
    }
}

/// Prepare a live balanced field from the running example, without building a
/// second binary. Keep the temporary inputs until the worker reads its first frame.
pub fn example_weather<T>(preset: u32, open: impl FnOnce(&str) -> Result<T>) -> Result<T> {
    let runtime = runtime::example()?;
    let selections = probe::candidates(runtime.devices()?, Target::Npu, None, Vec::new())?;
    let temp = tempfile::Builder::new().prefix("vela-weather-").tempdir()?;
    let lab = Lab {
        directory: temp.path().canonicalize()?,
        runtime: runtime.library,
        plugins: Vec::new(),
        selections,
        threads: 1,
    };
    let scene = Scene {
        program: env::current_exe()?,
        preset,
        directory: lab.directory.clone(),
    };
    let (mut case, layout) = scene.weather_case(&lab, Quality::Balanced)?;
    let sample = lab.select(Scene::name(preset), &mut case, Mode::Weather(layout))?;
    open(sample.request.to_str().context("non-UTF-8 request path")?)
}

#[derive(Args)]
pub struct Weather {
    /// High = 512² with ten mist layers, balanced = 256² with four.
    #[arg(long)]
    pub quality: Option<Quality>,
    /// Bake the initial weather instead of launching a live worker.
    #[arg(long)]
    pub baked: bool,
    /// Integrate surface lighting and camera-dependent mist on the endpoint.
    #[arg(long)]
    pub transport: bool,
    #[arg(long)]
    pub replace_shafts: bool,
    #[arg(long)]
    pub replace_gtao: bool,
    /// Maximum live update rate (1..120).
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=120))]
    pub hz: Option<u32>,
    /// Slower weather refresh between eye/light updates; requires transport.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=120))]
    pub field_hz: Option<u32>,
    /// Planting preset. Ambient visibility uses the default grove only.
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(0..=2))]
    pub scale: u32,
    #[command(flatten)]
    pub demo: Demo,
}

#[derive(Args)]
pub struct Demo {
    #[arg(long, default_value = "hybrid", value_parser = ["hybrid", "vis-prepass"])]
    pub method: String,
    /// Garden: auto (interactive default), native, or a pixel height. River defaults to native.
    #[arg(long)]
    pub render_height: Option<String>,
    #[arg(long)]
    pub maximized: bool,
    /// Generate and validate the request without opening a window; use with --out.
    #[arg(long, requires = "out")]
    pub prepare_only: bool,
    /// Arguments passed to the example, e.g. -- --headless --frames 60.
    #[arg(last = true)]
    pub extra: Vec<OsString>,
}

pub fn pair(text: &str) -> Result<(String, String), String> {
    let (k, v) = text
        .split_once('=')
        .filter(|(k, v)| !k.is_empty() && !v.is_empty())
        .ok_or("expected KEY=VALUE")?;
    Ok((k.into(), v.into()))
}

impl Demo {
    pub fn gpu_window(&self) -> bool {
        !self
            .extra
            .iter()
            .any(|v| v == "--headless" || v == "--benchmark" || v == "--micro" || v == "--software")
    }

    pub fn show(&self, mut cmd: Command, river: bool) -> Result<()> {
        if self.prepare_only {
            return Ok(());
        }
        if (river || self.maximized) && self.gpu_window() {
            cmd.arg("--maximized");
        }
        if let Some(height) = &self.render_height {
            cmd.arg("--render-height").arg(height);
        }
        let status = cmd
            .args(["--method", &self.method])
            .args(&self.extra)
            .status()?;
        ensure!(status.success(), "example exited with {status}");
        Ok(())
    }
}

impl Weather {
    pub fn validate(&self, river: bool, terrain: bool) -> Result<()> {
        let transport = river || self.transport;
        let hz = self.hz.unwrap_or(if river { 24 } else { 12 });
        ensure!(
            !self.baked || !transport,
            "light transport needs a live view, not --baked"
        );
        ensure!(
            self.field_hz.is_none_or(|n| transport && n <= hz),
            "--field-hz requires transport and cannot exceed --hz"
        );
        ensure!(
            !(self.replace_shafts || self.replace_gtao) || (transport && !terrain),
            "replacing GPU passes requires Garden transport"
        );
        ensure!(
            !(river || self.replace_gtao || terrain) || self.scale == 2,
            "--scale is only available for Garden without ambient replacement"
        );
        ensure!(
            !terrain || !(self.demo.maximized || self.demo.render_height.is_some()),
            "--maximized and --render-height require Garden"
        );
        Ok(())
    }

    pub fn launch(&self, lab: &Lab, river: bool, terrain: bool) -> Result<()> {
        let preset = if terrain { TERRAIN } else { self.scale };
        let quality = self.quality.unwrap_or(if river {
            Quality::High
        } else {
            Quality::Balanced
        });
        let scene = Scene::build(preset, &lab.directory)?;
        let name = Scene::name(preset);
        let mut demo = scene.demo()?;
        if river {
            demo.args(["--position", "-1", "-36"]);
        } else if !terrain
            && self.demo.gpu_window()
            && self.demo.render_height.is_none()
            && !self.demo.extra.iter().any(|v| v == "--shader-mode")
        {
            demo.args(["--render-height", "auto"]);
        }
        let (mut case, mut layout) = scene.weather_case(lab, quality)?;
        if river || self.transport {
            let assets = case.model.parent().context("missing model directory")?;
            let ambient = river || self.replace_gtao;
            let variant = if ambient { "ambient" } else { "transport" };
            case.transport = Some(assets.join(format!("{name}-{variant}.onnx")));
            layout = layout.with_transport(ambient, self.field_hz.is_some())?;
            if let Some(hz) = self.field_hz {
                case.fog_transport = Some(assets.join(format!("{name}-fog.onnx")));
                demo.arg("--weather-field-hz").arg(hz.to_string());
            }
            if river || self.replace_shafts {
                demo.arg("--replace-shafts");
            }
            if ambient {
                demo.arg("--replace-gtao");
            }
        }
        let result = lab.select(name, &mut case, Mode::Weather(layout))?;
        if self.baked {
            let path = lab.directory.join(format!("{name}.field"));
            let mut field = fs::File::create(&path)?;
            use std::io::Write;
            field.write_all(layout.header().as_flattened())?;
            // The live response prefixes pixels with target, layout, and f64 timing.
            field.write_all(&result.response[4 + HEADER + 8..])?;
            demo.arg("--weather").arg(path);
        } else {
            let hz = self.hz.unwrap_or(if river { 24 } else { 12 });
            demo.arg("--weather-live")
                .arg(result.request)
                .arg("--weather-hz")
                .arg(hz.to_string());
        }
        self.demo.show(demo, river)
    }
}

pub fn run() -> Result<()> {
    let cli = Cli::parse();
    let river = matches!(cli.job, Job::River(_));
    let terrain = matches!(cli.job, Job::Terrain(_));
    if let Job::River(w) | Job::Garden(w) | Job::Terrain(w) = &cli.job {
        w.validate(river, terrain)?;
    }
    ensure!(cli.threads > 0, "threads must be positive");
    let exe = env::current_exe()?;
    let cache = exe
        .parent()
        .and_then(Path::parent)
        .context("no Cargo target directory")?
        .join("npu");
    let runtime = Runtime::open(runtime::resolve(cli.runtime, &cache, cli.offline)?)?;
    let mut plugins = Vec::with_capacity(cli.plugin.len());
    for (key, value) in cli.plugin {
        let path = fs::canonicalize(value)?;
        runtime.env.register_ep_library(&key, &path)?;
        plugins.push((key, path));
    }
    let devices = runtime.devices()?;
    if matches!(cli.job, Job::Devices) {
        println!(
            "{}",
            serde_json::to_string_pretty(
                &json!({"runtime":runtime.library, "build":ort::info(), "devices":devices})
            )?
        );
        return Ok(());
    }
    let temp;
    let directory = match cli.out {
        Some(dir) => dir,
        None => {
            temp = tempfile::Builder::new().prefix("vela-npu-").tempdir()?;
            temp.path().to_path_buf()
        }
    };
    fs::create_dir_all(&directory)?;
    let lab = Lab {
        directory: directory.canonicalize()?,
        runtime: runtime.library,
        plugins,
        threads: cli.threads,
        selections: probe::candidates(devices, cli.target, cli.ep.as_deref(), cli.option)?,
    };
    match cli.job {
        Job::Devices => Ok(()),
        Job::River(w) | Job::Garden(w) | Job::Terrain(w) => w.launch(&lab, river, terrain),
        Job::Sci { model, sync, demo } => {
            let mut case = lab.case(model.canonicalize()?, PathBuf::new());
            let result = lab.select("sci", &mut case, Mode::Sci)?;
            let mut cmd = Scene::build(2, &lab.directory)?.demo()?;
            cmd.arg(if sync { "--sci-sync" } else { "--sci" })
                .arg(result.request);
            demo.show(cmd, false)
        }
    }
}
