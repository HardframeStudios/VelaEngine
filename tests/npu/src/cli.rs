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
use runtime::Download;
use scene::{ASSETS, Scene};
use serde_json::json;
use std::{
    env,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};
use vela_onnx::Target;

#[derive(Parser)]
#[command(
    name = "cargo npu",
    about = "Vela ONNX experiments. Inference can fetch a pinned native runtime when needed.",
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
    /// Kill a stalled discovery or probe child after this many seconds.
    #[arg(long, global = true, default_value_t = probe::DEFAULT_TIMEOUT_SECS, value_parser = clap::value_parser!(u64).range(1..=3600))]
    pub timeout: u64,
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

/// Check the selected graphs and their inputs before provisioning a runtime.
pub struct WeatherAssets {
    pub layout: Layout,
    pub noise: PathBuf,
    pub model: PathBuf,
    pub transport: Option<PathBuf>,
    pub fog_transport: Option<PathBuf>,
}

pub fn input_file(path: PathBuf) -> Result<PathBuf> {
    let info = path
        .metadata()
        .with_context(|| format!("opening {}", path.display()))?;
    ensure!(
        info.is_file() && info.len() > 0,
        "missing or empty input: {}",
        path.display()
    );
    Ok(path)
}

impl WeatherAssets {
    pub fn new(quality: Quality, preset: u32) -> Result<Self> {
        let (folder, side) = match quality {
            Quality::High => ("high", 512),
            Quality::Balanced => ("balanced", 256),
        };
        let assets = Path::new(ASSETS).join(folder);
        Ok(Self {
            layout: Layout::new(preset, side)?,
            noise: input_file(assets.join("weather.f16.gz"))?,
            model: input_file(assets.join(format!("{}.onnx", Scene::name(preset))))?,
            transport: None,
            fog_transport: None,
        })
    }

    pub fn case(self, scene: &Scene, lab: &Lab) -> Result<Case> {
        let input = scene.weather(&self.noise, self.layout.side as usize)?;
        let mut case = lab.case(self.model, input);
        case.weather_preset = Some(self.layout.preset);
        case.transport = self.transport;
        case.fog_transport = self.fog_transport;
        Ok(case)
    }
}

/// Resolve the complete plugin list before loading any native libraries.
pub fn resolve_plugins(plugins: &[(String, String)]) -> Result<Vec<(String, PathBuf)>> {
    let mut resolved = Vec::with_capacity(plugins.len());
    for (name, path) in plugins {
        ensure!(!name.trim().is_empty(), "plugin name must not be empty");
        ensure!(
            !resolved.iter().any(|(key, _)| key == name),
            "duplicate --plugin name {name}"
        );
        let path =
            fs::canonicalize(path).with_context(|| format!("opening --plugin {name}={path}"))?;
        resolved.push((name.clone(), input_file(path)?));
    }
    Ok(resolved)
}

/// Prepare a live balanced field from the running example, without building a
/// second binary. Keep the temporary inputs until the worker reads its first frame.
pub fn example_weather<T>(
    preset: u32,
    plugins: &[(String, String)],
    open: impl FnOnce(&str) -> Result<T>,
) -> Result<T> {
    let assets = WeatherAssets::new(Quality::Balanced, preset)?;
    let layout = assets.layout;
    let resolved = resolve_plugins(plugins)?;
    let library = runtime::example_library(&Target::Npu, !resolved.is_empty())?;
    let temp = tempfile::Builder::new().prefix("vela-weather-").tempdir()?;
    let directory = temp.path().canonicalize()?;
    let inventory = probe::inventory(
        &directory.join("inventory.json"),
        &library,
        &resolved,
        probe::DEFAULT_TIMEOUT,
    )?;
    let selections = probe::candidates(inventory.devices, Target::Npu, None, Vec::new())?;
    let lab = Lab {
        directory,
        runtime: library,
        plugins: resolved,
        selections,
        threads: 1,
        timeout: probe::DEFAULT_TIMEOUT,
    };
    let scene = Scene {
        program: env::current_exe()?,
        preset,
        directory: lab.directory.clone(),
    };
    let mut case = assets.case(&scene, &lab)?;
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
    #[arg(long, default_value = "hybrid", value_parser = ["hybrid", "forward-plus"])]
    pub method: String,
    /// Garden: auto (interactive default), native, or a pixel height. River defaults to native.
    #[arg(long)]
    pub render_height: Option<String>,
    #[arg(long)]
    pub maximized: bool,
    /// Generate and validate the request without opening a window; requires --out.
    #[arg(long)]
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
    /// Check flags with cross-field requirements before provisioning a runtime.
    pub fn validate(&self, out: Option<&Path>) -> Result<()> {
        ensure!(
            !self.prepare_only || out.is_some(),
            "--prepare-only requires --out DIR"
        );
        Ok(())
    }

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
    pub fn assets(&self, river: bool, terrain: bool) -> Result<WeatherAssets> {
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
        let preset = if terrain { TERRAIN } else { self.scale };
        let quality = self.quality.unwrap_or(if river {
            Quality::High
        } else {
            Quality::Balanced
        });
        let mut assets = WeatherAssets::new(quality, preset)?;
        if transport {
            let name = Scene::name(preset);
            let ambient = river || self.replace_gtao;
            let variant = if ambient { "ambient" } else { "transport" };
            assets.layout = assets
                .layout
                .with_transport(ambient, self.field_hz.is_some())?;
            assets.transport = Some(input_file(
                assets
                    .model
                    .with_file_name(format!("{name}-{variant}.onnx")),
            )?);
            if assets.layout.split {
                assets.fog_transport = Some(input_file(
                    assets.model.with_file_name(format!("{name}-fog.onnx")),
                )?);
            }
        }
        Ok(assets)
    }

    pub fn launch(&self, lab: &Lab, assets: WeatherAssets, river: bool) -> Result<()> {
        let layout = assets.layout;
        let terrain = layout.preset == TERRAIN;
        let scene = Scene::build(layout.preset, &lab.directory)?;
        let name = Scene::name(layout.preset);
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
        let mut case = assets.case(&scene, lab)?;
        if layout.transport {
            if let Some(hz) = self.field_hz {
                demo.arg("--weather-field-hz").arg(hz.to_string());
            }
            if river || self.replace_shafts {
                demo.arg("--replace-shafts");
            }
            if layout.ambient {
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

/// Validate cross-field requirements before resolving, downloading or opening a runtime.
pub fn validate_cli(cli: &Cli) -> Result<()> {
    ensure!(cli.threads > 0, "threads must be positive");
    ensure!(cli.timeout > 0, "timeout must be positive");
    match &cli.job {
        Job::River(w) | Job::Garden(w) | Job::Terrain(w) => w.demo.validate(cli.out.as_deref())?,
        Job::Sci { demo, .. } => demo.validate(cli.out.as_deref())?,
        Job::Devices => {}
    }
    probe::validate(&cli.target, cli.ep.as_deref(), &cli.option)?;
    if matches!(&cli.job, Job::Devices) {
        ensure!(
            cli.option.is_empty(),
            "--option applies only to model jobs, not device discovery"
        );
    }
    Ok(())
}

pub fn run() -> Result<()> {
    let mut cli = Cli::parse();
    validate_cli(&cli)?;
    let devices_only = matches!(cli.job, Job::Devices);
    let river = matches!(cli.job, Job::River(_));
    let terrain = matches!(cli.job, Job::Terrain(_));
    let weather = match &mut cli.job {
        Job::River(w) | Job::Garden(w) | Job::Terrain(w) => {
            let assets = w.assets(river, terrain)?;
            Some((w, assets))
        }
        Job::Sci { model, .. } => {
            *model = input_file(
                model
                    .canonicalize()
                    .with_context(|| format!("opening {}", model.display()))?,
            )?;
            None
        }
        Job::Devices => None,
    };
    let exe = env::current_exe()?;
    let cache = exe
        .parent()
        .and_then(Path::parent)
        .context("no Cargo target directory")?
        .join("npu");
    let plugins = resolve_plugins(&cli.plugin)?;
    let temp;
    let directory = match cli.out {
        Some(dir) => dir,
        None => {
            temp = tempfile::Builder::new().prefix("vela-npu-").tempdir()?;
            temp.path().to_path_buf()
        }
    };
    fs::create_dir_all(&directory)?;
    let directory = directory.canonicalize()?;
    let timeout = Duration::from_secs(cli.timeout);
    let download = if cli.offline || devices_only {
        Download::LocalOnly
    } else if !plugins.is_empty() || matches!(cli.target, Target::Auto | Target::Cpu) {
        // Unlike the interactive examples, the launcher allows CPU fallback.
        Download::Inference
    } else if cli
        .ep
        .as_deref()
        .is_none_or(|ep| ep == "CoreMLExecutionProvider")
    {
        Download::for_target(&cli.target)
    } else {
        Download::LocalOnly
    };
    let library = runtime::resolve(cli.runtime, &cache, download)?;
    // Discovery loads and registers plugins in a child too: a broken driver can
    // hang or crash before the first probe request is written.
    let discovered = probe::inventory(
        &directory.join("inventory.json"),
        &library,
        &plugins,
        timeout,
    )?;
    let devices = discovered.devices;
    if devices_only {
        let visible = probe::filter_devices(devices, cli.target, cli.ep.as_deref(), &cli.option)?;
        println!(
            "{}",
            serde_json::to_string_pretty(
                &json!({"runtime": library, "build": discovered.build, "devices": visible})
            )?
        );
        return Ok(());
    }
    let lab = Lab {
        directory,
        runtime: library,
        plugins,
        threads: cli.threads,
        selections: probe::candidates(devices, cli.target, cli.ep.as_deref(), cli.option)?,
        timeout,
    };
    if let Some((w, assets)) = weather {
        return w.launch(&lab, assets, river);
    }
    if let Job::Sci { model, sync, demo } = cli.job {
        let mut case = lab.case(model, PathBuf::new());
        let result = lab.select("sci", &mut case, Mode::Sci)?;
        let mut cmd = Scene::build(2, &lab.directory)?.demo()?;
        cmd.arg(if sync { "--sci-sync" } else { "--sci" })
            .arg(result.request);
        return demo.show(cmd, false);
    }
    Ok(())
}
