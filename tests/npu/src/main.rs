//! Native measurement process for `uv run tests/npu/lab.py`. One JSON request per
//! process so the runtime library, compiled model and device options cannot leak
//! between cases. Use the request file directly to repeat a case under a profiler.
#[cfg(feature = "render")]
#[path = "../../../examples/render_methods/assets.rs"]
pub mod assets;
#[cfg(feature = "render")]
#[path = "../../../examples/render_methods/metrics.rs"]
pub mod metrics;
pub mod provider;
#[cfg(feature = "render")]
pub mod render;
#[cfg(feature = "render")]
#[path = "../../../examples/render_methods/scenes.rs"]
pub mod scenes;
pub mod sci;
#[cfg(feature = "staging")]
pub mod staging;
pub mod weather;

use anyhow::{Context, Result, ensure};
use bytemuck::{Pod, cast_slice, cast_slice_mut};
use half::f16;
use ort::{
    memory::Allocator,
    session::{HasSelectedOutputs, OutputSelector, RunOptions, Session, SessionOutputs},
    value::{Outlet, PrimitiveTensorElementType, Shape, Tensor, TensorElementType, TensorRef},
};
use provider::{Endpoint, Selection};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    env, fs,
    io::{self, Read, Write},
    path::PathBuf,
    process::ExitCode,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub runtime: PathBuf,
    #[serde(default)]
    pub plugins: Vec<(String, PathBuf)>,
    pub case: Option<Case>,
    #[cfg(feature = "render")]
    pub render: Option<render::Config>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub model: PathBuf,
    pub input: PathBuf,
    pub output: PathBuf,
    pub selection: Selection,
    pub threads: usize,
    pub warmup: usize,
    pub samples: usize,
    pub staging: bool,
    /// If present, stay warm until the parent finishes a Garden run. Zero = saturation.
    pub worker_hz: Option<u32>,
    /// Grove planting index or mountain range, for --weather-stream only.
    pub weather_preset: Option<u32>,
    /// Optional second graph for live view-dependent light transport.
    pub transport: Option<PathBuf>,
    /// Optional ray-only graph for camera motion between field updates.
    pub fog_transport: Option<PathBuf>,
}

pub fn main() -> Result<ExitCode> {
    let mut args = env::args_os().skip(1);
    let path = args.next().map(PathBuf::from).context(
        "usage: vela-npu request.json [runtime-library] (see uv run tests/npu/lab.py --help)",
    )?;
    let request: Request = serde_json::from_slice(&fs::read(&path)?)?;
    let directory = path.parent().context("request path has no parent")?;
    let option = args.next();
    let mode = option.as_deref().and_then(std::ffi::OsStr::to_str);
    let stream = matches!(mode, Some("--sci-stream" | "--weather-stream"));
    let runtime = option
        .as_ref()
        .filter(|_| !stream)
        .map_or(request.runtime, PathBuf::from);
    let env = ort::init_from(runtime)?.with_telemetry(false).build()?;
    for (name, path) in request.plugins {
        env.register_ep_library(name, path)?;
    }
    let Some(mut case) = request.case else {
        ensure!(!stream, "stream needs a model request, not an inventory");
        #[cfg(feature = "render")]
        if let Some(config) = request.render {
            config.validate()?;
            let data = match (config.morph, config.shadow) {
                (Some(morph), _) => morph.projection(directory)?,
                (_, Some(shadow)) => shadow.fit(&config)?,
                _ => config.projection()?,
            };
            println!("{data}");
            return Ok(ExitCode::SUCCESS);
        }
        let devices = env
            .devices()
            .map(|d| Endpoint::describe(&d))
            .collect::<ort::Result<Vec<_>>>()?;
        println!("{}", json!({"devices": devices, "build": ort::info()}));
        return Ok(ExitCode::SUCCESS);
    };
    // A fixture bundle can move between machines. Only the runtime, plugins
    // and selected endpoint need to refer to the host that runs the model.
    case.model = directory.join(case.model);
    case.input = directory.join(case.input);
    case.output = directory.join(case.output);
    case.transport = case.transport.map(|path| directory.join(path));
    case.fog_transport = case.fog_transport.map(|path| directory.join(path));
    ensure!(
        case.fog_transport.is_none() || case.transport.is_some(),
        "fog transport requires a full transport graph"
    );
    ensure!(case.samples > 0, "samples must be positive");
    let start = Instant::now();
    let session = match case.selection.session(&env, &case.model, case.threads) {
        Ok(session) => session,
        // Optional providers can legitimately reject a graph. Keep that distinct
        // from bad input, a broken driver during inference or a failed GPU check.
        Err(error) if case.selection.endpoint.is_some() && error.is::<ort::Error>() => {
            eprintln!("session rejected: {error}");
            return Ok(ExitCode::from(2));
        }
        Err(error) => return Err(error),
    };
    let load_ms = start.elapsed().as_secs_f64() * 1e3;
    let (input, element) = tensor(session.inputs())?;
    let (output, out_element) = tensor(session.outputs())?;
    ensure!(element == out_element, "input/output precision mismatch");
    if stream {
        ensure!(
            element == TensorElementType::Float16,
            "stream requires FP16"
        );
        let model = Model::new::<f16>(session, input, output)?;
        if mode == Some("--weather-stream") {
            weather::stream(model, &case, &env)?;
        } else {
            sci::stream(model)?;
        }
        return Ok(ExitCode::SUCCESS);
    }
    #[cfg(feature = "render")]
    if let Some(config) = request.render {
        ensure!(
            element == TensorElementType::Float16,
            "expected FP16 projection"
        );
        let model = Model::new::<f16>(session, input, output)?;
        let mut report = config.measure(&case, model)?;
        report["load_ms"] = json!(load_ms);
        println!("{report}");
        return Ok(ExitCode::SUCCESS);
    }
    let mut report = match element {
        TensorElementType::Float16 => case.measure::<f16>(session, input, output)?,
        TensorElementType::Float32 => case.measure::<f32>(session, input, output)?,
        _ => anyhow::bail!("expected FP16 or FP32 I/O, got {element:?}"),
    };
    report["load_ms"] = json!(load_ms);
    println!("{report}");
    Ok(ExitCode::SUCCESS)
}

pub fn tensor(outlets: &[Outlet]) -> Result<(Shape, TensorElementType)> {
    let [outlet] = outlets else {
        anyhow::bail!("expected one input and one output");
    };
    let dtype = outlet.dtype();
    let shape = dtype.tensor_shape().context("expected tensor")?;
    ensure!(
        shape.iter().all(|&n| n > 0),
        "expected static shape, got {shape:?}"
    );
    Ok((
        shape.clone(),
        dtype.tensor_type().context("missing element type")?,
    ))
}

pub struct Model {
    pub session: Session,
    pub shape: Shape,
    pub run: RunOptions<HasSelectedOutputs>,
}

impl Model {
    pub fn new<T: PrimitiveTensorElementType + Pod + std::fmt::Debug>(
        session: Session,
        shape: Shape,
        output: Shape,
    ) -> Result<Self> {
        let preallocated = Tensor::<T>::new(&Allocator::default(), output)?;
        let selector =
            OutputSelector::default().preallocate(session.outputs()[0].name(), preallocated);
        Ok(Self {
            session,
            shape,
            run: RunOptions::new()?.with_outputs(selector),
        })
    }

    pub fn predict<T: PrimitiveTensorElementType + Pod + std::fmt::Debug>(
        &mut self,
        input: &[T],
    ) -> ort::Result<SessionOutputs<'_>> {
        let tensor = TensorRef::from_array_view((&*self.shape, input))?;
        self.session
            .run_with_options(ort::inputs![tensor], &self.run)
    }
}

impl Case {
    pub fn measure<T: PrimitiveTensorElementType + Pod + std::fmt::Debug>(
        &self,
        session: Session,
        shape: Shape,
        output: Shape,
    ) -> Result<Value> {
        let mut input = vec![T::zeroed(); shape.num_elements()];
        let mut file = fs::File::open(&self.input)?;
        ensure!(
            file.metadata()?.len() == size_of_val(&*input) as u64,
            "wrong input byte count"
        );
        file.read_exact(cast_slice_mut(&mut input))?;
        let mut model = Model::new::<T>(session, shape, output)?;
        let first = Instant::now();
        model.predict(&input)?;
        let cold_ms = first.elapsed().as_secs_f64() * 1e3;
        let mut infer = || {
            model.predict(&input)?;
            Ok(())
        };
        if let Some(hz) = self.worker_hz {
            for _ in 0..self.warmup {
                infer()?;
            }
            return worker(hz, infer);
        }
        let inference = self.time(infer)?;
        // Keep validation and disk I/O out of the timed path.
        let result = model.predict(&input)?;
        let bytes = cast_slice(result[0].try_extract_tensor::<T>()?.1);
        fs::write(&self.output, bytes)?;
        drop(result);
        let staging = if self.staging {
            #[cfg(feature = "staging")]
            {
                staging::measure(self, &input, &mut model)?
            }
            #[cfg(not(feature = "staging"))]
            anyhow::bail!("rebuild with --features staging");
        } else {
            Value::Null
        };
        Ok(json!({"cold_ms": cold_ms, "inference": inference, "staging": staging}))
    }

    pub fn time(&self, mut run: impl FnMut() -> Result<()>) -> Result<Value> {
        for _ in 0..self.warmup {
            run()?;
        }
        let mut times = Vec::with_capacity(self.samples);
        for _ in 0..self.samples {
            let start = Instant::now();
            run()?;
            times.push(start.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_unstable_by(f64::total_cmp);
        let percentile = |p: usize| times[(times.len() * p).div_ceil(100) - 1];
        Ok(json!({"p50_ms": percentile(50), "p95_ms": percentile(95), "samples": times.len()}))
    }
}

/// One in flight, no backlog. A missed deadline does not queue work for catch-up.
pub fn worker(hz: u32, mut infer: impl FnMut() -> Result<()>) -> Result<Value> {
    let (stop, done) = mpsc::sync_channel(1);
    thread::spawn(move || {
        let _ = io::stdin().read_exact(&mut [0]);
        let _ = stop.send(());
    });
    println!("ready");
    io::stdout().flush()?;
    let start = Instant::now();
    let mut count = 0_u64;
    let mut busy = Duration::ZERO;
    let period = Duration::from_secs_f64(if hz == 0 { 0.0 } else { 1.0 / f64::from(hz) });
    let mut deadline = start;
    loop {
        let tick = Instant::now();
        infer()?;
        count += 1;
        busy += tick.elapsed();
        // Keep the original cadence across small timer overshoots. Drop the
        // backlog rather than issuing a burst after a slow prediction.
        deadline = (deadline + period).max(Instant::now());
        if !matches!(
            done.recv_timeout(deadline.saturating_duration_since(Instant::now())),
            Err(mpsc::RecvTimeoutError::Timeout)
        ) {
            break;
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    Ok(
        json!({"jobs": count, "jobs_per_second": count as f64 / seconds, "busy_fraction": busy.as_secs_f64() / seconds}),
    )
}
