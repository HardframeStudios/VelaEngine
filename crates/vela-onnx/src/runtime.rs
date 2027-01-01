use crate::{Endpoint, Target};
use anyhow::{Context, Result, ensure};
use ort::{
    device::Device,
    environment::Environment,
    memory::Allocator,
    session::{
        HasSelectedOutputs, OutputSelector, RunOptions, Session, SessionOutputs,
        builder::SessionBuilder,
    },
    value::{Outlet, PrimitiveTensorElementType, Shape, Tensor, TensorElementType, TensorRef},
};
use std::{
    env,
    fmt::Debug,
    path::{Path, PathBuf},
    sync::Mutex,
};

#[derive(Clone)]
pub struct Runtime {
    pub env: Environment,
    pub library: PathBuf,
    pub threads: usize,
}

// ort accepts a single environment for the lifetime of the process. Cache only
// success: probing before a game has installed its runtime must be recoverable.
pub static RUNTIME: Mutex<Option<Runtime>> = Mutex::new(None);

impl Runtime {
    /// Use the initialized runtime, `ORT_DYLIB_PATH`, or a library packaged next
    /// to the executable. Do not search the current working directory.
    pub fn shared() -> Result<Self> {
        if let Some(runtime) = RUNTIME
            .lock()
            .map_err(|_| anyhow::anyhow!("ONNX runtime lock poisoned"))?
            .as_ref()
        {
            return Ok(runtime.clone());
        }
        let path = match env::var_os("ORT_DYLIB_PATH") {
            Some(path) => PathBuf::from(path),
            None => env::current_exe()?.with_file_name(format!(
                "{}onnxruntime{}",
                env::consts::DLL_PREFIX,
                env::consts::DLL_SUFFIX
            )),
        };
        Self::open(path)
    }

    /// Call during loading to set an explicit library or register vendor plugins
    /// via `env.register_ep_library(...)` before device discovery.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let library = path.canonicalize().with_context(|| {
            format!(
                "ONNX Runtime not found at {}; set ORT_DYLIB_PATH",
                path.display()
            )
        })?;
        let mut shared = RUNTIME
            .lock()
            .map_err(|_| anyhow::anyhow!("ONNX runtime lock poisoned"))?;
        if let Some(runtime) = shared.as_ref() {
            ensure!(
                runtime.library == library,
                "ONNX Runtime already loaded from {}",
                runtime.library.display()
            );
            return Ok(runtime.clone());
        }
        let env = ort::init_from(&library)?.with_telemetry(false).build()?;
        let runtime = Self {
            env,
            library,
            threads: 1,
        };
        *shared = Some(runtime.clone());
        Ok(runtime)
    }

    pub fn devices(&self) -> Result<Vec<Endpoint>> {
        Ok(self
            .env
            .devices()
            .map(|d| Endpoint::describe(&d))
            .collect::<ort::Result<_>>()?)
    }

    pub fn load(&self, path: impl AsRef<Path>, target: Target) -> Result<Model> {
        let path = path.as_ref();
        ensure!(path.is_file(), "missing ONNX model {}", path.display());
        self.create(target, |mut builder| Ok(builder.commit_from_file(path)?))
    }

    pub fn from_bytes(&self, bytes: &[u8], target: Target) -> Result<Model> {
        self.create(target, |mut builder| Ok(builder.commit_from_memory(bytes)?))
    }

    pub fn create(
        &self,
        target: Target,
        mut build: impl FnMut(SessionBuilder) -> Result<Session>,
    ) -> Result<Model> {
        let devices = self.devices()?;
        let mut rejection = format!("no matching ONNX device for {target:?}");
        for endpoint in matching_endpoints(&devices, &target) {
            match endpoint
                .builder(&self.env, self.threads, &[], false)
                .and_then(&mut build)
            {
                Ok(session) => {
                    return Ok(Model {
                        session,
                        endpoint: endpoint.clone(),
                        fallback: None,
                    });
                }
                Err(error) => {
                    rejection = format!(
                        "{} {} #{}: {error:#}",
                        endpoint.kind, endpoint.provider, endpoint.id
                    )
                }
            }
        }
        ensure!(target == Target::Auto, "{rejection}");
        let endpoint = devices
            .into_iter()
            .find(|d| d.provider == CPU_PROVIDER)
            .with_context(|| format!("{rejection}; CPU provider unavailable"))?;
        let session = build(endpoint.builder(&self.env, self.threads, &[], false)?)
            .with_context(|| format!("{rejection}; CPU rejected the model"))?;
        Ok(Model {
            session,
            endpoint,
            fallback: Some(rejection),
        })
    }
}

pub const CPU_PROVIDER: &str = "CPUExecutionProvider";
pub const WEBGPU_PROVIDER: &str = "WebGpuExecutionProvider";

/// Prefer native hardware GPU execution providers (CoreML, CUDA, DirectML,
/// ROCm, OpenVINO, etc.) over the generic WebGPU bridge for `Target::Gpu`.
pub fn gpu_priority(endpoint: &Endpoint) -> u8 {
    u8::from(endpoint.provider == WEBGPU_PROVIDER)
}

/// Filter discovered endpoints for `target`, ordering native GPU EPs before
/// WebGPU when `Target::Gpu` is requested while keeping `Target::Exact` exact.
pub fn matching_endpoints<'a>(devices: &'a [Endpoint], target: &Target) -> Vec<&'a Endpoint> {
    let mut matched = Vec::with_capacity(devices.len());
    matched.extend(devices.iter().filter(|d| match target {
        Target::Auto | Target::Npu => d.kind == "NPU",
        Target::Gpu => d.kind == "GPU",
        Target::Cpu => d.provider == CPU_PROVIDER,
        Target::Exact(want) => *d == want,
    }));
    if matches!(target, Target::Gpu) {
        matched.sort_by_key(|endpoint| gpu_priority(endpoint));
    }
    matched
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

    /// Always bind a device, including for the CPU baseline. An empty builder
    /// asks for MaxEfficiency, which can silently choose an accelerator.
    pub fn builder(
        &self,
        env: &Environment,
        threads: usize,
        extra: &[(String, String)],
        coreml_cpu: bool,
    ) -> Result<SessionBuilder> {
        ensure!(threads > 0, "threads must be positive");
        let device = env
            .devices()
            .find(|d| Self::describe(d).is_ok_and(|found| found == *self))
            .context("requested ONNX device disappeared")?;
        let builder = Session::builder(env)?
            .with_intra_threads(threads)
            .map_err(ort::Error::<()>::from)?
            .with_intra_op_spinning(false)
            .map_err(ort::Error::<()>::from)?;
        let ep = &self.provider;
        if ep == CPU_PROVIDER {
            ensure!(
                !coreml_cpu && extra.is_empty(),
                "CPU reference takes no EP options"
            );
            return Ok(builder
                .with_devices([device], None)
                .map_err(ort::Error::<()>::from)?);
        }
        let mut options = Vec::with_capacity(extra.len() + 3);
        if ep == "CoreMLExecutionProvider" {
            // Exclude Metal on ANE. Core ML can still schedule work on its own
            // CPU; selecting a provider is not evidence of hardware execution.
            let units = match (coreml_cpu, self.kind.as_str()) {
                (true, _) => "CPUOnly",
                (_, "NPU") => "CPUAndNeuralEngine",
                (_, "GPU") => "CPUAndGPU",
                _ => anyhow::bail!("unexpected Core ML endpoint: {self:?}"),
            };
            for (key, value) in [
                ("MLComputeUnits", units),
                ("RequireStaticInputShapes", "1"),
                ("ModelFormat", "MLProgram"),
            ] {
                options.push((format!("{ep}.{key}"), value.to_string()));
            }
        } else {
            ensure!(!coreml_cpu, "CPUOnly is a Core ML control");
        }
        for (key, value) in extra {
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
            .map_err(ort::Error::<()>::from)?)
    }
}

/// Public session for arbitrary inputs, shapes and outputs. Use `fixed` or
/// `worker` for the common case of one static tensor in and one out.
pub struct Model {
    pub session: Session,
    pub endpoint: Endpoint,
    pub fallback: Option<String>,
}

impl Model {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Runtime::shared()?.load(path, Target::Auto)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Runtime::shared()?.from_bytes(bytes, Target::Auto)
    }

    pub fn fixed<T: PrimitiveTensorElementType + Debug>(self) -> Result<Fixed> {
        Fixed::new::<T>(self.session)
    }
}

pub fn tensor(outlets: &[Outlet]) -> Result<(Shape, TensorElementType)> {
    let [outlet] = outlets else {
        anyhow::bail!("expected one input and one output; use Model.session for multiple tensors");
    };
    let dtype = outlet.dtype();
    let shape = dtype.tensor_shape().context("expected tensor")?;
    let element = dtype.tensor_type().context("missing element type")?;
    let count = shape
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(usize::try_from(dim).ok()?));
    ensure!(
        count.is_some_and(|n| n > 0 && n <= isize::MAX as usize / size_of::<u128>()),
        "expected static, addressable shape, got {shape:?}"
    );
    Ok((shape.clone(), element))
}

pub struct Fixed {
    pub session: Session,
    pub shape: Shape,
    pub output: Shape,
    pub run: RunOptions<HasSelectedOutputs>,
}

impl Fixed {
    pub fn new<T: PrimitiveTensorElementType + Debug>(session: Session) -> Result<Self> {
        let (shape, input_type) = tensor(session.inputs())?;
        let (output, output_type) = tensor(session.outputs())?;
        ensure!(
            input_type == T::into_tensor_element_type() && output_type == input_type,
            "expected {:?} input/output, got {input_type:?}/{output_type:?}",
            T::into_tensor_element_type()
        );
        let preallocated = Tensor::<T>::new(&Allocator::default(), output.clone())?;
        let selector =
            OutputSelector::default().preallocate(session.outputs()[0].name(), preallocated);
        Ok(Self {
            session,
            shape,
            output,
            run: RunOptions::new()?.with_outputs(selector),
        })
    }

    pub fn predict<T: PrimitiveTensorElementType + Debug + Clone + 'static>(
        &mut self,
        input: &[T],
    ) -> ort::Result<SessionOutputs<'_>> {
        let tensor = TensorRef::from_array_view((&*self.shape, input))?;
        self.session
            .run_with_options(ort::inputs![tensor], &self.run)
    }
}
