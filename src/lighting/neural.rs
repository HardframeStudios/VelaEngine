//! Optional off-thread volumetric light transport. The same scene components
//! and HDR resolve work with or without a native ONNX provider.
use super::{LightingPipeline, STAGE_FROXEL_FOG, STAGE_HEIGHT_FOG, STAGE_LOCAL_FOG};
use glam::Vec3;
use std::{sync::Arc, time::Duration};
use vela_onnx::{
    Endpoint, Target,
    anyhow::{Result, ensure},
};

#[cfg(not(target_arch = "wasm32"))]
pub mod field;
#[cfg(not(target_arch = "wasm32"))]
pub mod transport;

/// Optional procedural input in world units. Called on the inference thread,
/// once per froxel. It can also supply only light (e.g. an animated sign).
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub position: Vec3,
    pub ray: Vec3,
    pub time: Duration,
}

#[derive(Clone, Copy, Debug)]
pub struct Medium {
    /// Additional extinction per world unit. Zero leaves the scene density alone.
    pub density: f32,
    pub albedo: Vec3,
    /// Emission per unit optical depth, in linear RGB.
    pub emission: Vec3,
    /// Henyey-Greenstein anisotropy of the additional medium.
    pub phase_g: f32,
    /// Additional incident linear RGB, also applied to the scene's media.
    pub illumination: Vec3,
    /// Directional visibility in [0, 1], e.g. from a game's height/occlusion field.
    pub sun_visibility: f32,
}

impl Default for Medium {
    fn default() -> Self {
        Self {
            density: 0.,
            albedo: Vec3::ONE,
            emission: Vec3::ZERO,
            phase_g: 0.,
            illumination: Vec3::ZERO,
            sun_visibility: 1.,
        }
    }
}

#[derive(Clone)]
pub struct NeuralLighting {
    /// Auto: use an NPU or keep the ordinary GPU froxel pass. Never run the
    /// model on the CPU or GPU unless that device was requested explicitly.
    pub target: Target,
    /// Embedded optical transport by default. Custom graphs must implement
    /// the same static FP16 channel layout; XY and slice count may differ.
    pub model: Option<Arc<[u8]>>,
    pub field: Option<Arc<dyn Fn(Sample) -> Medium + Send + Sync>>,
    /// Maximum submissions per second. Zero means as fast as results arrive.
    pub update_hz: u32,
    /// Reject stale predictions instead of dragging a volume across a camera cut.
    pub max_age: Duration,
    pub max_translation: f32,
    pub max_rotation_radians: f32,
}

impl Default for NeuralLighting {
    fn default() -> Self {
        Self {
            target: Target::Auto,
            model: None,
            field: None,
            update_hz: 30,
            max_age: Duration::from_millis(150),
            // Allow a moving camera to cross one 30 Hz interval plus worker
            // latency. Reprojection handles the drift; larger cuts start fresh.
            max_translation: 1.75,
            max_rotation_radians: 10_f32.to_radians(),
        }
    }
}

impl NeuralLighting {
    /// Minimum time between requests while the current volume is usable.
    pub fn update_interval(&self) -> Duration {
        Duration::from_secs(1)
            .checked_div(self.update_hz)
            .unwrap_or_default()
    }

    pub fn with_field(mut self, field: impl Fn(Sample) -> Medium + Send + Sync + 'static) -> Self {
        self.field = Some(Arc::new(field));
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NeuralStatus {
    Ready(Endpoint),
    /// The conventional renderer is active. No inference worker is running.
    Fallback(String),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub submissions: u64,
    pub uploads: u64,
    pub rejected: u64,
    pub accelerated_frames: u64,
    pub native_frames: u64,
    /// Whether the last prepared frame actually sampled an ONNX volume.
    pub using_onnx: bool,
    pub last_inference: Duration,
    pub last_worker: Duration,
    pub lights: usize,
    pub volumes: usize,
}

pub struct Lighting {
    pub status: NeuralStatus,
    pub stats: Stats,
    /// Switch to native fog without unloading the model or changing scene settings.
    pub paused: bool,
    pub added_stages: u32,
    #[cfg(not(target_arch = "wasm32"))]
    pub transport: Option<transport::Transport>,
}

impl LightingPipeline {
    /// Call once at level load. Enables height/local/froxel stages for `render`;
    /// no second scene description, model training, child process or frame hook.
    /// Manual `prepare` callers should pass `pipeline.settings` as usual.
    pub fn enable_neural_lighting(&mut self, options: NeuralLighting) -> Result<NeuralStatus> {
        ensure!(
            self.neural.is_none(),
            "disable the current neural lighting pass first"
        );
        ensure!(
            self.renderer.volumetric.external_froxels.is_none(),
            "external froxel texture already bound"
        );
        ensure!(
            options.max_translation.is_finite()
                && options.max_translation >= 0.
                && (0.0..=std::f32::consts::PI).contains(&options.max_rotation_radians)
                && !options.max_age.is_zero(),
            "invalid neural lighting history limits"
        );
        let auto = options.target == Target::Auto;
        #[cfg(not(target_arch = "wasm32"))]
        let load = transport::Transport::load(&self.renderer.device, options);
        #[cfg(target_arch = "wasm32")]
        let load: Result<(Endpoint, ())> = Err(vela_onnx::anyhow::anyhow!(
            "native ONNX Runtime unavailable on the web"
        ));
        let (status, transport) = match load {
            Ok((endpoint, pass)) => (NeuralStatus::Ready(endpoint), Some(pass)),
            Err(error) if auto => (NeuralStatus::Fallback(format!("{error:#}")), None),
            Err(error) => return Err(error),
        };
        #[cfg(target_arch = "wasm32")]
        let _ = transport;
        let stages = STAGE_HEIGHT_FOG | STAGE_LOCAL_FOG | STAGE_FROXEL_FOG;
        let added_stages = stages & !self.settings.stages;
        self.settings.set_stage(stages, true);
        self.neural = Some(Box::new(Lighting {
            status: status.clone(),
            stats: Stats::default(),
            paused: false,
            added_stages,
            #[cfg(not(target_arch = "wasm32"))]
            transport,
        }));
        Ok(status)
    }

    /// Restore stages this pass enabled. Never remove another producer's view.
    pub fn disable_neural_lighting(&mut self) {
        if let Some(lighting) = self.neural.take() {
            self.settings.set_stage(lighting.added_stages, false);
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(pass) = &lighting.transport
                && self.renderer.volumetric.external_froxels.as_ref() == Some(&pass.view)
            {
                self.renderer.set_external_froxels(None);
            }
        }
    }
}
