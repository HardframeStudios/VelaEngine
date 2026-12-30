//! Vela multi-stage lighting and shadowing crate.
//!
//! All capabilities are modular and gated behind additive Cargo features:
//! `csm`, `shadow-cache`, `hdr`, `gtao`, `contact-shadows`, `clustered-lights`,
//! `software`, and `gpu`. Coordinates are right-handed (`+Y` up, `-Z` forward)
//! with Reverse-Z depth (`1.0` near, `0.0` far).

pub use glam;
#[cfg(any(feature = "contracts", feature = "gpu"))]
pub use vela_shader;

#[cfg(feature = "baked-light")]
pub mod baked_contracts;
#[cfg(any(feature = "contracts", feature = "gpu"))]
pub mod contracts;
#[cfg(any(feature = "contracts", feature = "gpu"))]
pub mod passes;
#[cfg(feature = "surface-shader")]
pub mod surface_shader;

#[cfg(feature = "csm")]
pub mod csm;

#[cfg(feature = "csm")]
pub mod receivers;

#[cfg(feature = "shadow-cache")]
pub mod cache;

#[cfg(feature = "hdr")]
pub mod split;

#[cfg(feature = "gtao")]
pub mod gtao;

#[cfg(feature = "contact-shadows")]
pub mod contact;

#[cfg(feature = "clustered-lights")]
pub mod cluster;
#[cfg(feature = "local-shadows")]
pub use cluster::LocalShadowConfig;
#[cfg(feature = "clustered-lights")]
pub use cluster::{GpuLocalLight, LightGridConfig, LocalLight, MAX_LOCAL_SHADOWS};
#[cfg(all(feature = "gpu", feature = "local-shadows"))]
pub mod gpu_local_shadows;

#[cfg(feature = "crawlers")]
pub mod gpu_crawlers;
#[cfg(all(feature = "gpu", feature = "mip-blur"))]
pub mod gpu_mip_blur;
#[cfg(feature = "crawlers")]
pub use gpu_crawlers::{CrawlerChunkMeta, CrawlerHdrConfig, CrawlerHdrPass};
#[cfg(feature = "decals")]
pub mod gpu_decals;
#[cfg(feature = "hdr-water")]
pub mod gpu_water;
#[cfg(feature = "decals")]
pub use gpu_decals::{DecalInstance, HdrDecalsConfig, HdrDecalsPass};
#[cfg(feature = "hdr-liquid")]
pub mod gpu_liquid;
#[cfg(feature = "hdr-liquid")]
pub use gpu_liquid::{HdrLiquidConfig, HdrLiquidInputs, HdrLiquidResolve};
#[cfg(feature = "hdr-water")]
pub use gpu_water::{HdrWaterConfig, HdrWaterPass, HdrWaterWave};
#[cfg(feature = "mip-blur")]
pub use split::{HdrBlurMips, MipBlur};
pub mod volumetric;
#[cfg(feature = "sunset-clouds")]
pub use volumetric::SunsetClouds;
pub use volumetric::{
    FogFalloffCurve, FogSettings, FroxelFogConfig, GodRayConfig, HeightFogLayer, LocalFogShape,
    LocalFogVolume, PhaseModel, PrecomputedPhase, WeatherZone, WeatherZoneShape,
};

#[cfg(feature = "ibl")]
pub use vela_ibl as ibl;
pub mod fog_bounds;
#[cfg(all(feature = "ibl", feature = "gpu"))]
pub mod gpu_ibl;
pub mod simd_fog;
pub mod simd_fog_cull;

#[cfg(feature = "software")]
pub mod software;

#[cfg(feature = "gpu")]
pub mod gpu;
#[cfg(all(feature = "gpu", feature = "vertex-colors"))]
pub mod gpu_vertex_colors;

#[cfg(feature = "baked-light")]
pub mod gpu_baked;
#[cfg(all(feature = "baked-light", feature = "hdr-transparency"))]
pub mod gpu_baked_blend;
#[cfg(feature = "surface-shader")]
pub mod gpu_surface;

#[cfg(feature = "gpu")]
pub mod gpu_coverage;
#[cfg(feature = "gpu")]
pub mod gpu_cull;

#[cfg(feature = "gpu")]
pub mod gpu_layouts;
#[cfg(feature = "gpu")]
pub mod gpu_map_wraps;

#[cfg(feature = "gpu")]
pub mod gpu_passes;

#[cfg(feature = "gpu")]
pub mod gpu_occlusion;

#[cfg(feature = "gpu")]
pub mod gpu_prewarm;

#[cfg(feature = "gpu")]
pub mod gpu_pyramid;

#[cfg(feature = "gpu")]
pub mod gpu_targets;
#[cfg(feature = "gpu")]
pub use gpu_targets::{ScreenViews, reverse_z_shadow_sampler};

#[cfg(feature = "gpu")]
pub mod gpu_timers;

#[cfg(feature = "gpu")]
pub mod audit_probe;

#[cfg(feature = "gpu")]
pub mod gpu_upload;

#[cfg(feature = "baked-light")]
pub mod gpu_baked;
#[cfg(all(feature = "gpu", feature = "hdr"))]
pub mod gpu_vis;

#[cfg(feature = "gpu")]
pub mod volumetric_layouts;

#[cfg(feature = "gpu")]
pub mod gpu_froxel_history;
#[cfg(feature = "gpu")]
pub mod gpu_volumetric;
#[cfg(feature = "gpu")]
pub mod gpu_volumetric_passes;

use glam::{Affine3A, Mat4, Vec3};

/// Stage enablement bitmask shared between CPU orchestration and GPU shaders.
pub const STAGE_CSM: u32 = 1 << 0;
pub const STAGE_SHADOW_CACHE: u32 = 1 << 1;
pub const STAGE_HDR: u32 = 1 << 2;
pub const STAGE_GTAO: u32 = 1 << 3;
pub const STAGE_BENT_NORMAL: u32 = 1 << 4;
pub const STAGE_CONTACT_SHADOWS: u32 = 1 << 5;
pub const STAGE_CLUSTERED_LIGHTS: u32 = 1 << 6;
pub const STAGE_HEIGHT_FOG: u32 = 1 << 7;
pub const STAGE_LOCAL_FOG: u32 = 1 << 8;
pub const STAGE_GOD_RAYS: u32 = 1 << 9;
pub const STAGE_FROXEL_FOG: u32 = 1 << 10;
pub const STAGE_SSR: u32 = 1 << 11;
pub const STAGE_VOLUMETRICS: u32 =
    STAGE_HEIGHT_FOG | STAGE_LOCAL_FOG | STAGE_GOD_RAYS | STAGE_FROXEL_FOG;
pub const STAGE_ALL: u32 = STAGE_CSM
    | STAGE_SHADOW_CACHE
    | STAGE_HDR
    | STAGE_GTAO
    | STAGE_BENT_NORMAL
    | STAGE_CONTACT_SHADOWS
    | STAGE_CLUSTERED_LIGHTS;
pub const STAGE_ALL_WITH_VOLUMETRICS: u32 = STAGE_ALL | STAGE_VOLUMETRICS;

/// Mobility classification for static vs. dynamic shadow map caching.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Mobility {
    #[default]
    Movable,
    Static,
}

/// Interactive and diagnostic visualization modes for the resolve pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum DebugView {
    #[default]
    Lit = 0,
    Cascades = 1,
    CacheStatus = 2,
    DirectOnly = 3,
    IndirectOnly = 4,
    Gtao = 5,
    BentNormals = 6,
    ContactShadows = 7,
    LightClusters = 8,
    GeometryClusters = 9,
    FogTransmittance = 10,
    VolumetricInscatter = 11,
    LocalFogTiles = 12,
}

impl DebugView {
    pub const ALL: [Self; 13] = [
        Self::Lit,
        Self::Cascades,
        Self::CacheStatus,
        Self::DirectOnly,
        Self::IndirectOnly,
        Self::Gtao,
        Self::BentNormals,
        Self::ContactShadows,
        Self::LightClusters,
        Self::GeometryClusters,
        Self::FogTransmittance,
        Self::VolumetricInscatter,
        Self::LocalFogTiles,
    ];

    pub fn next(self) -> Self {
        let idx = (self as usize + 1) % Self::ALL.len();
        Self::ALL[idx]
    }

    pub fn as_u32(self) -> u32 {
        self as u32
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Lit => "Lit (Final HDR)",
            Self::Cascades => "CSM Cascades",
            Self::CacheStatus => "Shadow Cache Hit/Miss",
            Self::DirectOnly => "Direct Radiance Only",
            Self::IndirectOnly => "Indirect + Bent Normal",
            Self::Gtao => "GTAO Visibility",
            Self::BentNormals => "World Bent Normals",
            Self::ContactShadows => "Contact Shadows",
            Self::LightClusters => "Forward+ Light Clusters",
            Self::GeometryClusters => "Geometry clusters",
            Self::FogTransmittance => "Fog Transmittance",
            Self::VolumetricInscatter => "Volumetric In-Scattering",
            Self::LocalFogTiles => "Local Fog Volume Tiles",
        }
    }
}

/// Directional sun light with physical angular source radius and hemisphere ambient.
#[derive(Clone, Copy, Debug)]
pub struct SunLight {
    /// Unit vector pointing toward the sun in world space.
    pub direction: Vec3,
    pub radiance: Vec3,
    pub sky: Vec3,
    pub ground: Vec3,
    /// Angular radius in radians (Earth's sun ≈ 0.00465). A positive visible
    /// solar disk radius overrides this so the sky and shadows agree.
    pub source_radius: f32,
}

impl SunLight {
    /// Effective angular radius in radians, with the same bound as volumetric shafts.
    pub fn angular_radius(&self, disk_radius: f32) -> f32 {
        let radius = if disk_radius > 0. {
            disk_radius
        } else {
            self.source_radius
        };
        radius.clamp(0., 0.1)
    }
}

impl Default for SunLight {
    fn default() -> Self {
        Self {
            direction: Vec3::new(0.45, 0.78, 0.42).normalize(),
            radiance: Vec3::new(4.2, 3.7, 3.2),
            sky: Vec3::new(0.32, 0.46, 0.72),
            ground: Vec3::new(0.14, 0.10, 0.08),
            source_radius: 0.00465,
        }
    }
}

/// Backend-neutral camera basis and projection parameters for cascade/cluster setup.
#[derive(Clone, Copy, Debug)]
pub struct CameraSliceInput {
    pub view: Affine3A,
    pub projection: Mat4,
    pub eye: Vec3,
    pub forward: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub near: f32,
    pub far: f32,
    pub orthographic: bool,
}

impl CameraSliceInput {
    /// Construct from standard Vela right-handed camera matrices (`-Z` forward).
    pub fn from_matrices(
        view: Affine3A,
        projection: Mat4,
        eye: Vec3,
        near: f32,
        far: f32,
        orthographic: bool,
    ) -> Self {
        let world = view.inverse();
        let right = Vec3::from(world.matrix3.x_axis)
            .try_normalize()
            .unwrap_or(Vec3::X);
        let up = Vec3::from(world.matrix3.y_axis)
            .try_normalize()
            .unwrap_or(Vec3::Y);
        let forward = (-Vec3::from(world.matrix3.z_axis))
            .try_normalize()
            .unwrap_or(Vec3::NEG_Z);
        Self {
            view,
            projection,
            eye,
            forward,
            right,
            up,
            near,
            far,
            orthographic,
        }
    }
}

/// Per-stage GPU execution durations in milliseconds (non-blocking timestamp readback).
#[derive(Clone, Copy, Debug, Default)]
pub struct PassTimings {
    pub sample_seq: u64,
    /// Scene render extent `[width, height]` captured for this timed frame.
    pub extent: [u32; 2],
    /// True if screen targets or resolution-dependent GPU buffers were reallocated on this timed frame.
    pub reallocated: bool,
    /// Union of measured scene passes; excludes gaps and the post composite.
    pub active_ms: Option<f64>,
    /// First scene start through last scene end, including scheduler gaps.
    pub elapsed_ms: Option<f64>,
    /// End-to-end GPU frame span from first scene pass through post/composite.
    pub frame_ms: Option<f64>,
    pub shadows_ms: Option<f64>,
    pub occlusion_early_ms: Option<f64>,
    pub prepass_ms: Option<f64>,
    pub pyramid_ms: Option<f64>,
    pub occlusion_late_ms: Option<f64>,
    pub prepass_late_ms: Option<f64>,
    pub light_grid_ms: Option<f64>,
    pub gtao_ms: Option<f64>,
    pub contact_ms: Option<f64>,
    pub god_rays_ms: Option<f64>,
    pub froxel_fog_ms: Option<f64>,
    pub lighting_ms: Option<f64>,
    pub tonemap_ms: Option<f64>,
    pub local_shadows_ms: Option<f64>,
    pub mip_blur_ms: Option<f64>,
    pub optics_ms: Option<f64>,
    pub post_ms: Option<f64>,
}

impl PassTimings {
    /// Combined duration of the early and late occlusion compute dispatches.
    pub fn occlusion_ms(&self) -> Option<f64> {
        let mut any = false;
        let mut sum = 0.0;
        for t in [self.occlusion_early_ms, self.occlusion_late_ms]
            .into_iter()
            .flatten()
        {
            any = true;
            sum += t;
        }
        any.then_some(sum)
    }

    /// Combined duration of every extra GPU pass added by two-phase occlusion
    /// (early cull, depth pyramid build, late cull, and late prepass).
    pub fn occlusion_overhead_ms(&self) -> Option<f64> {
        let mut any = false;
        let mut sum = 0.0;
        for t in [
            self.occlusion_early_ms,
            self.pyramid_ms,
            self.occlusion_late_ms,
            self.prepass_late_ms,
        ]
        .into_iter()
        .flatten()
        {
            any = true;
            sum += t;
        }
        any.then_some(sum)
    }

    /// Measured time covered by scene passes, counting overlapping work once.
    pub fn total_ms(&self) -> Option<f64> {
        self.active_ms.or_else(|| self.pass_sum_ms())
    }

    /// Sum of individual pass durations. Can exceed elapsed time on tile GPUs.
    pub fn pass_sum_ms(&self) -> Option<f64> {
        let slots = [
            self.shadows_ms,
            self.occlusion_early_ms,
            self.prepass_ms,
            self.pyramid_ms,
            self.occlusion_late_ms,
            self.prepass_late_ms,
            self.light_grid_ms,
            self.gtao_ms,
            self.contact_ms,
            self.god_rays_ms,
            self.froxel_fog_ms,
            self.lighting_ms,
            self.tonemap_ms,
            self.local_shadows_ms,
            self.mip_blur_ms,
            self.optics_ms,
            self.post_ms,
        ];
        let mut any = false;
        let mut sum = 0.0;
        for t in slots.into_iter().flatten() {
            any = true;
            sum += t;
        }
        any.then_some(sum)
    }
}

/// Non-blocking GPU readback of two-phase occlusion culling range counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OcclusionStats {
    pub sample_seq: u64,
    pub candidates: u32,
    pub early_drawn: u32,
    pub late_drawn: u32,
    pub skipped: u32,
}

/// Triangles of clustered meshes that the last sampled frame left out because its buffers were
/// full. Counted before hidden and tiny ones are dropped where a whole cluster was left out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LostTriangles {
    pub camera: u32,
    /// Over all shadow layers on screen, including those drawn in an earlier frame.
    pub shadows: u32,
}

/// Per-frame runtime statistics across all active lighting stages.
#[derive(Clone, Copy, Debug, Default)]
pub struct LightingTelemetry {
    pub timings: PassTimings,
    pub occlusion: OcclusionStats,
    pub lost_triangles: LostTriangles,
    /// Meshes and clouds that are left out because the GPU has no room for them, and mistakes in
    /// baked light.
    pub refused: u32,
    pub active_cascades: u32,
    pub cache_hits_frame: u32,
    pub cache_misses_frame: u32,
    pub cache_hits_total: u64,
    pub cache_misses_total: u64,
    pub static_shadow_instances: u32,
    pub movable_shadow_instances: u32,
    pub visible_local_lights: u32,
    #[cfg(feature = "local-shadows")]
    pub local_shadow_slots: u32,
    #[cfg(feature = "local-shadows")]
    pub local_shadow_renders: u32,
    #[cfg(feature = "local-shadows")]
    pub local_shadow_cache_hits: u32,
    pub grid_cells: u32,
    pub visible_fog_volumes: u32,
    /// Local fog volumes in view beyond the 256 that a frame draws: the farthest of the lowest
    /// priority are left out.
    pub lost_fog_volumes: u32,
    pub active_froxels: u32,
}

/// One-bounce, current-frame screen-space reflections. Enable with `STAGE_SSR`.
#[cfg(feature = "ssr")]
#[derive(Clone, Copy, Debug)]
pub struct SsrConfig {
    /// Maximum world-space ray travel and depth slab thickness.
    pub distance: f32,
    pub thickness: f32,
    pub max_roughness: f32,
    pub strength: f32,
    /// Maximum projected samples per ray, clamped to 1..=64.
    pub steps: u32,
}

#[cfg(feature = "ssr")]
impl Default for SsrConfig {
    fn default() -> Self {
        Self {
            distance: 32.,
            thickness: 0.25,
            max_roughness: 0.5,
            strength: 1.,
            steps: 24,
        }
    }
}

/// How baked light meets the live light around it.
#[cfg(feature = "baked-light")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BakedLightSettings {
    /// How much a surface with a baked sky dims the reflection of the environment by the
    /// share of the open sky it receives: from zero, not at all, to one.
    pub reflection_dimming: f32,
    /// Share of the ambient occlusion of the screen on baked light, which already holds its
    /// own: from zero, none, to one. Useful with coarse maps.
    pub ambient_occlusion: f32,
}

#[cfg(feature = "baked-light")]
impl Default for BakedLightSettings {
    fn default() -> Self {
        Self {
            reflection_dimming: 1.,
            ambient_occlusion: 0.,
        }
    }
}

/// Composable runtime settings for all enabled lighting stages.
#[derive(Clone, Copy, Debug)]
pub struct LightingSettings {
    #[cfg(feature = "ssr")]
    pub ssr: SsrConfig,
    /// Gaussian distance fog in inverse world units, tinted by the sky. Zero disables it.
    pub fog_density: f32,
    /// Strength of fine object-space mottling on rough surfaces (0..1).
    pub surface_grain: f32,
    pub stages: u32,
    pub debug_view: DebugView,
    pub exposure: f32,
    /// Toggle for per-cascade cluster culling in shadow caster passes (used by Stage 2).
    pub clustered_shadows: bool,
    /// Draw solid surfaces of the prepass with a shader that cannot discard, sooner on a
    /// tile-based GPU. On an Apple GPU the picture is then almost the same, not the same: face
    /// normals come out otherwise in some pixels and change from frame to frame. Without it,
    /// the default, everything is drawn with the shader for cutouts.
    pub split_cutouts: bool,
    /// The same for shadows, whose solid casters then have no fragment shader at all.
    pub split_shadow_cutouts: bool,
    pub fog: volumetric::FogSettings,
    pub god_rays: volumetric::GodRayConfig,
    pub froxel_fog: volumetric::FroxelFogConfig,
    #[cfg(feature = "csm")]
    pub csm: csm::CascadeConfig,
    #[cfg(feature = "shadow-cache")]
    pub cache: cache::CascadeCacheConfig,
    #[cfg(feature = "hdr")]
    pub hdr: split::HdrConfig,
    #[cfg(feature = "gtao")]
    pub gtao: gtao::GtaoConfig,
    #[cfg(feature = "contact-shadows")]
    pub contact: contact::ContactShadowConfig,
    #[cfg(feature = "clustered-lights")]
    pub light_grid: cluster::LightGridConfig,
    #[cfg(feature = "local-shadows")]
    pub local_shadows: cluster::LocalShadowConfig,
    #[cfg(feature = "baked-light")]
    pub baked: BakedLightSettings,
}

impl Default for LightingSettings {
    fn default() -> Self {
        Self {
            #[cfg(feature = "ssr")]
            ssr: SsrConfig::default(),
            fog_density: 0.0,
            surface_grain: 0.,
            stages: Self::compiled_stage_mask() & STAGE_ALL,
            debug_view: DebugView::Lit,
            exposure: 1.0,
            clustered_shadows: true,
            split_cutouts: false,
            split_shadow_cutouts: true,
            fog: volumetric::FogSettings::default(),
            god_rays: volumetric::GodRayConfig::default(),
            froxel_fog: volumetric::FroxelFogConfig::default(),
            #[cfg(feature = "csm")]
            csm: csm::CascadeConfig::default(),
            #[cfg(feature = "shadow-cache")]
            cache: cache::CascadeCacheConfig::default(),
            #[cfg(feature = "hdr")]
            hdr: split::HdrConfig::default(),
            #[cfg(feature = "gtao")]
            gtao: gtao::GtaoConfig::default(),
            #[cfg(feature = "contact-shadows")]
            contact: contact::ContactShadowConfig::default(),
            #[cfg(feature = "clustered-lights")]
            light_grid: cluster::LightGridConfig::default(),
            #[cfg(feature = "local-shadows")]
            local_shadows: cluster::LocalShadowConfig::default(),
            #[cfg(feature = "baked-light")]
            baked: BakedLightSettings::default(),
        }
    }
}

impl LightingSettings {
    /// Low-cost shading preset that preserves native resolution and primary lighting:
    /// disables local-light god rays (`god_rays.local_light_steps = 0`), GTAO spatial
    /// filtering (`gtao.spatial_filter = false`), screen-space contact shadows
    /// (`contact.enabled = false`), and sun PCSS filtering (`csm.pcf_radius_texels = 0.0`),
    /// and lowers directional god-ray steps (`god_rays.steps <= 8`) and SSR steps
    /// (`ssr.steps <= 12`). Disabling local-light shafts is noticeable in foggy scenes
    /// with local lights.
    pub fn low() -> Self {
        Self::default().with_low_quality()
    }

    /// Apply the low-cost quality preset onto an existing [`LightingSettings`].
    pub fn with_low_quality(mut self) -> Self {
        self.god_rays.steps = self.god_rays.steps.min(8);
        self.god_rays.local_light_steps = 0;
        #[cfg(feature = "gtao")]
        {
            self.gtao.spatial_filter = false;
        }
        #[cfg(feature = "contact-shadows")]
        {
            self.contact.enabled = false;
        }
        #[cfg(feature = "csm")]
        {
            self.csm.pcf_radius_texels = 0.0;
        }
        #[cfg(feature = "ssr")]
        {
            self.ssr.steps = self.ssr.steps.min(12);
        }
        self
    }

    /// Mask of stages compiled into this build via Cargo features.
    pub const fn compiled_stage_mask() -> u32 {
        (if cfg!(feature = "csm") { STAGE_CSM } else { 0 })
            | (if cfg!(feature = "shadow-cache") {
                STAGE_SHADOW_CACHE
            } else {
                0
            })
            | (if cfg!(feature = "hdr") { STAGE_HDR } else { 0 })
            | (if cfg!(feature = "ssr") { STAGE_SSR } else { 0 })
            | (if cfg!(feature = "gtao") {
                STAGE_GTAO | STAGE_BENT_NORMAL
            } else {
                0
            })
            | (if cfg!(feature = "contact-shadows") {
                STAGE_CONTACT_SHADOWS
            } else {
                0
            })
            | (if cfg!(feature = "clustered-lights") {
                STAGE_CLUSTERED_LIGHTS
            } else {
                0
            })
            | (if cfg!(feature = "volumetric-fog") {
                STAGE_VOLUMETRICS
            } else if cfg!(feature = "height-fog") {
                STAGE_HEIGHT_FOG
            } else {
                0
            })
    }

    pub fn stage_enabled(&self, stage: u32) -> bool {
        (self.stages & Self::compiled_stage_mask() & stage) == stage
    }

    pub fn set_stage(&mut self, stage: u32, enabled: bool) {
        let allowed = stage & Self::compiled_stage_mask();
        if enabled {
            self.stages |= allowed;
        } else {
            self.stages &= !allowed;
        }
    }

    pub fn toggle_stage(&mut self, stage: u32) -> bool {
        let next = !self.stage_enabled(stage);
        self.set_stage(stage, next);
        next
    }
}

pub mod lit_flags;
pub use lit_flags::*;

/// Shared Group 0 GLSL 450 header (`LitFrame`, `GpuLocalLight`, bindings `0..=19`,
/// `lit_csm_shadow`, and `eval_clustered_local_lights`) for build-time custom effects
/// binding `pipe.renderer.lit_bg`.
pub const LIT_GROUP0_GLSL: &str = include_str!("shaders/lit_group0.glsl");

/// Directory containing `lit_group0.glsl` and its `#include`d lighting helpers
/// (`common.glsl`, `fog_common.glsl`, `volume_shadow.glsl`, `local_lights.glsl`).
/// Pass to `vela_shader::preprocess_file_with_includes` in `build.rs`.
pub fn shader_include_dir() -> &'static std::path::Path {
    std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/shaders"))
}

/// Preprocessor defines matching the enabled `vela-lighting` Cargo features for Group 0 GLSL shaders.
pub const fn lit_group0_defines() -> [(bool, &'static str); 20] {
    LitGroup0Flags::compiled().defines()
}

/// Optional extra spotlight for linear-HDR passes (`HdrWaterPass`, `CrawlerHdrPass`, `HdrDecalsPass`)
/// so scenes using custom deferred flashlight projectors can shade transparent/procedural HDR
/// passes directly alongside Group 0 clustered lights. `range <= 0.0` disables the light.
#[derive(Clone, Copy, Debug, Default)]
pub struct HdrExtraSpot {
    pub position: [f32; 3],
    /// Maximum attenuation range in meters (`<= 0.0` disables).
    pub range: f32,
    /// Unit spotlight beam direction.
    pub direction: [f32; 3],
    /// Cosine of outer cone half-angle.
    pub cos_outer: f32,
    /// Linear RGB radiant intensity.
    pub color: [f32; 3],
    /// Cosine of inner cone half-angle (`>= cos_outer`).
    pub cos_inner: f32,
}

impl HdrExtraSpot {
    /// Pack into `[pos_inv_range, dir_cos_outer, color_cos_inner]` matching `lit_eval_extra_spot`.
    #[inline]
    pub fn pack(self) -> [[f32; 4]; 3] {
        let inv_range = if self.range > 1.0e-4 {
            1.0 / self.range
        } else {
            0.0
        };
        let d = glam::Vec3::from(self.direction).normalize_or(glam::Vec3::NEG_Z);
        [
            [
                self.position[0],
                self.position[1],
                self.position[2],
                inv_range,
            ],
            [d.x, d.y, d.z, self.cos_outer],
            [self.color[0], self.color[1], self.color[2], self.cos_inner],
        ]
    }
}
