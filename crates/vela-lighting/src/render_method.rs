//! Pluggable opaque rendering architectures, typed configuration structs, and per-frame telemetry.
//!
//! Additional methods beyond [`RenderMethod::ForwardLdr`] and [`RenderMethod::VisibilityPrepass`]
//! are connected via additive Cargo features (`render-*`) and can be switched at compile time or
//! in real time via [`crate::LightingSettings::render_method`].

/// Active opaque rendering method inside [`crate::LightingSettings`] and
/// [`crate::gpu::LitRenderer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum RenderMethod {
    /// Single-pass Forward LDR without a prepass (baseline comparison method).
    ForwardLdr,
    /// Vela default: Reverse-Z visibility/surface prepass + fullscreen fragment resolve.
    #[default]
    VisibilityPrepass,
    /// Depth-only Z-prepass + Equal-Z Forward+ clustered shading (optional 4x MSAA).
    #[cfg(feature = "render-forward-plus")]
    ForwardPlus,
    /// Single-pass 16x16 compute tile-based deferred shading with Harada 2.5D LDS light culling.
    #[cfg(feature = "render-deferred-tiled")]
    DeferredTiled,
    /// 8x8 tile-classified split compute visibility shading with indirect dispatch
    /// (sky-only, lean opaque, and full PBR work queues).
    #[cfg(feature = "render-vis-compute")]
    VisTileCompute,
    /// Adaptive edge-aware software Variable Rate / Coarse Shading with workgroup pixel
    /// compaction and edge-preserving bilateral reconstruction.
    #[cfg(feature = "render-vrs-coarse")]
    CoarseVrs,
    /// Nanite-style hybrid compute software + hardware micro-polygon rasterization for
    /// virtual geometry clusters.
    #[cfg(feature = "render-sw-raster")]
    HybridRaster,
    /// Burns & Hunt true triangle-ID visibility buffer with decoupled analytic barycentric
    /// attribute decode (`eval_barycentrics_1rcp`).
    #[cfg(feature = "render-visibility-true")]
    TrueVisibility,
    /// Adaptive hybrid renderer combining HSR solid prepass, hybrid SW+HW micro-cluster
    /// rasterization, adaptive 0-light / 2.5D tiled / 3D clustered lights, and tile-classified
    /// split compute shading (plus optional quality-tiered adaptive coarse shading).
    #[cfg(feature = "render-hybrid")]
    Hybrid,
}

impl RenderMethod {
    /// All rendering methods compiled into the current feature set, in display order.
    pub fn all_available() -> &'static [Self] {
        &[
            Self::ForwardLdr,
            Self::VisibilityPrepass,
            #[cfg(feature = "render-forward-plus")]
            Self::ForwardPlus,
            #[cfg(feature = "render-deferred-tiled")]
            Self::DeferredTiled,
            #[cfg(feature = "render-vis-compute")]
            Self::VisTileCompute,
            #[cfg(feature = "render-vrs-coarse")]
            Self::CoarseVrs,
            #[cfg(feature = "render-sw-raster")]
            Self::HybridRaster,
            #[cfg(feature = "render-visibility-true")]
            Self::TrueVisibility,
            #[cfg(feature = "render-hybrid")]
            Self::Hybrid,
        ]
    }

    /// Stable CLI/report identifier for this rendering method.
    pub const fn key(self) -> &'static str {
        match self {
            Self::ForwardLdr => "forward-ldr",
            Self::VisibilityPrepass => "vis-prepass",
            #[cfg(feature = "render-forward-plus")]
            Self::ForwardPlus => "forward-plus",
            #[cfg(feature = "render-deferred-tiled")]
            Self::DeferredTiled => "deferred-tiled",
            #[cfg(feature = "render-vis-compute")]
            Self::VisTileCompute => "vis-compute",
            #[cfg(feature = "render-vrs-coarse")]
            Self::CoarseVrs => "coarse-vrs",
            #[cfg(feature = "render-sw-raster")]
            Self::HybridRaster => "sw-raster",
            #[cfg(feature = "render-visibility-true")]
            Self::TrueVisibility => "true-vis",
            #[cfg(feature = "render-hybrid")]
            Self::Hybrid => "hybrid",
        }
    }

    /// Human-readable display label for HUDs and benchmark tables.
    pub const fn label(self) -> &'static str {
        match self {
            Self::ForwardLdr => "Forward LDR",
            Self::VisibilityPrepass => "VisPrepass (Default)",
            #[cfg(feature = "render-forward-plus")]
            Self::ForwardPlus => "Forward+ Z-Prepass",
            #[cfg(feature = "render-deferred-tiled")]
            Self::DeferredTiled => "Deferred Tiled 2.5D",
            #[cfg(feature = "render-vis-compute")]
            Self::VisTileCompute => "Vis Tile Compute",
            #[cfg(feature = "render-vrs-coarse")]
            Self::CoarseVrs => "Coarse VRS Compute",
            #[cfg(feature = "render-sw-raster")]
            Self::HybridRaster => "Hybrid SW+HW Raster",
            #[cfg(feature = "render-visibility-true")]
            Self::TrueVisibility => "True Triangle VisBuf",
            #[cfg(feature = "render-hybrid")]
            Self::Hybrid => "Adaptive Hybrid",
        }
    }

    /// Parse a CLI method name (case-insensitive, accepts `-` or `_`).
    pub fn from_key(name: &str) -> Option<Self> {
        let normalized = name.trim().to_ascii_lowercase().replace('_', "-");
        for &method in Self::all_available() {
            if method.key() == normalized {
                return Some(method);
            }
        }
        match normalized.as_str() {
            "default" | "vis" | "prepass" => Some(Self::VisibilityPrepass),
            "ldr" | "forward" => Some(Self::ForwardLdr),
            #[cfg(feature = "render-forward-plus")]
            "forward+" | "zprepass" => Some(Self::ForwardPlus),
            #[cfg(feature = "render-deferred-tiled")]
            "deferred" | "tiled" | "2.5d" => Some(Self::DeferredTiled),
            #[cfg(feature = "render-vis-compute")]
            "compute" | "tile-compute" => Some(Self::VisTileCompute),
            #[cfg(feature = "render-vrs-coarse")]
            "vrs" | "coarse" => Some(Self::CoarseVrs),
            #[cfg(feature = "render-sw-raster")]
            "nanite" | "hybrid-raster" | "sw" => Some(Self::HybridRaster),
            #[cfg(feature = "render-visibility-true")]
            "true-visibility" | "barycentric" => Some(Self::TrueVisibility),
            #[cfg(feature = "render-hybrid")]
            "auto" => Some(Self::Hybrid),
            _ => None,
        }
    }

    /// Cycle to the next compiled rendering method (for real-time hotkey toggling).
    pub fn next(self) -> Self {
        let all = Self::all_available();
        let idx = all.iter().position(|&m| m == self).unwrap_or(0);
        all[(idx + 1) % all.len()]
    }

    /// Cycle to the previous compiled rendering method.
    pub fn prev(self) -> Self {
        let all = Self::all_available();
        let idx = all.iter().position(|&m| m == self).unwrap_or(0);
        all[(idx + all.len() - 1) % all.len()]
    }

    /// Whether this method outputs into the `Rgba16Float` HDR scratch target (`screen.hdr_view`)
    /// before display tonemapping / post-processing.
    pub const fn needs_hdr_scratch(self) -> bool {
        match self {
            Self::ForwardLdr | Self::VisibilityPrepass => false,
            #[cfg(feature = "render-forward-plus")]
            Self::ForwardPlus => true,
            #[cfg(feature = "render-deferred-tiled")]
            Self::DeferredTiled => true,
            #[cfg(feature = "render-vis-compute")]
            Self::VisTileCompute => true,
            #[cfg(feature = "render-vrs-coarse")]
            Self::CoarseVrs => true,
            #[cfg(feature = "render-sw-raster")]
            Self::HybridRaster => false,
            #[cfg(feature = "render-visibility-true")]
            Self::TrueVisibility => false,
            #[cfg(feature = "render-hybrid")]
            Self::Hybrid => true,
        }
    }

    /// Whether this method requires the HDR stage (`STAGE_HDR`) to run.
    pub const fn uses_hdr_pipeline(self) -> bool {
        !matches!(self, Self::ForwardLdr)
    }
}

/// Quality tier for [`RenderMethod::Hybrid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum HybridQuality {
    /// Bit-accurate full-rate shading (tile-classified split shaders + SW/HW raster + HSR + 2.5D/clustered).
    Exact,
    /// Imperceptible coarse evaluation on smooth sky clouds and ultra-smooth rough interiors (>40 dB PSNR).
    #[default]
    Balanced,
    /// Aggressive adaptive VRS coarse shading on smooth interiors + coarse sky for maximum frame rate.
    Performance,
}

impl HybridQuality {
    /// Stable name for CLI and reports.
    pub const fn key(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Balanced => "balanced",
            Self::Performance => "performance",
        }
    }
}

/// Settings for Z-Prepass Forward+ clustered shading (`render-forward-plus`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForwardPlusConfig {
    /// Run a depth-only Z-prepass (`fragment: None` for solids) before Forward+ shading.
    pub depth_prepass: bool,
    /// Hardware MSAA sample count (`1` or `4`). `4` resolves directly into `hdr_view`.
    pub msaa_samples: u32,
}

impl Default for ForwardPlusConfig {
    fn default() -> Self {
        Self {
            depth_prepass: true,
            msaa_samples: 1,
        }
    }
}

/// Settings for 16x16 compute tiled deferred shading with Harada 2.5D light culling (`render-deferred-tiled`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeferredTiledConfig {
    /// Enable Harada's 32-bit per-tile depth occupancy bitmask to reject lights across depth splits.
    pub use_25d_mask: bool,
    /// Lights a 16x16 tile lists in workgroup memory, `1..=1024`. A tile in reach of more
    /// evaluates every light of the scene.
    pub max_tile_lights: u32,
}

impl Default for DeferredTiledConfig {
    fn default() -> Self {
        Self {
            use_25d_mask: true,
            max_tile_lights: 1024,
        }
    }
}

/// Settings for 8x8 tile-classified split compute visibility shading (`render-vis-compute`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisTileComputeConfig {
    /// Evaluate procedural sunset clouds on a 2x2 grid inside pure-sky tiles (4x fewer sky noise octaves).
    pub coarse_sky_clouds: bool,
    /// Route simple non-foliage, zero-local-light, non-SSR opaque tiles to the lean low-register shader.
    pub split_fast_opaque: bool,
    /// Maximum roughness eligible for SSR classification when `ssr` is enabled.
    pub ssr_roughness_cutoff: f32,
}

impl Default for VisTileComputeConfig {
    fn default() -> Self {
        Self {
            coarse_sky_clouds: false,
            split_fast_opaque: true,
            ssr_roughness_cutoff: 0.65,
        }
    }
}

/// Settings for adaptive edge-aware software VRS / coarse compute shading (`render-vrs-coarse`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoarseVrsConfig {
    /// Minimum normal dot product across a 2x2 quad to allow coarse shading (higher = sharper creases).
    pub normal_dot_threshold: f32,
    /// Maximum relative depth difference across a 2x2 quad to allow coarse shading.
    pub depth_rel_threshold: f32,
    /// Minimum surface roughness eligible for 2x2 coarse shading (glossy surfaces stay 1x1).
    pub roughness_min: f32,
    /// Allow 2x2 coarse evaluation on pure-sky quads.
    pub sky_coarse: bool,
    /// Rotate the 2x2 leader pixel across frames (`frame_index & 3`) for temporal accumulation under TAA.
    pub checkerboard_temporal: bool,
}

impl Default for CoarseVrsConfig {
    fn default() -> Self {
        Self {
            normal_dot_threshold: 0.985,
            depth_rel_threshold: 0.015,
            roughness_min: 0.45,
            sky_coarse: true,
            checkerboard_temporal: false,
        }
    }
}

/// Settings for hybrid compute software + hardware micro-polygon rasterization (`render-sw-raster`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridRasterConfig {
    /// Maximum projected screen-space bounding-box side (in pixels) for routing a cluster to SW raster.
    pub max_cluster_pixels: f32,
    /// Maximum estimated average triangle area (in square pixels) eligible for SW raster.
    pub max_tri_area_px: f32,
    /// Enable compute software rasterization for qualifying micro-clusters (false forces pure HW).
    pub enable_sw_path: bool,
}

impl Default for HybridRasterConfig {
    fn default() -> Self {
        Self {
            max_cluster_pixels: 64.0,
            max_tri_area_px: 16.0,
            enable_sw_path: true,
        }
    }
}

/// Settings for true triangle-ID visibility buffer with analytic barycentric decode (`render-visibility-true`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrueVisibilityConfig {
    /// Use `eval_barycentrics_1rcp` screen-space derivatives for deferred `textureGrad` sampling.
    pub analytic_derivatives: bool,
}

impl Default for TrueVisibilityConfig {
    fn default() -> Self {
        Self {
            analytic_derivatives: true,
        }
    }
}

/// The kind of GPU that [`HybridConfig`] makes its choices for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum HybridTuning {
    /// [`Self::Discrete`] on a discrete GPU, [`Self::Tiled`] on any other.
    #[default]
    Auto,
    /// Tile memory shared with the CPU: compute resolve and software rasterization save
    /// bandwidth there.
    Tiled,
    /// A card with memory of its own. The fragment resolve and the hardware rasterizer were
    /// faster there in every scene of `render_methods`, whatever the thresholds.
    Discrete,
}

impl HybridTuning {
    /// Whether to choose as for a discrete GPU, on a device that is one or is not.
    pub const fn is_discrete(self, discrete_gpu: bool) -> bool {
        match self {
            Self::Auto => discrete_gpu,
            Self::Tiled => false,
            Self::Discrete => true,
        }
    }
}

/// Settings for Vela's adaptive hybrid renderer (`render-hybrid`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridConfig {
    /// Overall speed/quality tier.
    pub quality: HybridQuality,
    /// GPU to choose the paths for.
    pub tuning: HybridTuning,
    /// Route qualifying virtual geometry micro-clusters through compute SW rasterization.
    pub enable_sw_raster: bool,
    /// Use `NO_DISCARD` solid prepass pipeline for non-fading opaque geometry to enable HSR/Early-Z.
    pub enable_solid_hsr: bool,
    /// Local light count at or below which Harada 2.5D tiled LDS culling replaces the 3D light grid.
    pub tiled_light_cutoff: u32,
    /// Maximum projected cluster side (px) routed to compute SW raster.
    pub sw_cluster_px: f32,
    /// Minimum active DAG tiles required before Hybrid engages compute SW rasterization.
    pub min_sw_dag_tiles: u32,
    /// Minimum active flat clusters required before Hybrid engages compute SW rasterization.
    pub min_sw_flat_clusters: u32,
}

impl Default for HybridConfig {
    fn default() -> Self {
        Self {
            quality: HybridQuality::Balanced,
            tuning: HybridTuning::Auto,
            enable_sw_raster: true,
            enable_solid_hsr: true,
            tiled_light_cutoff: 64,
            sw_cluster_px: 96.0,
            min_sw_dag_tiles: 64,
            min_sw_flat_clusters: 256,
        }
    }
}

/// Combined typed configuration for all pluggable rendering methods.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct RenderMethodConfig {
    pub forward_plus: ForwardPlusConfig,
    pub deferred_tiled: DeferredTiledConfig,
    pub vis_compute: VisTileComputeConfig,
    pub coarse_vrs: CoarseVrsConfig,
    pub sw_raster: HybridRasterConfig,
    pub true_vis: TrueVisibilityConfig,
    pub hybrid: HybridConfig,
}

/// Per-frame telemetry reporting which rendering method and hybrid sub-paths executed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderMethodStats {
    pub method: RenderMethod,
    pub used_hdr_scratch: bool,
    pub used_25d_tiled_lights: bool,
    pub used_tile_compute: bool,
    pub used_coarse_vrs: bool,
    pub used_sw_raster: bool,
    pub used_true_vis: bool,
    pub used_solid_hsr: bool,
    pub msaa_samples: u32,
    pub gbuffer_bytes_per_px: u32,
}
