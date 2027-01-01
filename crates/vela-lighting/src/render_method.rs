//! Pluggable opaque rendering architectures, typed configuration structs, and per-frame telemetry.
//!
//! Vela keeps two opaque HDR rendering architectures: [`RenderMethod::Hybrid`] (Hybrid Exact,
//! default) and [`RenderMethod::ForwardPlus`] (optional `render-forward-plus` feature). Both can
//! be switched at compile time or in real time via [`crate::LightingSettings::render_method`].
//! Non-HDR LDR rendering remains available whenever `settings.hdr.enabled` or `STAGE_HDR` is off.

/// Active opaque rendering method inside [`crate::LightingSettings`] and
/// [`crate::gpu::LitRenderer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum RenderMethod {
    /// Hybrid Exact visibility renderer: Reverse-Z visibility/surface prepass with adaptive
    /// fullscreen fragment or 8x8 tile-classified split compute resolve (`render-hybrid`).
    #[default]
    Hybrid,
    /// Depth-only Z-prepass + Equal-Z Forward+ clustered shading (optional 4x MSAA).
    #[cfg(feature = "render-forward-plus")]
    ForwardPlus,
}

impl RenderMethod {
    /// All rendering methods compiled into the current feature set, in display order.
    pub fn all_available() -> &'static [Self] {
        &[
            Self::Hybrid,
            #[cfg(feature = "render-forward-plus")]
            Self::ForwardPlus,
        ]
    }

    /// Stable CLI/report identifier for this rendering method.
    pub const fn key(self) -> &'static str {
        match self {
            Self::Hybrid => "hybrid",
            #[cfg(feature = "render-forward-plus")]
            Self::ForwardPlus => "forward-plus",
        }
    }

    /// Human-readable display label for HUDs and benchmark tables.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Hybrid => "Hybrid Exact",
            #[cfg(feature = "render-forward-plus")]
            Self::ForwardPlus => "Forward+ Z-Prepass",
        }
    }

    /// Parse a CLI method name (case-insensitive, accepts `-` or `_`).
    pub fn from_key(raw: &str) -> Option<Self> {
        let normalized = raw.trim().to_ascii_lowercase().replace('_', "-");
        match normalized.as_str() {
            "hybrid" | "hybrid-exact" | "exact" | "default" => Some(Self::Hybrid),
            #[cfg(feature = "render-forward-plus")]
            "forward-plus" | "forward+" | "fp" => Some(Self::ForwardPlus),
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

    /// Whether this method unconditionally outputs into the `Rgba16Float` HDR scratch target
    /// (`screen.hdr_view`) before display tonemapping / post-processing.
    ///
    /// For [`Self::Hybrid`], HDR scratch allocation is determined per-frame by
    /// `hybrid_uses_compute_resolve` when `render-hybrid` is enabled.
    pub const fn needs_hdr_scratch(self) -> bool {
        match self {
            Self::Hybrid => false,
            #[cfg(feature = "render-forward-plus")]
            Self::ForwardPlus => true,
        }
    }

    /// Whether this method uses the HDR stage (`STAGE_HDR`) when HDR is enabled.
    pub const fn uses_hdr_pipeline(self) -> bool {
        let _ = self;
        true
    }
}

/// Visibility shading resolve path selection for [`RenderMethod::Hybrid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum HybridResolve {
    /// Automatically choose fragment or 8x8 tile-classified compute resolve based on GPU type
    /// ([`HybridTuning`]), HDR scratch usage, and shading load.
    #[default]
    Auto,
    /// Always run the fullscreen fragment visibility resolve (`vis_resolve_fs`).
    Fragment,
    /// Always run the 8x8 tile-classified split compute visibility resolve (`render-hybrid`).
    Compute,
}

impl HybridResolve {
    /// Stable name for CLI and reports.
    pub const fn key(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Fragment => "fragment",
            Self::Compute => "compute",
        }
    }
}

/// The kind of GPU that [`HybridConfig`] makes its choices for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum HybridTuning {
    /// [`Self::Discrete`] on a discrete GPU, [`Self::Tiled`] on any other.
    #[default]
    Auto,
    /// Tile memory shared with the CPU: tile-classified compute resolve saves bandwidth there.
    Tiled,
    /// A card with memory of its own, where fullscreen fragment resolve is preferred by default.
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

/// Settings for Vela's Hybrid Exact renderer ([`RenderMethod::Hybrid`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HybridConfig {
    /// GPU architecture hint for automatic resolve selection.
    pub tuning: HybridTuning,
    /// Visibility resolve path (`Auto`, `Fragment`, or `Compute`).
    pub resolve: HybridResolve,
    /// Use `NO_DISCARD` solid prepass pipeline for non-fading opaque geometry to enable HSR/Early-Z.
    pub enable_solid_hsr: bool,
    /// Roughness past which the compute resolve skips reflections that `SsrConfig::max_roughness`
    /// allows. `1.0` leaves the limit to that setting, as the fragment resolve does.
    pub ssr_roughness_cutoff: f32,
}

impl Default for HybridConfig {
    fn default() -> Self {
        Self {
            tuning: HybridTuning::Auto,
            resolve: HybridResolve::Auto,
            enable_solid_hsr: false,
            ssr_roughness_cutoff: 1.0,
        }
    }
}

/// Settings for Z-Prepass Forward+ clustered shading (`render-forward-plus`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForwardPlusConfig {
    /// Hardware MSAA sample count (`1` or `4`). `4` resolves directly into `hdr_view`.
    pub msaa_samples: u32,
    /// Run a depth-only Z-prepass (`fragment: None` for solids) before Forward+ shading.
    pub z_prepass: bool,
}

impl Default for ForwardPlusConfig {
    fn default() -> Self {
        Self {
            msaa_samples: 1,
            z_prepass: true,
        }
    }
}

/// Combined typed configuration for all pluggable rendering methods.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct RenderMethodConfig {
    pub hybrid: HybridConfig,
    pub forward_plus: ForwardPlusConfig,
}

/// Per-frame telemetry reporting which rendering method and sub-paths executed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderMethodStats {
    pub method: RenderMethod,
    pub used_hdr_scratch: bool,
    pub used_tile_compute: bool,
    pub used_solid_hsr: bool,
    pub msaa_samples: u32,
    pub gbuffer_bytes_per_px: u32,
}
