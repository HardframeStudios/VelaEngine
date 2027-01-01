//! Vela Hybrid Exact Renderer (`render-hybrid`).
//!
//! Combines Vela's Reverse-Z visibility/surface prepass with adaptive bandwidth-aware exact
//! shading resolve:
//! - On tiled/UMA GPUs when linear HDR scratch is already active (`linear_output` for
//!   TAA/Post/Optics/Blends, `edge_aa`, or `mip_blur`) or at high shading load (`>= 1080p`
//!   with active fog), or whenever [`HybridResolve::Compute`] is requested: runs 8x8
//!   tile-classified split compute visibility shading (exact sky, lean low-register opaque,
//!   and full PBR queues).
//! - On discrete GPUs, lean direct-to-target SDR frames without post-processing, or whenever
//!   [`HybridResolve::Fragment`] is requested: fuses directly into the display target via
//!   fullscreen fragment resolve (`encode_vis_resolve_into`), avoiding an extra 16 B/px HDR
//!   round-trip and tonemap pass.

use crate::{
    HybridResolve, LightingSettings, RenderMethod, RenderMethodStats, STAGE_HEIGHT_FOG,
    gpu::{LitRenderer, MeshStreamRef},
};
use glam::Vec3;
use wgpu as w;

/// Minimum viewport area (in pixels) for [`HybridResolve::Auto`] to engage 8x8 tile-classified
/// compute visibility shading. Below 720p, launching 2 compute passes and 6 indirect dispatches
/// adds overhead over a single fullscreen fragment resolve triangle.
pub const MIN_COMPUTE_RESOLVE_PIXELS: u64 = 1280 * 720;

/// Pure deterministic predicate deciding whether [`RenderMethod::Hybrid`] uses the 8x8
/// tile-classified compute HDR-scratch resolve pass or fuses directly to the display target.
pub fn hybrid_uses_compute_resolve(
    settings: &LightingSettings,
    width: u32,
    height: u32,
    discrete_gpu: bool,
) -> bool {
    let cfg = settings.render_config.hybrid;
    match cfg.resolve {
        HybridResolve::Fragment => false,
        HybridResolve::Compute => true,
        HybridResolve::Auto => {
            if cfg.tuning.is_discrete(discrete_gpu) {
                return false;
            }
            let pixels = u64::from(width.max(1)).saturating_mul(u64::from(height.max(1)));
            if pixels < MIN_COMPUTE_RESOLVE_PIXELS {
                return false;
            }
            #[cfg(feature = "hdr")]
            let hdr_needed = settings.hdr.linear_output
                || (settings.hdr.edge_aa && settings.debug_view == crate::DebugView::Lit);
            #[cfg(not(feature = "hdr"))]
            let hdr_needed = false;

            #[cfg(feature = "mip-blur")]
            let has_mip_blur = settings.hdr.mip_blur.is_some();
            #[cfg(not(feature = "mip-blur"))]
            let has_mip_blur = false;

            if hdr_needed || has_mip_blur {
                return true;
            }

            let fog_on = settings.stage_enabled(STAGE_HEIGHT_FOG) || settings.fog_density > 0.0;
            pixels >= 1920 * 1080 && fog_on
        }
    }
}

impl LitRenderer {
    /// Adaptive exact shading resolve for [`RenderMethod::Hybrid`].
    pub fn encode_hybrid_resolve_into(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
        stream: &MeshStreamRef<'_>,
        clear: Vec3,
    ) {
        let cfg = self.render_config.hybrid;
        let use_compute = match cfg.resolve {
            HybridResolve::Fragment => false,
            HybridResolve::Compute => true,
            HybridResolve::Auto => self.hybrid_compute_resolve,
        };

        let ran_compute = if use_compute {
            self.encode_vis_compute_exact(encoder, target, stream, clear, cfg.ssr_roughness_cutoff)
        } else {
            self.encode_vis_resolve_into(encoder, target, stream, clear);
            false
        };

        #[cfg(feature = "mip-blur")]
        let has_mips = self.vis_resolve.mips.is_some();
        #[cfg(not(feature = "mip-blur"))]
        let has_mips = false;
        let used_hdr_scratch = use_compute
            || target.is_none()
            || self.vis_resolve.linear_output
            || self.vis_resolve.edge_aa
            || has_mips;

        self.render_stats = RenderMethodStats {
            method: RenderMethod::Hybrid,
            used_hdr_scratch,
            used_tile_compute: ran_compute,
            used_solid_hsr: self.split_cutouts_active || cfg.enable_solid_hsr,
            msaa_samples: 1,
            gbuffer_bytes_per_px: if cfg!(feature = "materials") { 28 } else { 12 },
        };
    }
}
