//! Vela Adaptive Hybrid Renderer (`render-hybrid`).
//!
//! Dynamically combines the fastest, highest-quality stages from Vela's pluggable
//! rendering methods per frame:
//! - **Geometry (UE5 Nanite style)**:
//!   - Enables HSR solid/cutout prepass splitting (`enable_solid_hsr`) for 1.5x-3.4x faster
//!     hardware prepass on TBDR and IMR GPUs.
//!   - Routes qualifying virtual geometry micro-clusters through the watertight 24.8 fixed-point
//!     compute software rasterizer (`render-sw-raster`, skipping redundant cluster compaction).
//! - **Light Culling**:
//!   - `0` lights: zero light-grid work.
//!   - `1..=tiled_light_cutoff` lights (when compute resolve is active): Harada 2.5D tiled LDS
//!     light culling (`render-deferred-tiled`) directly in workgroup shared memory.
//!   - Above cutoff or direct-to-target: 3D clustered light grid.
//! - **Bandwidth-Aware Shading**:
//!   - When linear HDR scratch is already active (`linear_output` for TAA/Post/Optics/Blends,
//!     `edge_aa`, or `mip_blur`) or at high pixel/shading load (`>= 1080p`, heavy fog, or many
//!     lights): runs compute resolve (`VisTileCompute` for `Exact`, `CoarseSky`/`CoarseVrs` for
//!     `Balanced`, aggressive `CoarseVrs` for `Performance`) for up to 4x faster `Lit` shading.
//!   - On lean direct-to-target SDR frames without post-processing: fuses directly into the
//!     display target (`encode_vis_resolve_into`) to avoid an extra 16 B/px HDR round-trip and
//!     tonemap render pass while retaining the HSR + SW/HW geometry speedup.

use crate::{
    CoarseVrsConfig, HybridQuality, LightingSettings, RenderMethod, STAGE_HEIGHT_FOG,
    VisTileComputeConfig,
    gpu::{LitRenderer, MeshStreamRef},
    gpu_passes::FrameCullFlags,
};
use glam::Vec3;
use wgpu as w;

/// Pure deterministic predicate deciding whether [`RenderMethod::Hybrid`] uses a compute
/// HDR-scratch resolve pass or fuses directly to the display target.
pub fn hybrid_uses_compute_resolve(
    settings: &LightingSettings,
    width: u32,
    height: u32,
    local_lights: u32,
    discrete_gpu: bool,
) -> bool {
    if (settings.render_config.hybrid.tuning).is_discrete(discrete_gpu) {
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

    let pixels = u64::from(width.max(1)).saturating_mul(u64::from(height.max(1)));
    let high_res = pixels >= 1920 * 1080;
    let fog_on = settings.stage_enabled(STAGE_HEIGHT_FOG) || settings.fog_density > 0.0;

    match settings.render_config.hybrid.quality {
        HybridQuality::Exact => high_res && fog_on,
        HybridQuality::Balanced => high_res || local_lights >= 128,
        HybridQuality::Performance => high_res || fog_on || local_lights >= 64,
    }
}

impl LitRenderer {
    /// Whether `RenderMethod::Hybrid` should bypass the 3D clustered light grid and
    /// cull local lights directly in workgroup shared memory via Harada 2.5D tiling.
    pub fn hybrid_uses_25d_tiled_lights(&self) -> bool {
        #[cfg(feature = "clustered-lights")]
        {
            let count = self.active_local_lights;
            let cutoff = self.render_config.hybrid.tiled_light_cutoff;
            self.hybrid_compute_resolve && count > 0 && count <= cutoff
        }
        #[cfg(not(feature = "clustered-lights"))]
        {
            false
        }
    }

    /// Whether the current frame has enough virtual geometry clusters to profit from
    /// Nanite-style compute SW+HW cluster rasterization rather than pure HSR HW prepass.
    pub fn hybrid_should_use_sw_raster(&self, flags: FrameCullFlags) -> bool {
        let cfg = self.render_config.hybrid;
        if !flags.has_gpu_clusters
            || !cfg.enable_sw_raster
            || cfg.tuning.is_discrete(self.discrete_gpu)
        {
            return false;
        }
        let cl = &self.culler.main_clusters;
        cl.active_dag_tiles >= cfg.min_sw_dag_tiles
            || cl.active_clusters >= cfg.min_sw_flat_clusters
    }

    /// Geometry visibility prepass for [`RenderMethod::Hybrid`].
    pub fn encode_hybrid_prepass(
        &mut self,
        encoder: &mut w::CommandEncoder,
        stream: &MeshStreamRef<'_>,
        flags: FrameCullFlags,
        late: bool,
    ) {
        let cfg = self.render_config.hybrid;
        if self.hybrid_should_use_sw_raster(flags) {
            self.encode_sw_raster_with_threshold(encoder, stream, flags, late, cfg.sw_cluster_px);
            self.render_stats.method = RenderMethod::Hybrid;
            self.render_stats.used_solid_hsr = cfg.enable_solid_hsr;
        } else {
            self.encode_prepass_gpu_cull(encoder, stream, flags, late);
            self.render_stats.method = RenderMethod::Hybrid;
            self.render_stats.used_solid_hsr = cfg.enable_solid_hsr;
        }
    }

    /// Adaptive shading resolve for [`RenderMethod::Hybrid`].
    pub fn encode_hybrid_resolve_into(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
        stream: &MeshStreamRef<'_>,
        clear: Vec3,
    ) {
        let cfg = self.render_config.hybrid;
        let used_sw = self.render_stats.used_sw_raster;
        let use_compute = self.hybrid_compute_resolve
            || target.is_none() && !cfg.tuning.is_discrete(self.discrete_gpu);
        let use_25d = self.hybrid_uses_25d_tiled_lights();

        if !use_compute {
            self.encode_vis_resolve_into(encoder, target, stream, clear);
        } else if use_25d {
            self.encode_deferred_tiled_into(encoder, target, stream, clear);
        } else {
            match cfg.quality {
                HybridQuality::Exact => {
                    let vis_cfg = VisTileComputeConfig {
                        coarse_sky_clouds: false,
                        split_fast_opaque: true,
                        ssr_roughness_cutoff: self.render_config.vis_compute.ssr_roughness_cutoff,
                    };
                    self.encode_vis_compute_with_config(encoder, target, stream, clear, vis_cfg);
                }
                HybridQuality::Balanced => {
                    #[cfg(feature = "clustered-lights")]
                    let many_lights = self.active_local_lights >= 64;
                    #[cfg(not(feature = "clustered-lights"))]
                    let many_lights = false;
                    if many_lights {
                        let vrs_cfg = CoarseVrsConfig {
                            normal_dot_threshold: 0.990,
                            depth_rel_threshold: 0.012,
                            roughness_min: 0.50,
                            sky_coarse: true,
                            checkerboard_temporal: false,
                        };
                        self.encode_vrs_coarse_with_config(encoder, target, stream, clear, vrs_cfg);
                    } else {
                        let vis_cfg = VisTileComputeConfig {
                            coarse_sky_clouds: true,
                            split_fast_opaque: true,
                            ssr_roughness_cutoff: self
                                .render_config
                                .vis_compute
                                .ssr_roughness_cutoff,
                        };
                        self.encode_vis_compute_with_config(
                            encoder, target, stream, clear, vis_cfg,
                        );
                    }
                }
                HybridQuality::Performance => {
                    let vrs_cfg = CoarseVrsConfig {
                        normal_dot_threshold: 0.975,
                        depth_rel_threshold: 0.020,
                        roughness_min: 0.35,
                        sky_coarse: true,
                        checkerboard_temporal: self.temporal_jitter,
                    };
                    self.encode_vrs_coarse_with_config(encoder, target, stream, clear, vrs_cfg);
                }
            }
        }

        self.render_stats.method = RenderMethod::Hybrid;
        self.render_stats.used_sw_raster = used_sw;
        self.render_stats.used_solid_hsr = cfg.enable_solid_hsr;
        self.render_stats.used_25d_tiled_lights = use_25d;
        self.render_stats.used_hdr_scratch = use_compute;
    }
}
