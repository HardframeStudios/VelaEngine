//! Compiles the pipelines of a [`RenderMethod`] before the frame that switches to it.
//!
//! A method makes its shaders at its first frame, and that frame waits for them: seconds on
//! some drivers. [`LitRenderer::prepare_method`] hands them out ahead of the switch.
use crate::{RenderMethod, gpu::LitRenderer};
use vela_shader::PipelineSet;

/// Room for the pipelines of any one method.
pub const MAX_METHOD_PIPELINES: usize = 32;

impl LitRenderer {
    /// Everything `method` draws with that [`Self::pipelines`] does not build for the default
    /// method. Build the set now or on a thread, then switch
    /// [`crate::LightingSettings::render_method`].
    pub fn prepare_method(&mut self, method: RenderMethod) -> PipelineSet {
        match method {
            RenderMethod::ForwardLdr | RenderMethod::VisibilityPrepass => {}
            #[cfg(feature = "render-forward-plus")]
            RenderMethod::ForwardPlus => {
                if self.forward_plus.is_none() {
                    let state = crate::gpu_forward_plus::ForwardPlusState::from_renderer(self);
                    self.forward_plus = Some(state);
                }
            }
            #[cfg(feature = "render-deferred-tiled")]
            RenderMethod::DeferredTiled => self.prepare_deferred_tiled(),
            #[cfg(feature = "render-vis-compute")]
            RenderMethod::VisTileCompute => self.prepare_vis_compute(),
            #[cfg(feature = "render-vrs-coarse")]
            RenderMethod::CoarseVrs => self.prepare_vrs_coarse(),
            #[cfg(feature = "render-sw-raster")]
            RenderMethod::HybridRaster => self.prepare_sw_raster(),
            #[cfg(feature = "render-visibility-true")]
            RenderMethod::TrueVisibility => {
                let device = &self.device;
                self.true_vis
                    .get_or_insert_with(|| crate::gpu_true_vis::TrueVisState::new(device))
                    .sync_map_wraps(device, &self.map_wraps);
            }
            // Picks between these by the frame.
            #[cfg(feature = "render-hybrid")]
            RenderMethod::Hybrid => {
                self.prepare_deferred_tiled();
                self.prepare_vis_compute();
                self.prepare_vrs_coarse();
                self.prepare_sw_raster();
            }
        }
        let mut set = PipelineSet::with_capacity(MAX_METHOD_PIPELINES);
        self.add_method_pipelines(&mut set);
        set
    }

    #[cfg(feature = "render-deferred-tiled")]
    pub fn prepare_deferred_tiled(&mut self) {
        self.deferred_tiled.get_or_insert_with(|| {
            crate::gpu_deferred_tiled::DeferredTiledState::new(
                &self.device,
                &self.lit_compute_bgl,
                &self.instances_bgl,
            )
        });
    }

    #[cfg(feature = "render-vis-compute")]
    pub fn prepare_vis_compute(&mut self) {
        self.vis_compute.get_or_insert_with(|| {
            crate::gpu_vis_compute::VisComputeState::new(
                &self.device,
                &self.lit_compute_bgl,
                &self.instances_bgl,
            )
        });
    }

    #[cfg(feature = "render-vrs-coarse")]
    pub fn prepare_vrs_coarse(&mut self) {
        self.vrs_coarse.get_or_insert_with(|| {
            crate::gpu_vrs_coarse::VrsCoarseState::new(
                &self.device,
                &self.lit_compute_bgl,
                &self.instances_bgl,
            )
        });
    }

    #[cfg(feature = "render-sw-raster")]
    pub fn prepare_sw_raster(&mut self) {
        self.sw_raster
            .get_or_insert_with(|| crate::gpu_sw_raster::SwRasterState::new(&self.device));
    }

    /// Pipelines of every method that was drawn with or prepared.
    pub fn add_method_pipelines(&self, set: &mut PipelineSet) {
        #[cfg(feature = "render-forward-plus")]
        if let Some(state) = &self.forward_plus {
            for z in &state.z_prepass {
                set.add(&z.solid)
                    .add(&z.cutout)
                    .add(&z.virtual_solid)
                    .add(&z.virtual_cutout);
            }
            for color in &state.color_pairs {
                set.add(&color.whole).add(&color.clusters);
            }
            for sky in &state.sky_hdr {
                set.add(sky);
            }
            set.add(&state.sky_surface_1x)
                .add(&state.tonemap_raw)
                .add(&state.msaa_composite);
        }
        #[cfg(feature = "render-deferred-tiled")]
        if let Some(state) = &self.deferred_tiled {
            set.add(&state.pipeline);
        }
        #[cfg(feature = "render-vis-compute")]
        if let Some(state) = &self.vis_compute {
            set.add(&state.reset_pipeline)
                .add(&state.classify_pipeline)
                .add(&state.prepare_pipeline)
                .add(&state.sky_pipeline)
                .add(&state.fast_pipeline)
                .add(&state.full_pipeline);
        }
        #[cfg(feature = "render-vrs-coarse")]
        if let Some(state) = &self.vrs_coarse {
            set.add(&state.pipeline);
        }
        #[cfg(feature = "render-sw-raster")]
        if let Some(state) = &self.sw_raster {
            set.add(&state.clear_pipeline)
                .add(&state.reset_hw_pipeline)
                .add(&state.depth_pipeline)
                .add(&state.prepare_pipeline)
                .add(&state.vis_pipeline)
                .add(&state.merge_pipeline);
        }
        #[cfg(feature = "render-visibility-true")]
        if let Some(state) = &self.true_vis {
            for pipeline in &state.cs {
                set.add(pipeline);
            }
            let render = &state.render;
            for pipeline in render.whole.iter().chain(&render.virtual_p) {
                set.add(pipeline);
            }
            set.add(&render.decode_fs);
            #[cfg(feature = "materials")]
            for pipeline in render.tex_whole.iter().chain(&render.tex_virtual) {
                set.add(pipeline);
            }
        }
        #[cfg(not(any(
            feature = "render-forward-plus",
            feature = "render-deferred-tiled",
            feature = "render-vis-compute",
            feature = "render-vrs-coarse",
            feature = "render-sw-raster",
            feature = "render-visibility-true"
        )))]
        let _ = set;
    }
}
