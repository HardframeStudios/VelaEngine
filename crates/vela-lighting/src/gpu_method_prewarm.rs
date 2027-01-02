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
            RenderMethod::Hybrid => {
                #[cfg(feature = "render-hybrid")]
                self.prepare_vis_compute();
            }
            #[cfg(feature = "render-forward-plus")]
            RenderMethod::ForwardPlus => {
                if self.forward_plus.is_none() {
                    let state = crate::gpu_forward_plus::ForwardPlusState::from_renderer(self);
                    self.forward_plus = Some(state);
                }
            }
        }
        let mut set = PipelineSet::with_capacity(MAX_METHOD_PIPELINES);
        self.add_method_pipelines(&mut set);
        set
    }

    /// Shared bind-group layouts and lazy pipelines for `render-hybrid` compute resolve.
    #[cfg(feature = "render-hybrid")]
    pub fn vis_compute_pipelines(&self) -> &crate::gpu_vis_compute::VisComputePipelines {
        self.vis_compute_pipelines.get_or_init(|| {
            crate::gpu_vis_compute::VisComputePipelines::new(
                &self.device,
                &self.lit_compute_bgl,
                &self.instances_bgl,
            )
        })
    }

    #[cfg(feature = "render-hybrid")]
    pub fn prepare_vis_compute(&mut self) {
        let _ = self.vis_compute_pipelines();
        self.vis_compute
            .get_or_insert_with(|| crate::gpu_vis_compute::VisComputeState::new(&self.device));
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
            #[cfg(feature = "volumetric-fog")]
            if state.reads_msaa_depth {
                set.add(&state.depth_resolve.pipeline);
            }
            #[cfg(feature = "decals")]
            for pair in self.surface_id_pipelines() {
                pair.add_to(set);
            }
        }
        #[cfg(feature = "render-hybrid")]
        self.vis_compute_pipelines().add_to(set);
        #[cfg(not(any(feature = "render-forward-plus", feature = "render-hybrid")))]
        let _ = set;
    }
}
