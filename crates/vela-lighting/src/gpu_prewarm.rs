//! Which pipelines a frame draws with, so that they can be compiled before it.
//!
//! [`LitRenderer::new`] has them all built where threads exist. In a browser it builds
//! none: compile [`LitRenderer::frame_pipelines`] before the first frame, and the rest of
//! [`LitRenderer::pipelines`] behind it. Whatever is left out is built at its first use.
use crate::{
    LightingSettings, STAGE_HDR,
    gpu::LitRenderer,
    gpu_cull::{GpuClusterCuller, make_compute},
};
use vela_shader::{LazyCompute, LazyPipeline, PipelineSet};
use wgpu as w;

/// Room for every pipeline of [`LitRenderer`].
pub const MAX_PIPELINES: usize = 48;

/// [`make_compute`] at the first use.
pub fn lazy_compute(
    device: &w::Device,
    label: &'static str,
    layout: &w::PipelineLayout,
    module: &w::ShaderModule,
    entry: &'static str,
) -> LazyCompute {
    let (layout, module) = (layout.clone(), module.clone());
    LazyPipeline::new(device, move |device| {
        make_compute(device, label, &layout, &module, entry)
    })
}

/// [`lazy_compute`] for a shader with one bind group.
pub fn lazy_compute_with_group(
    device: &w::Device,
    label: &'static str,
    group: &w::BindGroupLayout,
    module: &w::ShaderModule,
    entry: &'static str,
) -> LazyCompute {
    let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(group)],
        immediate_size: 0,
    });
    lazy_compute(device, label, &layout, module, entry)
}

/// What decides which pipelines a frame draws with.
#[derive(Clone, Copy, Default)]
pub struct FrameNeeds {
    pub settings: LightingSettings,
    /// Something after the lighting reads linear HDR: a post chain, glass, a custom pass.
    pub intermediate: bool,
    /// The scene has materials that blend.
    pub blend: bool,
    /// The scene has surfaces with baked light.
    #[cfg(feature = "baked-light")]
    pub baked: bool,
}

impl GpuClusterCuller {
    /// Culling and drawing of clusters and whole instances. `two_phase` adds the second
    /// pass, which retests against this frame's depth.
    pub fn add_cull_pipelines(&self, set: &mut PipelineSet, two_phase: bool) {
        let dag = &self.dag;
        set.add(&self.reset_cull_pipeline)
            .add(&self.cull_early_pipeline)
            .add(&self.prepare_early_pipeline)
            .add(&self.compact_pipeline)
            .add(&self.clamp_compact_pipeline)
            .add(&dag.reset_dag)
            .add(&dag.cull_tiles)
            .add(&dag.prepare_groups)
            .add(&dag.cut_groups)
            .add(&dag.prepare_early);
        if !two_phase {
            return;
        }
        set.add(&self.cull_late_pipeline)
            .add(&self.prepare_late_pipeline)
            .add(&self.reset_inst_pipeline)
            .add(&self.cull_inst_early_pipeline)
            .add(&self.prepare_inst_late_pipeline)
            .add(&self.cull_inst_late_pipeline)
            .add(&dag.cull_late)
            .add(&dag.cull_tiles_late)
            .add(&dag.prepare_late_groups)
            .add(&dag.cut_groups_late)
            .add(&dag.prepare_late);
        #[cfg(feature = "gpu-driven")]
        set.add(&self.compact_inst_pipeline);
    }
}

impl LitRenderer {
    /// What a frame with these settings can draw with, whatever is in view. A stage that
    /// is off adds nothing. Few of these are slow, and those compile side by side.
    pub fn frame_pipelines(&self, needs: &FrameNeeds) -> PipelineSet {
        let settings = &needs.settings;
        let on = |stage| settings.stage_enabled(stage);
        #[cfg(feature = "hdr")]
        let hdr = settings.hdr.enabled && on(STAGE_HDR);
        #[cfg(not(feature = "hdr"))]
        let hdr = on(STAGE_HDR);
        let cull = self.supports_gpu_cull;
        let mut set = PipelineSet::with_capacity(MAX_PIPELINES);

        if cull {
            self.culler
                .add_cull_pipelines(&mut set, hdr && self.occlusion.is_some());
        }
        #[cfg(feature = "csm")]
        if on(crate::STAGE_CSM) || on(crate::STAGE_CLUSTERED_LIGHTS) {
            set.add(&self.shadow_pipeline).add(&self.shadow_masked);
            if cull {
                set.add(&self.culler.shadow_virtual);
            }
        }
        #[cfg(feature = "clustered-lights")]
        if on(crate::STAGE_CLUSTERED_LIGHTS) && settings.light_grid.enabled {
            set.add(&self.grid_reset_pipeline)
                .add(&self.grid_inject_pipeline);
        }
        if !hdr {
            set.add(&self.lit_ldr_pipeline);
            if cull {
                set.add(&self.culler.lit_ldr_virtual);
            }
            return set;
        }
        #[cfg(feature = "hdr")]
        self.add_hdr_pipelines(&mut set, needs);
        set
    }

    #[cfg(feature = "hdr")]
    pub fn add_hdr_pipelines(&self, set: &mut PipelineSet, needs: &FrameNeeds) {
        let settings = &needs.settings;
        set.add(&self.prepass_pipeline);
        if self.supports_gpu_cull {
            set.add(&self.culler.prepass_virtual);
        }
        if let Some(occlusion) = &self.occlusion {
            set.add(&occlusion.pyramid.pipeline);
        }
        #[cfg(feature = "gtao")]
        if settings.stage_enabled(crate::STAGE_GTAO) && settings.gtao.enabled {
            set.add(&self.gtao_pipeline);
            if settings.gtao.spatial_filter {
                set.add(&self.gtao_filter_pipeline);
            }
        }
        #[cfg(feature = "contact-shadows")]
        if settings.stage_enabled(crate::STAGE_CONTACT_SHADOWS) && settings.contact.enabled {
            set.add(&self.contact_pipeline);
        }
        #[cfg(feature = "volumetric-fog")]
        {
            let (froxels, rays) = (
                settings.stage_enabled(crate::STAGE_FROXEL_FOG),
                settings.stage_enabled(crate::STAGE_GOD_RAYS),
            );
            if froxels {
                set.add(&self.volumetric.froxel_scatter_pipeline)
                    .add(&self.volumetric.froxel_integrate_pipeline);
            }
            if rays {
                set.add(&self.volumetric.god_rays_pipeline);
            }
            if (froxels || rays) && self.occlusion.is_none() {
                set.add(&self.volumetric.vol_pyramid.pipeline);
            }
        }
        // The resolve writes the target itself unless something needs the picture first.
        let mut settings = *settings;
        settings.hdr.linear_output |= needs.intermediate;
        let linear = settings.hdr.linear_output;
        let filtered = settings.hdr.edge_aa && settings.debug_view == crate::DebugView::Lit;
        #[cfg(feature = "mip-blur")]
        let blurred = {
            let (width, height) = (self.screen.width, self.screen.height);
            crate::gpu_mip_blur::required_mip_levels(true, &settings, width, height) > 0
        };
        #[cfg(feature = "mip-blur")]
        if blurred {
            let mips = &self.vis_resolve.mip_pipelines;
            set.add(if linear && settings.hdr.mip_blur.is_none() {
                &mips.pipeline_linear
            } else {
                &mips.pipeline
            });
        }
        #[cfg(feature = "mip-blur")]
        let filtered = filtered || blurred;
        if linear || filtered || needs.blend {
            set.add(&self.vis_resolve.filtered_pipeline)
                .add(&self.resolve_pipeline);
        }
        if !linear && !filtered {
            set.add(&self.vis_resolve.pipeline);
        }
        #[cfg(feature = "surface-shader")]
        if let Some(surface) = &self.surface {
            #[cfg(feature = "baked-light")]
            set.add(surface.pipeline(linear || filtered, needs.baked));
            #[cfg(not(feature = "baked-light"))]
            set.add(surface.pipeline(linear || filtered, false));
        }
        // Frames that see no lit surface keep drawing with the pipelines above.
        #[cfg(feature = "baked-light")]
        if needs.baked {
            let baked = self.baked_light();
            #[cfg(feature = "hdr-transparency")]
            if needs.blend {
                set.add(&baked.blend.pipeline);
            }
            set.add(&baked.prepass_pipeline);
            if self.supports_gpu_cull {
                set.add(&baked.prepass_virtual);
            }
            set.add(if linear || filtered {
                &baked.filtered_pipeline
            } else {
                &baked.resolve_pipeline
            });
        }
        #[cfg(feature = "hdr-transparency")]
        if needs.blend {
            set.add(&self.blend_pipeline);
        }
    }

    /// Every pipeline of the engine's own passes, whatever the settings become.
    ///
    /// `lit_hdr_pipeline` and `lit_hdr_virtual` are left out: they are slow, and only a
    /// direct call of `encode_forward_lit` with `hdr_on` draws with them.
    pub fn pipelines(&self) -> PipelineSet {
        let set = self.constructor_pipelines();
        #[cfg(feature = "hdr")]
        let set = {
            let mut set = set;
            set.add(&self.vis_resolve.filtered_pipeline);
            #[cfg(feature = "baked-light")]
            if let Some(baked) = self.baked.get() {
                baked.add_pipelines(&mut set);
            }
            #[cfg(feature = "surface-shader")]
            if let Some(surface) = &self.surface {
                surface.add_pipelines(&mut set);
            }
            #[cfg(feature = "mip-blur")]
            set.add(&self.vis_resolve.mip_pipelines.pipeline)
                .add(&self.vis_resolve.mip_pipelines.pipeline_linear);
            set
        };
        set
    }

    /// What [`Self::new`] builds where threads exist: all but the resolve into the HDR
    /// intermediate, which is slow and many programs never use.
    pub fn constructor_pipelines(&self) -> PipelineSet {
        let mut set = PipelineSet::with_capacity(MAX_PIPELINES);
        set.add(&self.lit_ldr_pipeline)
            .add(&self.culler.lit_ldr_virtual);
        self.culler.add_cull_pipelines(&mut set, true);
        #[cfg(feature = "csm")]
        set.add(&self.shadow_pipeline)
            .add(&self.shadow_masked)
            .add(&self.culler.shadow_virtual);
        #[cfg(feature = "hdr")]
        set.add(&self.vis_resolve.pipeline)
            .add(&self.prepass_pipeline)
            .add(&self.culler.prepass_virtual)
            .add(&self.resolve_pipeline);
        #[cfg(feature = "hdr-transparency")]
        set.add(&self.blend_pipeline);
        #[cfg(feature = "gtao")]
        set.add(&self.gtao_pipeline).add(&self.gtao_filter_pipeline);
        #[cfg(feature = "contact-shadows")]
        set.add(&self.contact_pipeline);
        #[cfg(feature = "clustered-lights")]
        set.add(&self.grid_reset_pipeline)
            .add(&self.grid_inject_pipeline);
        #[cfg(feature = "volumetric-fog")]
        set.add(&self.volumetric.froxel_scatter_pipeline)
            .add(&self.volumetric.froxel_integrate_pipeline)
            .add(&self.volumetric.god_rays_pipeline);
        match &self.occlusion {
            Some(occlusion) => set
                .add(&occlusion.pipeline)
                .add(&occlusion.pyramid.pipeline),
            None => set.add(&self.volumetric.vol_pyramid.pipeline),
        };
        set
    }
}
