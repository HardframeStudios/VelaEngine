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
use vela_shader::{LazyCompute, LazyPipeline, LazyRender, PipelineSet};
use wgpu as w;

/// Room for every pipeline of [`LitRenderer`].
pub const MAX_PIPELINES: usize = 60;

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

/// What decides which pipelines a frame draws with, in words about the scene. Who knows them
/// before the scene is there compiles ahead: `LightingPipeline::pipelines_for`.
///
/// What is left out of a literal with `..FrameNeeds::default()` is as each field says. A word too
/// many builds pipelines that no frame uses. A word too few leaves some to their first use, and
/// the picture is the same either way. `LightingPipeline::frame_needs` finds the words for a
/// scene that is there: print them once.
#[derive(Debug, Clone, Copy)]
pub struct FrameNeeds {
    /// Left out: of the lighting pipeline, which always takes its own.
    pub settings: LightingSettings,
    /// A custom pass after the lighting reads linear HDR. Left out: only the post chain and
    /// glass do, and the lighting pipeline knows of those itself.
    pub intermediate: bool,
    /// The scene has materials that blend. Left out: none.
    pub blend: bool,
    /// The scene has surfaces with baked light. A frame that sees none of them draws with the
    /// same pipelines until the others are built, see [`LitRenderer::draws_unbaked`]. Left out:
    /// all light is live.
    #[cfg(feature = "baked-light")]
    pub baked: bool,
    /// The scene has a sun. Left out: it has.
    pub sun: bool,
    /// The scene has point, spot or area lights. Left out: it has.
    pub lamps: bool,
    /// The scene has rectangular area lights. Left out: it has.
    #[cfg(feature = "area-lights")]
    pub area_lights: bool,
    /// The scene has geometry in clusters of one level. Left out: it has.
    pub clusters: bool,
    /// The scene has cluster trees, the levels of virtual geometry. Left out: it has.
    pub cluster_trees: bool,
    /// The scene has geometry that is drawn whole, not by clusters. Left out: it has.
    pub whole: bool,
    /// The scene has masked materials, or geometry that fades between levels of detail. Left
    /// out: it has.
    pub cutouts: bool,
    /// Meshes drawn whole cast shadows, and some material is not opaque: what blends is left
    /// out of a shadow by the shader that can discard. Left out: so it is.
    pub masked_casters: bool,
    /// The scene has glass, a `Dielectric`. Left out: none. A panorama or a sky behind glass is
    /// no word about the scene: the lighting pipeline has it.
    pub glass: bool,
    /// Some of the glass is rough and blurs what is behind it. Left out: it is all clear.
    pub rough_glass: bool,
    /// The scene has clouds, a `SphereCloud`. Left out: none.
    pub clouds: bool,
}

impl Default for FrameNeeds {
    fn default() -> Self {
        Self {
            settings: LightingSettings::default(),
            intermediate: false,
            blend: false,
            #[cfg(feature = "baked-light")]
            baked: false,
            sun: true,
            lamps: true,
            #[cfg(feature = "area-lights")]
            area_lights: true,
            clusters: true,
            cluster_trees: true,
            whole: true,
            cutouts: true,
            masked_casters: true,
            glass: false,
            rough_glass: false,
            clouds: false,
        }
    }
}

impl FrameNeeds {
    /// Whether the sun, or a view of what it does, asks for its passes.
    pub fn sunlit(&self) -> bool {
        self.sun || self.settings.debug_view != crate::DebugView::Lit
    }

    /// Whether the first frame draws solid surfaces of the prepass with shaders of their own. A
    /// browser has it wait for as few pipelines as can be: where there are cutouts, their shader
    /// draws everything until [`LitRenderer::solid_ready`].
    pub fn solid_now(&self) -> bool {
        self.settings.split_cutouts && (!self.cutouts || !cfg!(target_arch = "wasm32"))
    }

    /// [`Self::solid_now`] for shadows, until [`LitRenderer::solid_shadows_ready`].
    pub fn solid_shadows_now(&self) -> bool {
        self.settings.split_shadow_cutouts && (!self.cutouts || !cfg!(target_arch = "wasm32"))
    }

    /// [`Self::sunlit`] for the lamps.
    pub fn lamplit(&self) -> bool {
        self.lamps || self.settings.debug_view != crate::DebugView::Lit
    }

    /// Whether anything is drawn by clusters.
    pub fn virtual_geometry(&self) -> bool {
        self.clusters || self.cluster_trees
    }
}

impl GpuClusterCuller {
    /// Culling of the clusters and whole instances that `needs` names. `two_phase` adds the
    /// second pass, which retests against this frame's depth.
    pub fn add_cull_pipelines(&self, set: &mut PipelineSet, needs: &FrameNeeds, two_phase: bool) {
        let dag = &self.dag;
        if needs.clusters {
            set.add(&self.reset_cull_pipeline)
                .add(&self.cull_early_pipeline)
                .add(&self.prepare_early_pipeline);
        }
        if needs.cluster_trees {
            set.add(&dag.reset_dag)
                .add(&dag.cull_tiles)
                .add(&dag.prepare_groups)
                .add(&dag.cut_groups)
                .add(&dag.prepare_early);
        }
        if needs.virtual_geometry() {
            set.add(&self.compact_pipeline)
                .add(&self.clamp_compact_pipeline);
        }
        if !two_phase {
            return;
        }
        if needs.clusters {
            set.add(&self.cull_late_pipeline)
                .add(&self.prepare_late_pipeline);
        }
        if needs.cluster_trees {
            set.add(&dag.cull_late)
                .add(&dag.cull_tiles_late)
                .add(&dag.prepare_late_groups)
                .add(&dag.cut_groups_late)
                .add(&dag.prepare_late);
        }
        if needs.whole {
            set.add(&self.reset_inst_pipeline)
                .add(&self.cull_inst_early_pipeline)
                .add(&self.prepare_inst_late_pipeline)
                .add(&self.cull_inst_late_pipeline);
            #[cfg(feature = "gpu-driven")]
            set.add(&self.compact_inst_pipeline);
        }
    }
}

/// Whether nothing waits for `solid`: it is there, or `cutout` is not in use either.
pub fn solid_beside(solid: &LazyRender, cutout: &LazyRender) -> bool {
    !cutout.is_built() || solid.ready()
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
        let virtual_draws = cull && needs.virtual_geometry();
        let mut set = PipelineSet::with_capacity(MAX_PIPELINES);

        if cull {
            self.culler
                .add_cull_pipelines(&mut set, needs, hdr && self.occlusion.is_some());
        }
        #[cfg(feature = "csm")]
        if on(crate::STAGE_CSM) && needs.sunlit()
            || on(crate::STAGE_CLUSTERED_LIGHTS) && needs.lamplit()
        {
            let solid = needs.solid_shadows_now();
            let masked = needs.cutouts || !settings.split_shadow_cutouts;
            if solid {
                set.add(&self.shadow_pipeline);
            }
            if solid && virtual_draws {
                set.add(&self.culler.shadow_virtual);
            }
            if masked || needs.masked_casters {
                set.add(&self.shadow_masked);
            }
            if masked && virtual_draws {
                set.add(&self.culler.shadow_virtual_masked);
            }
        }
        #[cfg(feature = "clustered-lights")]
        if on(crate::STAGE_CLUSTERED_LIGHTS) && needs.lamplit() && settings.light_grid.enabled {
            set.add(&self.grid_reset_pipeline)
                .add(&self.grid_inject_pipeline);
        }
        if !hdr {
            set.add(&self.lit_ldr_pipeline);
            if virtual_draws {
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
        let virtual_draws = self.supports_gpu_cull && needs.virtual_geometry();
        #[cfg(feature = "baked-light")]
        let baked = needs.baked.then(|| self.baked_light());
        #[cfg(feature = "baked-light")]
        let (prepass, prepass_virtual) = match baked {
            Some(baked) => (&baked.prepass_pipeline, &baked.prepass_virtual),
            None => (&self.prepass_pipeline, &self.culler.prepass_virtual),
        };
        #[cfg(not(feature = "baked-light"))]
        let (prepass, prepass_virtual) = (&self.prepass_pipeline, &self.culler.prepass_virtual);
        for (used, pipelines) in [
            (needs.whole || !self.supports_gpu_cull, prepass),
            (virtual_draws, prepass_virtual),
        ] {
            if used && needs.solid_now() {
                set.add(&pipelines.solid);
            }
            if used && (needs.cutouts || !settings.split_cutouts) {
                set.add(&pipelines.cutout);
            }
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
        if settings.stage_enabled(crate::STAGE_CONTACT_SHADOWS)
            && settings.contact.enabled
            && needs.sunlit()
        {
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
        let tonemapped = settings.hdr.linear_output;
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
        // Transparent surfaces in view ask for the intermediate, a frame without them does not.
        let through = linear || filtered || needs.blend;
        let straight = !linear && !filtered;
        if through && !tonemapped {
            set.add(&self.resolve_pipeline);
        }
        #[cfg(feature = "surface-shader")]
        let surface = self.surface.as_ref();
        for (needed, intermediate) in [(through, true), (straight, false)] {
            if !needed {
                continue;
            }
            #[cfg(feature = "surface-shader")]
            if let Some(surface) = surface {
                #[cfg(feature = "baked-light")]
                set.add(surface.pipeline(intermediate, needs.baked));
                #[cfg(not(feature = "baked-light"))]
                set.add(surface.pipeline(intermediate, false));
                continue;
            }
            #[cfg(feature = "area-lights")]
            let area = needs.area_lights && settings.stage_enabled(crate::STAGE_CLUSTERED_LIGHTS);
            #[cfg(not(feature = "area-lights"))]
            let area = false;
            #[cfg(feature = "baked-light")]
            if let Some(baked) = baked {
                set.add(baked.resolve_for(intermediate, area));
                continue;
            }
            set.add(self.vis_resolve.resolve_for(intermediate, area));
        }
        #[cfg(feature = "hdr-transparency")]
        if needs.blend {
            #[cfg(feature = "baked-light")]
            set.add(baked.map_or(&self.blend_pipeline, |baked| &baked.blend.pipeline));
            #[cfg(not(feature = "baked-light"))]
            set.add(&self.blend_pipeline);
        }
    }

    /// Whether a frame that sees no surface with baked light can leave its pipelines. Before
    /// the others are built, in the first moments in a browser, drawing on with the ones for
    /// baked light gives the same picture and does not stop it.
    #[cfg(feature = "baked-light")]
    pub fn draws_unbaked(&self) -> bool {
        let Some(baked) = self.baked.get() else {
            return true;
        };
        let through = self.vis_resolve.needs_intermediate();
        #[cfg(feature = "area-lights")]
        let area = self.has_area_lights;
        #[cfg(not(feature = "area-lights"))]
        let area = false;
        #[cfg(feature = "surface-shader")]
        let resolve = |baked_light| match &self.surface {
            Some(surface) => surface.pipeline(through, baked_light),
            None if baked_light => baked.resolve_for(through, area),
            None => self.vis_resolve.resolve_for(through, area),
        };
        #[cfg(not(feature = "surface-shader"))]
        let resolve = |baked_light| match baked_light {
            true => baked.resolve_for(through, area),
            false => self.vis_resolve.resolve_for(through, area),
        };
        #[cfg(feature = "hdr-transparency")]
        let blend = self.blend_pipeline.is_built() || !baked.blend.pipeline.is_built();
        #[cfg(not(feature = "hdr-transparency"))]
        let blend = true;
        // Nothing is gained by staying unless the pipelines for baked light are there.
        !resolve(true).is_built()
            || blend
                && resolve(false).is_built()
                && self.prepass_pipeline.is_built_as(&baked.prepass_pipeline)
                && (self.culler.prepass_virtual).is_built_as(&baked.prepass_virtual)
    }

    /// Whether the prepass can draw solid surfaces apart from cutouts. Where the pipelines for
    /// cutouts came first, those for solid surfaces are asked for here and compiled beside the
    /// frames; without a browser they are built at once.
    #[cfg(feature = "hdr")]
    pub fn solid_ready(&self) -> bool {
        let mut all = true;
        for pair in [&self.prepass_pipeline, &self.culler.prepass_virtual] {
            all &= solid_beside(&pair.solid, &pair.cutout);
        }
        #[cfg(feature = "baked-light")]
        if let Some(baked) = self.baked.get() {
            for pair in [&baked.prepass_pipeline, &baked.prepass_virtual] {
                all &= solid_beside(&pair.solid, &pair.cutout);
            }
        }
        all
    }

    /// [`Self::solid_ready`] for shadows.
    #[cfg(feature = "csm")]
    pub fn solid_shadows_ready(&self) -> bool {
        let culler = &self.culler;
        let whole = solid_beside(&self.shadow_pipeline, &self.shadow_masked);
        solid_beside(&culler.shadow_virtual, &culler.shadow_virtual_masked) && whole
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
            #[cfg(feature = "area-lights")]
            set.add(&self.vis_resolve.area_pipeline)
                .add(&self.vis_resolve.area_filtered_pipeline);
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
        self.culler
            .add_cull_pipelines(&mut set, &FrameNeeds::default(), true);
        #[cfg(feature = "csm")]
        set.add(&self.shadow_pipeline)
            .add(&self.shadow_masked)
            .add(&self.culler.shadow_virtual)
            .add(&self.culler.shadow_virtual_masked);
        #[cfg(feature = "hdr")]
        {
            self.prepass_pipeline.add_to(&mut set);
            self.culler.prepass_virtual.add_to(&mut set);
            set.add(&self.vis_resolve.pipeline)
                .add(&self.resolve_pipeline);
        }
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
