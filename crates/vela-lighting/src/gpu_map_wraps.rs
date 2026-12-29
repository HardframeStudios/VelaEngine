//! Pipelines for tables with maps that mirror or hold their edge.
//!
//! The code that turns their coordinates is behind a pipeline constant of
//! `material_maps.glsl`. A frame costs what it did without it until a table asks for it.
use crate::gpu::LitRenderer;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use vela_shader::{FAST_PIPELINE_OPTIONS, LazyRender, PipelineSet, WRAP_PIPELINE_OPTIONS};
use wgpu as w;

/// Whether the installed maps need it. The recipes of the pipelines that sample them share
/// it and read it when they build.
#[derive(Clone, Debug, Default)]
pub struct MapWraps(pub Arc<AtomicBool>);

impl MapWraps {
    pub fn get(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    /// For the fragment stage of a pipeline that samples the maps.
    pub fn options(&self) -> w::PipelineCompilationOptions<'static> {
        if cfg!(feature = "materials") && self.get() {
            WRAP_PIPELINE_OPTIONS
        } else {
            FAST_PIPELINE_OPTIONS
        }
    }
}

impl LitRenderer {
    /// Say whether a map of the table mirrors or holds its edge, before
    /// [`Self::frame_pipelines`]. A change makes every pipeline that samples the maps again:
    /// those that were built at once, except in a browser, the others at their first use.
    pub fn set_map_wraps(&mut self, wraps: bool) {
        if self.map_wraps.0.swap(wraps, Ordering::Relaxed) == wraps {
            return;
        }
        let mut built = PipelineSet::with_capacity(crate::gpu_prewarm::MAX_PIPELINES);
        let mut renew = |pipeline: &mut LazyRender| {
            let old = std::mem::replace(pipeline, pipeline.again());
            if old.is_built() {
                built.add(&*pipeline);
            }
        };
        #[cfg(feature = "vertex-colors")]
        if let Some(colors) = self.vertex_colors.as_mut() {
            renew(&mut colors.direct);
            renew(&mut colors.clusters);
            #[cfg(feature = "hdr")]
            for pair in [&mut colors.prepass, &mut colors.prepass_virtual] {
                renew(&mut pair.solid);
                renew(&mut pair.cutout);
            }
        }
        renew(&mut self.lit_ldr_pipeline);
        renew(&mut self.culler.lit_ldr_virtual);
        #[cfg(feature = "csm")]
        {
            renew(&mut self.shadow_masked);
            renew(&mut self.culler.shadow_virtual_masked);
        }
        #[cfg(feature = "hdr")]
        {
            renew(&mut self.lit_hdr_pipeline);
            renew(&mut self.culler.lit_hdr_virtual);
            for pair in [&mut self.prepass_pipeline, &mut self.culler.prepass_virtual] {
                renew(&mut pair.solid);
                renew(&mut pair.cutout);
            }
        }
        #[cfg(feature = "hdr-transparency")]
        renew(&mut self.blend_pipeline);
        #[cfg(feature = "baked-light")]
        if let Some(baked) = self.baked.get_mut() {
            for pair in [&mut baked.prepass_pipeline, &mut baked.prepass_virtual] {
                renew(&mut pair.solid);
                renew(&mut pair.cutout);
            }
            #[cfg(feature = "hdr-transparency")]
            renew(&mut baked.blend.pipeline);
        }
        built.ahead();
    }
}
