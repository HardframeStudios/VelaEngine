//! Pipelines for tables with maps that mirror/hold their edge or use parallax occlusion mapping.
//!
//! Both features are gated behind pipeline override constants in `material_maps.glsl` (`100` for
//! `MAPS_WRAP`, `103` for `MAPS_PARALLAX`). A frame pays zero cost and retains full tile/Apple GPU
//! occupancy until a table asks for them.
use crate::gpu::LitRenderer;
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};
use vela_shader::{
    LazyRender, PipelineSet,
    wgpu_ext::{FAST_PIPELINE_OPTIONS, WRAP_PIPELINE_OPTIONS, map_surface_options},
};
use wgpu as w;

/// Bit 0: installed material table has non-repeating wrap modes (`MAPS_WRAP`, override 100).
pub const MAP_FLAG_WRAPS: u8 = 1;
/// Bit 1: installed material table enables parallax occlusion mapping (`MAPS_PARALLAX`, override 103).
pub const MAP_FLAG_PARALLAX: u8 = 2;

/// Whether the installed maps need non-repeating wraps or parallax occlusion mapping.
/// The recipes of the pipelines that sample them share it and read it when they build.
#[derive(Clone, Debug, Default)]
pub struct MapWraps(pub Arc<AtomicU8>);

impl MapWraps {
    /// Whether any material in the installed table mirrors or clamps its UV edges.
    pub fn get(&self) -> bool {
        (self.0.load(Ordering::Relaxed) & MAP_FLAG_WRAPS) != 0
    }

    /// Whether any material in the installed table enables parallax occlusion mapping.
    pub fn parallax(&self) -> bool {
        cfg!(feature = "parallax") && (self.0.load(Ordering::Relaxed) & MAP_FLAG_PARALLAX) != 0
    }

    /// For non-parallax fragment stages (shadows, Z-prepass cutouts, vis-ID cutouts).
    /// Passes only override `100` (`MAPS_WRAP`) so shaders without `parallax_uv` never receive `103`.
    pub fn options(&self) -> w::PipelineCompilationOptions<'static> {
        if cfg!(feature = "materials") && self.get() {
            WRAP_PIPELINE_OPTIONS
        } else {
            FAST_PIPELINE_OPTIONS
        }
    }

    /// For surface fragment stages that invoke `parallax_uv` (prepass, forward lit, blend).
    pub fn surface_options(&self) -> w::PipelineCompilationOptions<'static> {
        map_surface_options(cfg!(feature = "materials") && self.get(), self.parallax())
    }
}

impl LitRenderer {
    /// Say whether a map of the table mirrors or holds its edge, before
    /// [`Self::frame_pipelines`]. A change makes every pipeline that samples the maps again:
    /// those that were built at once, except in a browser, the others at their first use.
    pub fn set_map_wraps(&mut self, wraps: bool) {
        self.set_map_options(wraps, self.map_wraps.parallax());
    }

    /// Say whether any material of the table uses parallax occlusion mapping (`parallax_scale > 0`).
    /// Renews only surface pipelines that call `parallax_uv`.
    pub fn set_map_parallax(&mut self, parallax: bool) {
        self.set_map_options(self.map_wraps.get(), parallax);
    }

    /// Atomically update both wrap and parallax override flags, renewing affected pipelines at most once.
    pub fn set_map_options(&mut self, wraps: bool, parallax: bool) {
        let parallax = cfg!(feature = "parallax") && parallax;
        let next = (u8::from(wraps) * MAP_FLAG_WRAPS) | (u8::from(parallax) * MAP_FLAG_PARALLAX);
        let prev = self.map_wraps.0.swap(next, Ordering::Relaxed);
        if prev == next {
            return;
        }
        let wraps_changed = (prev & MAP_FLAG_WRAPS) != (next & MAP_FLAG_WRAPS);
        let mut built = PipelineSet::with_capacity(crate::gpu_prewarm::MAX_PIPELINES);
        let mut renew = |pipeline: &mut LazyRender| {
            let old = std::mem::replace(pipeline, pipeline.again());
            if old.is_built() {
                built.add(&*pipeline);
            }
        };
        renew(&mut self.lit_ldr_pipeline);
        renew(&mut self.culler.lit_ldr_virtual);
        #[cfg(feature = "csm")]
        if wraps_changed {
            renew(&mut self.shadow_masked);
            renew(&mut self.culler.shadow_virtual_masked);
        }
        #[cfg(not(feature = "csm"))]
        let _ = wraps_changed;
        #[cfg(feature = "hdr")]
        {
            renew(&mut self.lit_hdr_pipeline);
            renew(&mut self.culler.lit_hdr_virtual);
            for pair in [&mut self.prepass_pipeline, &mut self.culler.prepass_virtual] {
                renew(&mut pair.solid);
                renew(&mut pair.cutout);
            }
        }
        #[cfg(feature = "render-forward-plus")]
        if let Some(pairs) = self.surface_ids.pipelines.get_mut() {
            for pair in pairs {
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
