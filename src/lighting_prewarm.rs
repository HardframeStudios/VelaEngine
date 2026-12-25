//! Compile pipelines before the frame that draws with them.
use super::{LightingPipeline, gpu::FrameNeeds};
use crate::{scene::Scene, shader::gpu_bridge::PipelineSet};

impl LightingPipeline {
    /// What `scene` and the current settings ask of the renderer.
    pub fn frame_needs(&self, scene: &Scene) -> FrameNeeds {
        #[cfg(feature = "post")]
        let post = self.post.is_some();
        #[cfg(not(feature = "post"))]
        let post = false;
        #[cfg(feature = "transmission")]
        let glass = self.optics.enabled
            && (self.optics.panorama.is_some()
                || self.optics.sky.is_some()
                || scene.iter::<crate::optics::Dielectric>().next().is_some());
        #[cfg(not(feature = "transmission"))]
        let glass = {
            let _ = scene;
            false
        };
        #[cfg(feature = "hdr-transparency")]
        let blend = self.materials.has_blend;
        #[cfg(not(feature = "hdr-transparency"))]
        let blend = false;
        FrameNeeds {
            settings: self.settings,
            // Debug views bypass both.
            intermediate: (post || glass) && self.settings.debug_view == super::DebugView::Lit,
            blend,
            #[cfg(feature = "baked-light")]
            baked: scene.iter::<super::baked::BakedLight>().next().is_some(),
        }
    }

    /// The lighting pipelines a frame of `scene` can draw with under the current settings.
    /// In a browser, wait for them before the first frame:
    /// `lighting.frame_pipelines(&scene).compile().await`.
    pub fn frame_pipelines(&self, scene: &Scene) -> PipelineSet {
        self.renderer.frame_pipelines(&self.frame_needs(scene))
    }

    /// The lighting pipelines of every setting. In a browser, compile them behind the
    /// first frame, or the first switch of a setting stops the picture for up to seconds:
    /// `spawn_local(lighting.pipelines().compile_each())`.
    pub fn pipelines(&self) -> PipelineSet {
        self.renderer.pipelines()
    }
}
