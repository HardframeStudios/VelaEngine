#[cfg(feature = "clouds")]
use super::CloudRenderer;
use super::{lock_scene, pool::InstanceScatterState};
use crate::lighting::LightingPipeline;
impl LightingPipeline {
    /// Warm sparse edits, HDR resolve and optional cloud output variants during loading.
    pub fn prewarm(&mut self, clouds: bool) -> &mut Self {
        let r = &mut self.renderer;
        let device = &r.device;
        lock_scene(&self.scene_gpu)
            .instances
            .scatter
            .get_or_insert_with(|| InstanceScatterState::new(device));
        #[cfg(feature = "hdr")]
        r.vis_resolve.filtered_pipeline.get_or_insert_with(|| {
            crate::lighting::gpu_vis::create_vis_resolve_pipeline(
                device,
                &r.lit_bgl,
                &r.instances_bgl,
                &r.vis_resolve.bgl,
                &r.vis_resolve.shader,
                crate::lighting::gpu_targets::HDR_FORMAT,
            )
        });
        #[cfg(feature = "clouds")]
        if clouds {
            // Prewarming is idempotent even after rendering to a linear target.
            if self.cloud.as_ref().is_some_and(|c| c.linear_output) {
                std::mem::swap(&mut self.cloud, &mut self.alternate_cloud);
            }
            self.cloud
                .get_or_insert_with(|| CloudRenderer::new(device, r.surface_format));
            #[cfg(feature = "hdr")]
            self.alternate_cloud.get_or_insert_with(|| {
                CloudRenderer::with_output(device, wgpu::TextureFormat::Rgba16Float, true)
            });
        }
        #[cfg(not(feature = "clouds"))]
        let _ = clouds;
        self
    }
}
