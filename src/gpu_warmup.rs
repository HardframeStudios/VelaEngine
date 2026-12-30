#[cfg(feature = "clouds")]
use super::CloudRenderer;
use super::lock_scene;
use crate::lighting::LightingPipeline;
impl LightingPipeline {
    /// Warm sparse edits, HDR resolve and optional cloud output variants during loading.
    pub fn prewarm(&mut self, clouds: bool) -> &mut Self {
        #[cfg(feature = "clouds")]
        let owners = self.tracks_motion();
        let r = &mut self.renderer;
        let device = &r.device;
        lock_scene(&self.scene_gpu)
            .instances
            .prepare_scatter(device);
        #[cfg(feature = "hdr")]
        r.vis_resolve.filtered_pipeline.build();
        #[cfg(feature = "clouds")]
        if clouds {
            // Prewarming is idempotent even after rendering to a linear target.
            if self.cloud.as_ref().is_some_and(|c| c.linear_output) {
                std::mem::swap(&mut self.cloud, &mut self.alternate_cloud);
            }
            let warm = |format, linear| {
                let pipelines = self.deferred.clouds(device, format, linear).clone();
                pipelines.frame(owners).build();
                CloudRenderer::with_pipelines(device, linear, pipelines)
            };
            self.cloud
                .get_or_insert_with(|| warm(r.surface_format, false));
            #[cfg(feature = "hdr")]
            self.alternate_cloud
                .get_or_insert_with(|| warm(wgpu::TextureFormat::Rgba16Float, true));
        }
        #[cfg(not(feature = "clouds"))]
        let _ = clouds;
        self
    }
}
