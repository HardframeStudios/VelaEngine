use super::{CloudRenderer, lock_scene, pool::InstanceScatterState};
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
        {
            // The stages of the first frame, unless its scene switches one off.
            let stages =
                self.settings.stages & crate::lighting::LightingSettings::compiled_stage_mask();
            let key = crate::lighting::gpu_vis::ResolveKey {
                format: crate::lighting::gpu_targets::HDR_FORMAT,
                debug_view: self.settings.debug_view.as_u32(),
                stages,
                volume_stages: stages & crate::lighting::STAGE_VOLUMETRICS,
            };
            if !r.vis_resolve.variants.iter().any(|(k, _)| *k == key) {
                let pipeline = crate::lighting::gpu_vis::create_vis_resolve_pipeline(
                    device,
                    &r.lit_bgl,
                    &r.instances_bgl,
                    &r.vis_resolve.bgl,
                    &r.vis_resolve.shader,
                    key,
                );
                r.vis_resolve.variants.push((key, pipeline));
            }
        }
        if clouds {
            // Prewarming is idempotent even after rendering to a linear target.
            if self.cloud.as_ref().is_some_and(|c| c.linear_output) {
                std::mem::swap(&mut self.cloud, &mut self.alternate_cloud);
            }
            self.cloud
                .get_or_insert_with(|| CloudRenderer::new(device, r.surface_format));
            #[cfg(feature = "hdr")]
            self.alternate_cloud.get_or_insert_with(|| {
                let mut cloud = CloudRenderer::new(device, wgpu::TextureFormat::Rgba16Float);
                cloud.linear_output = true;
                cloud
            });
        }
        self
    }
}
