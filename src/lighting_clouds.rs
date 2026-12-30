use super::*;
use crate::gpu::BufferTooLarge;
impl LightingPipeline {
    /// Encode QAVR sphere-cloud compute passes when `view` contains [`crate::cloud::SphereCloud`]s.
    /// Zero-cost no-op when `view.has_clouds()` is `false`.
    pub fn encode_clouds(
        &mut self,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        view: &RenderList,
        light: Light,
        extent: [u32; 2],
    ) -> Result<(), BufferTooLarge> {
        if !view.has_clouds() {
            self.cloud_active = false;
            return Ok(());
        }
        #[cfg(feature = "hdr")]
        let linear = self.renderer.vis_resolve.linear_output;
        #[cfg(not(feature = "hdr"))]
        let linear = false;
        if self
            .cloud
            .as_ref()
            .is_some_and(|c| c.linear_output != linear)
        {
            #[cfg(feature = "pipeline-cache")]
            std::mem::swap(&mut self.cloud, &mut self.alternate_cloud);
            #[cfg(not(feature = "pipeline-cache"))]
            {
                self.cloud = None;
            }
        }
        let cloud = self.cloud.get_or_insert_with(|| {
            let format = if linear {
                w::TextureFormat::Rgba16Float
            } else {
                self.renderer.surface_format
            };
            let device = &self.renderer.device;
            let pipelines = self.deferred.clouds(device, format, linear).clone();
            crate::gpu::CloudRenderer::with_pipelines(device, linear, pipelines)
        });
        let fog_u = &self.renderer.volumetric.last_fog_uniform;
        let gaussian_density = vela_lighting::fog_bounds::up_to(
            self.settings.fog_density,
            vela_lighting::fog_bounds::MAX_FOG_MEDIUM,
        );
        cloud.fog = crate::gpu::CloudFog {
            layer0: [
                fog_u.layer0[0],
                fog_u.layer0[1],
                fog_u.layer0[2],
                fog_u.curve_and_sky_dissolve[0],
            ],
            layer1: [
                fog_u.layer1[0],
                fog_u.layer1[1],
                fog_u.layer1[2],
                fog_u.curve_and_sky_dissolve[1],
            ],
            inscatter: fog_u.inscatter_params,
            distance: [
                fog_u.distance_params[0],
                fog_u.distance_params[1],
                fog_u.clear_and_observer[3],
                gaussian_density,
            ],
            vol_flags: fog_u.vol_flags[0],
        };
        #[cfg(feature = "post")]
        {
            // Only a cloud that moved on its own, or a new one, needs its pixels told apart.
            let tracked = self.post.as_ref().is_some_and(|post| {
                post.previous.is_some() && post.settings.temporal.tracks_motion()
            });
            let old = &self.motion.clouds;
            cloud.micro_owners = linear
                && tracked
                && view.cloud_instances().len() > 1
                && view
                    .cloud_objects()
                    .iter()
                    .zip(view.cloud_instances())
                    .any(|(id, pose)| old.get(id) != Some(pose));
        }
        cloud.encode(
            queue,
            encoder,
            crate::gpu::CloudEncode {
                list: view,
                light,
                width: extent[0],
                height: extent[1],
            },
        )?;
        self.cloud_active = cloud.active_batches > 0;
        Ok(())
    }

    /// Composite previously encoded sphere clouds over `target` using the pipeline's depth buffer.
    pub fn draw_clouds(&self, encoder: &mut w::CommandEncoder, target: &w::TextureView) {
        self.draw_clouds_into(encoder, Some(target));
    }

    pub fn draw_clouds_into(
        &self,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
    ) {
        if !self.cloud_active {
            return;
        }
        let Some(cloud) = &self.cloud else {
            return;
        };
        #[cfg(feature = "hdr")]
        let target = if cloud.linear_output {
            &self.renderer.screen.hdr_view
        } else {
            let Some(target) = target else {
                return;
            };
            target
        };
        #[cfg(not(feature = "hdr"))]
        let Some(target) = target else {
            return;
        };
        #[cfg(feature = "post")]
        let visibility = cloud
            .linear_output
            .then_some(&self.renderer.screen.vis_view);
        #[cfg(not(feature = "post"))]
        let visibility = None;
        cloud.composite(encoder, target, self.renderer.depth_view(), visibility);
    }
}
