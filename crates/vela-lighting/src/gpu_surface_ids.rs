//! Ids and normals of visible surfaces for Forward+.
//!
//! Its depth-only prepass leaves `screen.vis_view` as another frame or method left it. Frames
//! that track motion draw the prepass of the visibility buffer in its place, and so do those of a
//! view that had decals the last time. The first decals of a view come when the scene is shaded
//! already: they draw the ids over the finished depth.
use crate::{
    gpu::{LitRenderer, MeshStreamRef},
    gpu_coverage::{PrepassKind, PrepassPipelines},
    gpu_cull::GpuClusterCuller,
    gpu_passes::{draw_mesh_stream, draw_whole_part},
};
use std::{cell::Cell, sync::OnceLock};
use wgpu as w;

/// State of the ids in `screen.vis_view` under Forward+.
#[derive(Default)]
pub struct SurfaceIds {
    /// They are of this frame.
    pub written: Cell<bool>,
    /// For whole meshes and for clusters, over the finished depth.
    pub pipelines: OnceLock<[PrepassPipelines; 2]>,
}

impl LitRenderer {
    pub fn surface_id_pipelines(&self) -> &[PrepassPipelines; 2] {
        self.surface_ids.pipelines.get_or_init(|| {
            let device = &self.device;
            // SAFETY: Build-time Naga-validated GLSL shader matching `prepass_contract()`.
            let shader = unsafe {
                crate::gpu_layouts::create_trusted_shader_module(
                    device,
                    Some("vela-lighting surface ids"),
                    crate::gpu::PREPASS_SHADER,
                )
            };
            let view = crate::contracts::prepass_contract().create_bind_group_layout(
                device,
                0,
                Some("vela-lighting surface ids bgl"),
            );
            #[cfg(feature = "materials")]
            let instances = &self.mesh_bgl;
            #[cfg(not(feature = "materials"))]
            let instances = &self.instances_bgl;
            [false, true].map(|clusters| {
                let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                    label: Some("vela-lighting surface ids pl"),
                    bind_group_layouts: &[
                        Some(&view),
                        Some(instances),
                        clusters.then_some(&self.culler.layouts.virtual_bgl),
                    ][..2 + usize::from(clusters)],
                    immediate_size: 0,
                });
                let kind = PrepassKind {
                    clusters,
                    over_depth: true,
                    ..Default::default()
                };
                PrepassPipelines::new(device, &layout, &shader, &self.map_wraps, kind)
            })
        })
    }

    /// Whether a reader of `screen.vis_view` has to call [`Self::encode_surface_ids`] first.
    pub fn lacks_surface_ids(&self) -> bool {
        self.render_stats.method == crate::RenderMethod::ForwardPlus
            && !self.surface_ids.written.get()
    }

    /// Write the ids of the surfaces that `screen.depth_view` shows. `stream` is the one the
    /// frame was drawn with.
    pub fn encode_surface_ids(&self, encoder: &mut w::CommandEncoder, stream: &MeshStreamRef<'_>) {
        let flags = self.build_forward_plus_plan().cull_flags();
        let [whole, clusters] = self.surface_id_pipelines();
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting surface ids"),
            color_attachments: &self
                .screen
                .prepass_colors(w::LoadOp::Clear(w::Color::TRANSPARENT), None),
            depth_stencil_attachment: crate::gpu_forward_plus::depth_att(
                &self.screen.depth_view,
                w::LoadOp::Load,
                w::StoreOp::Store,
            ),
            ..Default::default()
        });
        pass.set_bind_group(0, &self.prepass_bg, &[]);
        let parts = [false, true].map(|late| (late, flags.run_two_phase || !late));
        if flags.has_whole_occ {
            let batches = &self.culler.whole_insts;
            for cutout in [false, true] {
                if !batches.part(cutout).is_empty() {
                    pass.set_pipeline(whole.get(cutout));
                    for (late, _) in parts.into_iter().filter(|part| part.1) {
                        draw_whole_part(&mut pass, stream, batches, late, cutout);
                    }
                }
            }
        } else if !stream.is_empty() {
            pass.set_pipeline(whole.get(!stream.solid));
            draw_mesh_stream(&mut pass, stream);
        }
        if flags.has_gpu_clusters
            && let Some(buffers) = stream.buffers
        {
            pass.set_bind_group(1, buffers.instances, &[]);
            let slot = &self.culler.main_clusters;
            for cutout in [false, true] {
                if slot.coverage.has(cutout) {
                    pass.set_pipeline(clusters.get(cutout));
                    for (late, _) in parts.into_iter().filter(|part| part.1) {
                        if !late || flags.has_cluster_occ {
                            GpuClusterCuller::draw_virtual_part(&mut pass, slot, late, cutout);
                        }
                    }
                }
            }
        }
        drop(pass);
        self.surface_ids.written.set(true);
    }
}
