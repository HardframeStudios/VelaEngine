//! GPU-driven cluster culling, two-phase Hi-Z occlusion, and whole-instance batched
//! indirect command encoding for [`LitRenderer`].

#[cfg(feature = "hdr")]
use crate::gpu_timers::{
    SLOT_OCCLUSION_EARLY, SLOT_OCCLUSION_LATE, SLOT_PREPASS, SLOT_PREPASS_LATE, SLOT_PYRAMID,
};
use crate::{
    gpu::{LitRenderer, MeshStreamRef},
    gpu_cull::{GpuClusterCuller, WholeInstSlotBuffers},
    gpu_passes::draw_mesh_stream,
    gpu_timers::SLOT_LIGHTING,
};
use glam::Vec3;
use wgpu as w;

/// Draw whole-mesh batches filtered by [`WholeInstSlotBuffers`] via `multi_draw_indexed_indirect`.
pub fn draw_whole_indirect(
    pass: &mut w::RenderPass<'_>,
    stream: &MeshStreamRef<'_>,
    whole: &WholeInstSlotBuffers,
    late: bool,
) {
    let Some(buffers) = stream.buffers else {
        return;
    };
    if whole.active_batches == 0 || whole.active_instances == 0 {
        return;
    }
    let (draws, rows) = if late {
        (&whole.late_draws, &whole.late_rows)
    } else {
        (&whole.early_draws, &whole.early_rows)
    };
    pass.set_bind_group(1, buffers.instances, &[]);
    pass.set_vertex_buffer(0, buffers.vertices.slice(..));
    pass.set_vertex_buffer(1, rows.slice(..));
    pass.set_index_buffer(buffers.indices.slice(..), w::IndexFormat::Uint32);
    pass.multi_draw_indexed_indirect(draws, 0, whole.active_batches);
}

/// Flags describing which GPU-driven culling paths run for the current frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameCullFlags {
    pub has_gpu_clusters: bool,
    pub has_cluster_occ: bool,
    pub has_whole_occ: bool,
    pub run_two_phase: bool,
}

impl LitRenderer {
    pub fn encode_main_gpu_cull(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: &w::TextureView,
        main_stream: &MeshStreamRef<'_>,
        clear: Vec3,
        hdr_on: bool,
    ) {
        let has_flat = self.culler.main_clusters.active_clusters > 0;
        let has_dag = self.culler.main_clusters.active_dag_tiles > 0;
        let has_gpu_clusters = has_flat || has_dag;
        let occ_on = hdr_on && self.occlusion.is_some();
        let has_whole_occ = occ_on
            && self.culler.whole_insts.active_batches > 0
            && self.culler.whole_insts.active_instances > 0;
        let has_flat_occ = occ_on && has_flat;
        let has_dag_occ = occ_on && has_dag;
        let has_cluster_occ = has_flat_occ || has_dag_occ;
        let run_two_phase = has_cluster_occ || has_whole_occ;
        let flags = FrameCullFlags {
            has_gpu_clusters,
            has_cluster_occ,
            has_whole_occ,
            run_two_phase,
        };

        self.culler
            .begin_frame_stats(encoder, has_flat_occ, has_dag_occ, has_whole_occ);

        if has_gpu_clusters || has_whole_occ {
            #[cfg(feature = "hdr")]
            if crate::audit_probe::timers_on() {
                let ts_probe = self
                    .timers
                    .as_mut()
                    .and_then(|t| t.compute_writes(crate::gpu_timers::AUD_PROBE));
                let _probe = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                    label: Some("vela audit probe"),
                    timestamp_writes: ts_probe,
                });
            }
            #[cfg(feature = "hdr")]
            let ts_e0 = if crate::audit_probe::timers_on() {
                self.timers
                    .as_mut()
                    .and_then(|t| t.compute_writes(crate::gpu_timers::AUD_MAIN_CULL))
            } else if has_gpu_clusters {
                self.timers
                    .as_mut()
                    .and_then(|t| t.compute_begin_only(SLOT_OCCLUSION_EARLY))
            } else {
                self.timers
                    .as_mut()
                    .and_then(|t| t.compute_writes(SLOT_OCCLUSION_EARLY))
            };
            #[cfg(not(feature = "hdr"))]
            let ts_e0: Option<w::ComputePassTimestampWrites<'_>> = None;

            {
                let mut cpass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                    label: Some("vela-lighting gpu cull early"),
                    timestamp_writes: ts_e0,
                });
                if has_flat {
                    self.culler
                        .encode_cluster_early_cull(&mut cpass, &self.culler.main_clusters);
                }
                if has_dag {
                    self.culler.dag.encode_tile_pass(
                        &mut cpass,
                        &self.culler.main_clusters,
                        has_flat,
                    );
                }
                if has_whole_occ {
                    self.culler.encode_whole_early_into(&mut cpass);
                }
            }
            crate::audit_probe::gap_mark(
                &mut self.timers,
                encoder,
                crate::gpu_timers::AUD_GAP_COPY1,
                true,
            );
            if has_gpu_clusters {
                GpuClusterCuller::copy_cluster_dispatch(encoder, &self.culler.main_clusters);
            }
            if has_whole_occ {
                self.culler.copy_whole_dispatch(encoder);
            }
            crate::audit_probe::gap_mark(
                &mut self.timers,
                encoder,
                crate::gpu_timers::AUD_GAP_COPY1,
                false,
            );
            if has_dag {
                {
                    #[cfg(feature = "hdr")]
                    let ts_g = if crate::audit_probe::timers_on() {
                        self.timers
                            .as_mut()
                            .and_then(|t| t.compute_writes(crate::gpu_timers::AUD_MAIN_GROUPS))
                    } else {
                        None
                    };
                    #[cfg(not(feature = "hdr"))]
                    let ts_g: Option<w::ComputePassTimestampWrites<'_>> = None;
                    let mut cpass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                        label: Some("vela-lighting gpu dag groups"),
                        timestamp_writes: ts_g,
                    });
                    self.culler
                        .dag
                        .encode_group_pass(&mut cpass, &self.culler.main_clusters);
                }
                crate::audit_probe::gap_mark(
                    &mut self.timers,
                    encoder,
                    crate::gpu_timers::AUD_GAP_COPY2,
                    true,
                );
                GpuClusterCuller::copy_cluster_dispatch(encoder, &self.culler.main_clusters);
                crate::audit_probe::gap_mark(
                    &mut self.timers,
                    encoder,
                    crate::gpu_timers::AUD_GAP_COPY2,
                    false,
                );
            }
            if has_gpu_clusters {
                #[cfg(feature = "hdr")]
                let ts_ec = if crate::audit_probe::timers_on() {
                    self.timers
                        .as_mut()
                        .and_then(|t| t.compute_writes(crate::gpu_timers::AUD_MAIN_COMPACT))
                } else {
                    self.timers
                        .as_mut()
                        .and_then(|t| t.compute_end_only(SLOT_OCCLUSION_EARLY))
                };
                #[cfg(not(feature = "hdr"))]
                let ts_ec: Option<w::ComputePassTimestampWrites<'_>> = None;
                let mut cpass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                    label: Some("vela-lighting gpu compact early"),
                    timestamp_writes: ts_ec,
                });
                self.culler
                    .encode_cluster_early_compact(&mut cpass, &self.culler.main_clusters);
            }
        }

        #[cfg(feature = "hdr")]
        if hdr_on {
            self.encode_prepass_gpu_cull(encoder, main_stream, flags, false);
            if run_two_phase {
                let depth_view = self.screen.depth_view.clone();
                let depth_size = [self.screen.width, self.screen.height];
                let screen_gen = self.screen.generation;
                let cam = self.frame_cam;
                let ts_pyr = self
                    .timers
                    .as_mut()
                    .and_then(|t| t.compute_writes(SLOT_PYRAMID));
                if let Some(occ) = &mut self.occlusion {
                    occ.pyramid.build_cached_timed(
                        &self.device,
                        encoder,
                        (&depth_view, depth_size, screen_gen),
                        cam.clip,
                        ts_pyr,
                    );
                    occ.pyramid
                        .set_camera_params(cam.view, cam.proj, cam.near, cam.is_ortho);
                }
                let ts_l0 = if has_cluster_occ {
                    self.timers
                        .as_mut()
                        .and_then(|t| t.compute_begin_only(SLOT_OCCLUSION_LATE))
                } else {
                    self.timers
                        .as_mut()
                        .and_then(|t| t.compute_writes(SLOT_OCCLUSION_LATE))
                };
                {
                    let mut cpass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                        label: Some("vela-lighting gpu cull late"),
                        timestamp_writes: ts_l0,
                    });
                    if has_flat_occ {
                        self.culler
                            .encode_cluster_late_cull(&mut cpass, &self.culler.main_clusters);
                    }
                    if has_dag_occ {
                        self.culler
                            .dag
                            .encode_late_pass(&mut cpass, &self.culler.main_clusters);
                    }
                    if has_whole_occ {
                        self.culler.encode_whole_late_into(&mut cpass);
                    }
                }
                if has_dag_occ {
                    GpuClusterCuller::copy_cluster_dispatch(encoder, &self.culler.main_clusters);
                    let mut cpass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                        label: Some("vela-lighting gpu dag groups late"),
                        timestamp_writes: None,
                    });
                    self.culler
                        .dag
                        .encode_late_group_pass(&mut cpass, &self.culler.main_clusters);
                }
                if has_cluster_occ {
                    GpuClusterCuller::copy_cluster_dispatch(encoder, &self.culler.main_clusters);
                    let ts_lc = self
                        .timers
                        .as_mut()
                        .and_then(|t| t.compute_end_only(SLOT_OCCLUSION_LATE));
                    let mut cpass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                        label: Some("vela-lighting gpu compact late"),
                        timestamp_writes: ts_lc,
                    });
                    self.culler
                        .encode_cluster_late_compact(&mut cpass, &self.culler.main_clusters);
                }
                self.encode_prepass_gpu_cull(encoder, main_stream, flags, true);
            }
        }

        #[cfg(feature = "clustered-lights")]
        self.encode_light_grid(encoder);

        #[cfg(feature = "gtao")]
        if hdr_on {
            self.encode_gtao(encoder);
        }

        #[cfg(feature = "contact-shadows")]
        if hdr_on {
            self.encode_contact_shadows(encoder);
        }

        #[cfg(feature = "hdr")]
        if hdr_on {
            self.encode_vis_resolve(encoder, target, main_stream, clear);
        } else {
            self.encode_forward_lit_gpu_cull(encoder, target, main_stream, flags, clear, false);
        }
        #[cfg(not(feature = "hdr"))]
        self.encode_forward_lit_gpu_cull(encoder, target, main_stream, flags, clear, false);
        self.culler.finish_stats(encoder);
    }

    #[cfg(feature = "hdr")]
    pub fn encode_prepass_gpu_cull(
        &mut self,
        encoder: &mut w::CommandEncoder,
        stream: &MeshStreamRef<'_>,
        flags: FrameCullFlags,
        late: bool,
    ) {
        let slot = if late {
            SLOT_PREPASS_LATE
        } else {
            SLOT_PREPASS
        };
        let ts = self.timers.as_mut().and_then(|t| t.render_writes(slot));
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some(if late {
                "vela-lighting prepass late"
            } else {
                "vela-lighting prepass"
            }),
            timestamp_writes: ts,
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &self.screen.vis_view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: if late {
                        w::LoadOp::Load
                    } else {
                        w::LoadOp::Clear(w::Color::TRANSPARENT)
                    },
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &self.screen.depth_view,
                depth_ops: Some(w::Operations {
                    load: if late {
                        w::LoadOp::Load
                    } else {
                        w::LoadOp::Clear(0.0)
                    },
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.prepass_pipeline);
        pass.set_bind_group(0, &self.prepass_bg, &[]);
        if flags.has_whole_occ {
            draw_whole_indirect(&mut pass, stream, &self.culler.whole_insts, late);
        } else if !late {
            draw_mesh_stream(&mut pass, stream);
        }
        let draw_virtual = if late {
            flags.has_cluster_occ
        } else {
            flags.has_gpu_clusters
        };
        if draw_virtual && let Some(buffers) = stream.buffers {
            pass.set_pipeline(&self.culler.prepass_virtual);
            pass.set_bind_group(0, &self.prepass_bg, &[]);
            pass.set_bind_group(1, buffers.instances, &[]);
            GpuClusterCuller::draw_virtual_slot(&mut pass, &self.culler.main_clusters, late);
        }
    }

    pub fn encode_forward_lit_gpu_cull(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: &w::TextureView,
        stream: &MeshStreamRef<'_>,
        flags: FrameCullFlags,
        clear: Vec3,
        hdr_on: bool,
    ) {
        let clear_color = w::Color {
            r: clear.x as f64,
            g: clear.y as f64,
            b: clear.z as f64,
            a: 1.0,
        };
        let ts = self
            .timers
            .as_mut()
            .and_then(|t| t.render_writes(SLOT_LIGHTING));

        #[cfg(feature = "hdr")]
        let (color_view, pipeline, virtual_pipeline, depth_load) = if hdr_on {
            (
                &self.screen.hdr_view,
                &self.lit_hdr_pipeline,
                &self.culler.lit_hdr_virtual,
                w::LoadOp::Load,
            )
        } else {
            (
                target,
                &self.lit_ldr_pipeline,
                &self.culler.lit_ldr_virtual,
                w::LoadOp::Clear(0.0),
            )
        };
        #[cfg(not(feature = "hdr"))]
        let (color_view, pipeline, virtual_pipeline, depth_load) = {
            let _ = hdr_on;
            (
                target,
                &self.lit_ldr_pipeline,
                &self.culler.lit_ldr_virtual,
                w::LoadOp::Clear(0.0),
            )
        };

        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting forward lit"),
            timestamp_writes: ts,
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(clear_color),
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &self.screen.depth_view,
                depth_ops: Some(w::Operations {
                    load: depth_load,
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.lit_bg, &[]);
        if flags.has_whole_occ {
            draw_whole_indirect(&mut pass, stream, &self.culler.whole_insts, false);
            draw_whole_indirect(&mut pass, stream, &self.culler.whole_insts, true);
        } else {
            draw_mesh_stream(&mut pass, stream);
        }
        if flags.has_gpu_clusters
            && let Some(buffers) = stream.buffers
        {
            pass.set_pipeline(virtual_pipeline);
            pass.set_bind_group(0, &self.lit_bg, &[]);
            pass.set_bind_group(1, buffers.instances, &[]);
            GpuClusterCuller::draw_virtual_slot(&mut pass, &self.culler.main_clusters, false);
            if flags.has_cluster_occ {
                GpuClusterCuller::draw_virtual_slot(&mut pass, &self.culler.main_clusters, true);
            }
        }
    }
}
