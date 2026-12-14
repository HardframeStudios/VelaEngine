//! Command encoding for Stages 1-6 GPU passes (CSM shadows, static/movable shadow
//! cache compositing, prepass, Forward+ light grid, GTAO + bent normals, contact shadows,
//! zero-overdraw HDR lighting, and ACES tonemap resolve).

#[cfg(feature = "hdr")]
use crate::gpu_timers::{
    SLOT_OCCLUSION_EARLY, SLOT_OCCLUSION_LATE, SLOT_PREPASS, SLOT_PREPASS_LATE, SLOT_PYRAMID,
    SLOT_TONEMAP,
};
#[cfg(feature = "clustered-lights")]
use crate::{STAGE_CLUSTERED_LIGHTS, gpu_timers::SLOT_LIGHT_GRID};
#[cfg(feature = "contact-shadows")]
use crate::{STAGE_CONTACT_SHADOWS, gpu_timers::SLOT_CONTACT};
#[cfg(feature = "csm")]
use crate::{STAGE_CSM, gpu_timers::SLOT_SHADOWS};
#[cfg(feature = "gtao")]
use crate::{STAGE_GTAO, gpu_timers::SLOT_GTAO};
use crate::{
    STAGE_HDR,
    gpu::{LitRenderer, MeshStreamRef, ShadowPassInputs},
    gpu_timers::SLOT_LIGHTING,
};
use glam::Vec3;
use wgpu as w;

#[cfg(feature = "csm")]
pub fn shadow_pass_ts<'a>(
    timers: &'a mut Option<crate::gpu_timers::StageTimers>,
    idx: &mut usize,
    total: usize,
) -> Option<w::RenderPassTimestampWrites<'a>> {
    let cur = *idx;
    *idx += 1;
    let t = timers.as_mut()?;
    if total == 1 {
        t.render_writes(SLOT_SHADOWS)
    } else if cur == 0 {
        t.render_begin_only(SLOT_SHADOWS)
    } else if cur + 1 == total {
        t.render_end_only(SLOT_SHADOWS)
    } else {
        None
    }
}

/// Emit all indexed instanced draws in a [`MeshStreamRef`]: shared buffers are
/// bound once, every draw is a range of the pooled index buffer.
pub fn draw_mesh_stream(pass: &mut w::RenderPass<'_>, stream: &MeshStreamRef<'_>) {
    let (Some(buffers), Some(rows)) = (stream.buffers, stream.rows) else {
        return;
    };
    if stream.is_empty() {
        return;
    }
    pass.set_bind_group(1, buffers.instances, &[]);
    pass.set_vertex_buffer(0, buffers.vertices.slice(..));
    pass.set_vertex_buffer(1, rows.slice(..));
    pass.set_index_buffer(buffers.indices.slice(..), w::IndexFormat::Uint32);
    for d in stream.draws {
        pass.draw_indexed(
            d.first_index..d.first_index + d.index_count,
            d.base_vertex,
            d.instances.clone(),
        );
    }
    if let Some((buffer, count)) = stream.indirect {
        pass.multi_draw_indexed_indirect(buffer, 0, count);
    }
}

impl LitRenderer {
    /// Encode all active Stages 1-6 render and compute passes into `encoder`.
    pub fn encode_frame(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: &w::TextureView,
        main_stream: &MeshStreamRef<'_>,
        shadow_inputs: &ShadowPassInputs<'_>,
        clear: Vec3,
    ) {
        #[cfg(feature = "csm")]
        self.encode_shadows(encoder, shadow_inputs);
        #[cfg(not(feature = "csm"))]
        let _ = shadow_inputs;

        let hdr_on = cfg!(feature = "hdr") && (self.active_stages & STAGE_HDR) != 0;

        // With occlusion culling the candidates of the main stream are drawn in two
        // parts: what the previous frame's depth does not hide, then, after a
        // pyramid of that depth, whatever else turns out to be in sight.
        #[cfg(feature = "hdr")]
        let mut occlusion = self.occlusion.take();
        #[cfg(not(feature = "hdr"))]
        let mut occlusion = self.occlusion.take();
        let phases = occlusion
            .as_ref()
            .filter(|_| hdr_on && main_stream.candidates.is_some())
            .and_then(|o| Some((o.draws(0)?, o.draws(1)?)))
            .map(|((early, count), (late, _))| (early.clone(), late.clone(), count));
        let early_stream = MeshStreamRef {
            indirect: phases
                .as_ref()
                .map(|(early, _, count)| (early, *count))
                .or(main_stream.indirect),
            ..*main_stream
        };
        let late_stream = phases.as_ref().map(|(_, late, count)| MeshStreamRef {
            draws: &[],
            indirect: Some((late, *count)),
            ..*main_stream
        });
        let main_stream = &early_stream;
        #[cfg(feature = "hdr")]
        let depth = (
            self.screen.depth_view.clone(),
            [self.screen.width, self.screen.height],
        );

        #[cfg(feature = "hdr")]
        if hdr_on {
            match (&mut occlusion, &late_stream) {
                (Some(occlusion), Some(late)) => {
                    occlusion.begin_frame(encoder);
                    let ts_early = self
                        .timers
                        .as_mut()
                        .and_then(|t| t.compute_writes(SLOT_OCCLUSION_EARLY));
                    occlusion.cull_timed(encoder, 0, ts_early);
                    self.encode_prepass(encoder, main_stream);
                    let clip = occlusion.clip;
                    let ts_pyr = self
                        .timers
                        .as_mut()
                        .and_then(|t| t.compute_writes(SLOT_PYRAMID));
                    occlusion.pyramid.build_timed(
                        &self.device,
                        encoder,
                        (&depth.0, depth.1),
                        clip,
                        ts_pyr,
                    );
                    let ts_late = self
                        .timers
                        .as_mut()
                        .and_then(|t| t.compute_writes(SLOT_OCCLUSION_LATE));
                    occlusion.cull_timed(encoder, 1, ts_late);
                    self.encode_prepass_part(encoder, late, true);
                }
                _ => self.encode_prepass(encoder, main_stream),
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

        self.encode_forward_lit(
            encoder,
            target,
            (main_stream, late_stream.as_ref()),
            clear,
            hdr_on,
        );
        // The pyramid built between the two parts stays for the next frame's early
        // phase. It lacks the few late draws, which can only make that phase draw more.
        if let Some(occ) = &mut occlusion {
            occ.finish_stats(encoder);
        }
        self.occlusion = occlusion;

        #[cfg(feature = "hdr")]
        if hdr_on {
            self.encode_tonemap(encoder, target);
        }

        if let Some(timers) = &mut self.timers {
            timers.finish(encoder);
        }
    }

    #[cfg(feature = "csm")]
    pub fn encode_shadows(
        &mut self,
        encoder: &mut w::CommandEncoder,
        inputs: &ShadowPassInputs<'_>,
    ) {
        if (self.active_stages & STAGE_CSM) == 0 || inputs.cascade_count == 0 {
            return;
        }
        let count = inputs.cascade_count.min(4);

        // Pre-count scheduled render passes so we attach begin/end GPU timestamps cleanly.
        let mut total_passes = 0usize;
        for i in 0..count {
            if inputs.caching_active {
                #[cfg(feature = "shadow-cache")]
                {
                    let bit = 1u8 << i;
                    if (inputs.rebuild_static_mask & bit) != 0 {
                        total_passes += 1;
                    }
                    if !inputs.movable_streams[i].is_empty() {
                        total_passes += 1;
                    }
                }
                #[cfg(not(feature = "shadow-cache"))]
                {
                    let _ = i;
                    total_passes += 1;
                }
            } else {
                total_passes += 1;
            }
        }
        if total_passes == 0 {
            return;
        }

        let mut pass_idx = 0usize;

        for i in 0..count {
            let dyn_off = i as u32 * self.shadow_stride;
            let bit = 1u8 << i;

            #[cfg(feature = "shadow-cache")]
            if inputs.caching_active {
                let rebuild_static = (inputs.rebuild_static_mask & bit) != 0;
                let has_movable = !inputs.movable_streams[i].is_empty();

                // Zero-blit TBDR shadow cache: static layers stay strictly read-only on cache hit,
                // and movable casters render into an independent array with `LoadOp::Clear(0.0)`.
                if rebuild_static {
                    let ts = shadow_pass_ts(&mut self.timers, &mut pass_idx, total_passes);
                    let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                        label: Some("vela-lighting shadow static"),
                        timestamp_writes: ts,
                        depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                            view: &self.shadow_targets.static_layer_views[i],
                            depth_ops: Some(w::Operations {
                                load: w::LoadOp::Clear(0.0),
                                store: w::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    pass.set_pipeline(&self.shadow_pipeline);
                    pass.set_bind_group(0, &self.shadow_bg, &[dyn_off]);
                    draw_mesh_stream(&mut pass, &inputs.static_streams[i]);
                }

                if has_movable {
                    let ts = shadow_pass_ts(&mut self.timers, &mut pass_idx, total_passes);
                    let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                        label: Some("vela-lighting shadow movable"),
                        timestamp_writes: ts,
                        depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                            view: &self.shadow_targets.active_layer_views[i],
                            depth_ops: Some(w::Operations {
                                load: w::LoadOp::Clear(0.0),
                                store: w::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        ..Default::default()
                    });
                    pass.set_pipeline(&self.shadow_pipeline);
                    pass.set_bind_group(0, &self.shadow_bg, &[dyn_off]);
                    draw_mesh_stream(&mut pass, &inputs.movable_streams[i]);
                }
                continue;
            }

            let _ = bit;
            let ts = shadow_pass_ts(&mut self.timers, &mut pass_idx, total_passes);
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("vela-lighting shadow full"),
                timestamp_writes: ts,
                depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                    view: &self.shadow_targets.active_layer_views[i],
                    depth_ops: Some(w::Operations {
                        load: w::LoadOp::Clear(0.0),
                        store: w::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            pass.set_pipeline(&self.shadow_pipeline);
            pass.set_bind_group(0, &self.shadow_bg, &[dyn_off]);
            draw_mesh_stream(&mut pass, &inputs.combined_streams[i]);
        }
    }

    #[cfg(feature = "hdr")]
    pub fn encode_prepass(&mut self, encoder: &mut w::CommandEncoder, stream: &MeshStreamRef<'_>) {
        self.encode_prepass_part(encoder, stream, false);
    }
    /// The prepass, or with `late` a second part that keeps what the first drew
    /// and adds the draws the occlusion test released afterwards.
    #[cfg(feature = "hdr")]
    pub fn encode_prepass_part(
        &mut self,
        encoder: &mut w::CommandEncoder,
        stream: &MeshStreamRef<'_>,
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
                view: &self.screen.normal_view,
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
        draw_mesh_stream(&mut pass, stream);
    }

    #[cfg(feature = "clustered-lights")]
    pub fn encode_light_grid(&mut self, encoder: &mut w::CommandEncoder) {
        if (self.active_stages & STAGE_CLUSTERED_LIGHTS) == 0 || self.active_local_lights == 0 {
            return;
        }
        let [gx, gy, gz] = self.active_grid_dims;
        if gx == 0 || gy == 0 || gz == 0 {
            return;
        }
        let ts = self
            .timers
            .as_mut()
            .and_then(|t| t.compute_writes(SLOT_LIGHT_GRID));
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("vela-lighting light grid"),
            timestamp_writes: ts,
        });
        pass.set_bind_group(0, &self.grid_bg, &[]);
        pass.set_pipeline(&self.grid_reset_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.grid_inject_pipeline);
        pass.dispatch_workgroups(gx, gy, gz);
    }

    #[cfg(feature = "gtao")]
    pub fn encode_gtao(&mut self, encoder: &mut w::CommandEncoder) {
        if (self.active_stages & STAGE_GTAO) == 0 {
            return;
        }
        let wx = self.screen.gtao_width.div_ceil(8);
        let wy = self.screen.gtao_height.div_ceil(8);
        if self.gtao_spatial_filter {
            let ts0 = self
                .timers
                .as_mut()
                .and_then(|t| t.compute_begin_only(SLOT_GTAO));
            {
                let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                    label: Some("vela-lighting gtao search"),
                    timestamp_writes: ts0,
                });
                pass.set_pipeline(&self.gtao_pipeline);
                pass.set_bind_group(0, &self.gtao_bg, &[]);
                pass.dispatch_workgroups(wx, wy, 1);
            }
            let ts1 = self
                .timers
                .as_mut()
                .and_then(|t| t.compute_end_only(SLOT_GTAO));
            {
                let fw_x = self.screen.width.div_ceil(8);
                let fw_y = self.screen.height.div_ceil(8);
                let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                    label: Some("vela-lighting gtao filter"),
                    timestamp_writes: ts1,
                });
                pass.set_pipeline(&self.gtao_filter_pipeline);
                pass.set_bind_group(0, &self.gtao_filter_bg, &[]);
                pass.dispatch_workgroups(fw_x, fw_y, 1);
            }
        } else {
            let ts = self
                .timers
                .as_mut()
                .and_then(|t| t.compute_writes(SLOT_GTAO));
            let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some("vela-lighting gtao search"),
                timestamp_writes: ts,
            });
            pass.set_pipeline(&self.gtao_pipeline);
            pass.set_bind_group(0, &self.gtao_bg, &[]);
            pass.dispatch_workgroups(wx, wy, 1);
        }
    }

    #[cfg(feature = "contact-shadows")]
    pub fn encode_contact_shadows(&mut self, encoder: &mut w::CommandEncoder) {
        if (self.active_stages & STAGE_CONTACT_SHADOWS) == 0 {
            return;
        }
        let wx = self.screen.width.div_ceil(8);
        let wy = self.screen.height.div_ceil(8);
        let ts = self
            .timers
            .as_mut()
            .and_then(|t| t.compute_writes(SLOT_CONTACT));
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("vela-lighting contact shadows"),
            timestamp_writes: ts,
        });
        pass.set_pipeline(&self.contact_pipeline);
        pass.set_bind_group(0, &self.contact_bg, &[]);
        pass.dispatch_workgroups(wx, wy, 1);
    }

    pub fn encode_forward_lit(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: &w::TextureView,
        (stream, late): (&MeshStreamRef<'_>, Option<&MeshStreamRef<'_>>),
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
        let (color_view, pipeline, depth_load) = if hdr_on {
            (
                &self.screen.hdr_view,
                &self.lit_hdr_pipeline,
                w::LoadOp::Load,
            )
        } else {
            (target, &self.lit_ldr_pipeline, w::LoadOp::Clear(0.0))
        };
        #[cfg(not(feature = "hdr"))]
        let (color_view, pipeline, depth_load) = {
            let _ = hdr_on;
            (target, &self.lit_ldr_pipeline, w::LoadOp::Clear(0.0))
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
        draw_mesh_stream(&mut pass, stream);
        if let Some(late) = late {
            draw_mesh_stream(&mut pass, late);
        }
    }

    #[cfg(feature = "hdr")]
    pub fn encode_tonemap(&mut self, encoder: &mut w::CommandEncoder, target: &w::TextureView) {
        let ts = self
            .timers
            .as_mut()
            .and_then(|t| t.render_writes(SLOT_TONEMAP));
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting tonemap"),
            timestamp_writes: ts,
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::BLACK),
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(&self.resolve_pipeline);
        pass.set_bind_group(0, &self.resolve_bg, &[]);
        pass.draw(0..3, 0..1);
    }
}
