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

/// Whether whole meshes draw with an indirect count. Mesa's llvmpipe has the feature, but keeps
/// the count for the plain indirect draws that follow in the pass, so clusters would go missing.
#[cfg(feature = "gpu-driven")]
pub fn counted_draws(device: &w::Device) -> bool {
    let offered = device.features();
    offered.contains(w::Features::MULTI_DRAW_INDIRECT_COUNT)
        && device.adapter_info().driver != "llvmpipe"
}

/// Draw whole-mesh batches filtered by [`WholeInstSlotBuffers`] via `multi_draw_indexed_indirect`.
pub fn draw_whole_indirect(
    pass: &mut w::RenderPass<'_>,
    stream: &MeshStreamRef<'_>,
    whole: &WholeInstSlotBuffers,
    late: bool,
) {
    for cutout in [false, true] {
        draw_whole_part(pass, stream, whole, late, cutout);
    }
}

/// The batches of [`draw_whole_indirect`] that cover all of their pixels, or those that may
/// discard.
pub fn draw_whole_part(
    pass: &mut w::RenderPass<'_>,
    stream: &MeshStreamRef<'_>,
    whole: &WholeInstSlotBuffers,
    late: bool,
    cutout: bool,
) {
    let Some(buffers) = stream.buffers else {
        return;
    };
    let batches = whole.part(cutout);
    if batches.is_empty() || whole.active_instances == 0 {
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
    let count = batches.len() as u32;
    #[cfg(feature = "gpu-driven")]
    {
        let offset = u64::from(whole.active_batches + batches.start) * 20;
        if whole.counted {
            pass.multi_draw_indexed_indirect_count(
                draws,
                offset,
                &whole.ctrl_buf,
                28 + 4 * u64::from(late) + 8 * u64::from(cutout),
                count,
            );
        } else {
            // Backends without indirect count consume a reset, zero-instance tail.
            pass.multi_draw_indexed_indirect(draws, offset, count);
        }
    }
    #[cfg(not(feature = "gpu-driven"))]
    pass.multi_draw_indexed_indirect(draws, u64::from(batches.start) * 20, count);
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
        self.encode_main_gpu_cull_into(encoder, Some(target), main_stream, clear, hdr_on);
    }

    pub fn encode_main_gpu_cull_into(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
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
            let ts_e0 = self
                .timers
                .as_mut()
                .and_then(|t| t.compute_writes(SLOT_OCCLUSION_EARLY));
            #[cfg(not(feature = "hdr"))]
            let ts_e0: Option<w::ComputePassTimestampWrites<'_>> = None;

            // One pass for cull, DAG cut and compaction: every `prepare_*`
            // entry writes the indirect arguments of the next stage into the
            // slot's dispatch buffer, so no stage waits for a buffer copy
            // between passes.
            let mut cpass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some("vela-lighting gpu cull early"),
                timestamp_writes: ts_e0,
            });
            if has_flat {
                self.culler
                    .encode_cluster_early_cull(&mut cpass, &self.culler.main_clusters);
            }
            if has_dag {
                self.culler
                    .dag
                    .encode_tile_pass(&mut cpass, &self.culler.main_clusters, has_flat);
            }
            if has_whole_occ {
                self.culler.encode_whole_early_into(&mut cpass);
            }
            if has_dag {
                self.culler
                    .dag
                    .encode_group_pass(&mut cpass, &self.culler.main_clusters);
            }
            let skip_early_compact =
                hdr_on && self.method_replaces_cluster_compact(main_stream, flags, false);
            if has_gpu_clusters && !skip_early_compact {
                self.culler
                    .encode_cluster_early_compact(&mut cpass, &self.culler.main_clusters);
            }
        }

        #[cfg(feature = "render-forward-plus")]
        if hdr_on && self.render_method == crate::RenderMethod::ForwardPlus {
            self.encode_forward_plus_into(encoder, target, main_stream, clear);
            self.culler.finish_stats(encoder);
            return;
        }

        #[cfg(feature = "hdr")]
        if hdr_on {
            self.encode_prepass_method_gpu_cull(encoder, main_stream, flags, false);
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
                let ts_l0 = self
                    .timers
                    .as_mut()
                    .and_then(|t| t.compute_writes(SLOT_OCCLUSION_LATE));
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
                    if has_dag_occ {
                        self.culler
                            .dag
                            .encode_late_group_pass(&mut cpass, &self.culler.main_clusters);
                    }
                    let skip_late_compact =
                        self.method_replaces_cluster_compact(main_stream, flags, true);
                    if has_cluster_occ && !skip_late_compact {
                        self.culler
                            .encode_cluster_late_compact(&mut cpass, &self.culler.main_clusters);
                    }
                }
                self.encode_prepass_method_gpu_cull(encoder, main_stream, flags, true);
            }
        }

        #[cfg(feature = "render-visibility-true")]
        if hdr_on && self.render_method == crate::RenderMethod::TrueVisibility {
            self.encode_true_vis_decode(encoder, main_stream);
        }

        #[cfg(feature = "clustered-lights")]
        {
            self.light_grid_encoded.set(false);
            if !self.skips_clustered_light_grid() {
                self.encode_light_grid(encoder);
                self.light_grid_encoded.set(true);
            }
        }

        #[cfg(feature = "gtao")]
        if hdr_on {
            self.encode_gtao(encoder);
        }

        #[cfg(feature = "contact-shadows")]
        if hdr_on {
            self.encode_contact_shadows(encoder);
        }

        #[cfg(feature = "volumetric-fog")]
        if hdr_on {
            self.encode_volume_depth(encoder, run_two_phase);
        }

        #[cfg(feature = "hdr")]
        if hdr_on {
            self.encode_hdr_resolve_dispatch(encoder, target, main_stream, clear);
        } else if let Some(target) = target {
            self.encode_forward_lit_gpu_cull(encoder, target, main_stream, flags, clear, false);
        }
        #[cfg(not(feature = "hdr"))]
        if let Some(target) = target {
            self.encode_forward_lit_gpu_cull(encoder, target, main_stream, flags, clear, false);
        }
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
            color_attachments: &self.screen.prepass_colors(
                if late {
                    w::LoadOp::Load
                } else {
                    w::LoadOp::Clear(w::Color::TRANSPARENT)
                },
                #[cfg(feature = "baked-light")]
                self.baked.get().and_then(|b| Some(b.prepass()?.1)),
                #[cfg(not(feature = "baked-light"))]
                None,
            ),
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
        let (whole, clusters) = self.begin_prepass(&mut pass);
        if flags.has_whole_occ {
            let batches = &self.culler.whole_insts;
            for cutout in [false, true] {
                if !batches.part(cutout).is_empty() {
                    pass.set_pipeline(whole.get(cutout));
                    draw_whole_part(&mut pass, stream, batches, late, cutout);
                }
            }
        } else if !late && !stream.is_empty() {
            pass.set_pipeline(whole.get(!stream.solid));
            draw_mesh_stream(&mut pass, stream);
        }
        let draw_virtual = if late {
            flags.has_cluster_occ
        } else {
            flags.has_gpu_clusters
        };
        if draw_virtual && let Some(buffers) = stream.buffers {
            pass.set_bind_group(1, buffers.instances, &[]);
            let slot = &self.culler.main_clusters;
            for cutout in [false, true] {
                if slot.coverage.has(cutout) {
                    pass.set_pipeline(clusters.get(cutout));
                    GpuClusterCuller::draw_virtual_part(&mut pass, slot, late, cutout);
                }
            }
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
        #[cfg(feature = "hdr")]
        if hdr_on && self.screen.set_hdr_scratch(&self.device, true) {
            self.rebuild_bind_groups();
        }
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

    /// Whether the active rendering method runs 2.5D tiled LDS light culling for opaque geometry.
    pub fn uses_25d_tiled_lights(&self) -> bool {
        #[cfg(feature = "render-deferred-tiled")]
        if self.render_method == crate::RenderMethod::DeferredTiled {
            return true;
        }
        #[cfg(feature = "render-hybrid")]
        if self.render_method == crate::RenderMethod::Hybrid {
            return self.hybrid_uses_25d_tiled_lights();
        }
        false
    }

    /// Whether the active rendering method replaces the 3D clustered light grid (e.g. 2.5D tiled LDS)
    /// and no opaque-stage downstream 3D light-grid consumer is active in this frame.
    pub fn skips_clustered_light_grid(&self) -> bool {
        #[cfg(feature = "volumetric-fog")]
        let vol = (self.volume_compute_mask(self.active_stages)
            & (crate::STAGE_FROXEL_FOG | crate::STAGE_GOD_RAYS))
            != 0;
        #[cfg(not(feature = "volumetric-fog"))]
        let vol = false;
        #[cfg(feature = "baked-light")]
        let baked = self.baked.get().and_then(|b| b.resolve()).is_some();
        #[cfg(not(feature = "baked-light"))]
        let baked = false;
        #[cfg(feature = "surface-shader")]
        let surface = self.surface.is_some();
        #[cfg(not(feature = "surface-shader"))]
        let surface = false;
        self.uses_25d_tiled_lights()
            && (self.active_stages & crate::STAGE_HDR) != 0
            && !(vol || baked || surface)
    }

    /// Populate the 3D clustered light grid on demand (with GPU timing) for late HDR passes
    /// such as transparents when the opaque pass skipped it via 2.5D tiled LDS culling.
    #[cfg(feature = "clustered-lights")]
    pub fn ensure_light_grid(&mut self, encoder: &mut w::CommandEncoder) {
        if !self.skips_clustered_light_grid() || self.light_grid_encoded.get() {
            return;
        }
        self.encode_light_grid(encoder);
        self.light_grid_encoded.set(true);
    }

    /// Populate the 3D clustered light grid on demand from an immutable reference (for `effects`
    /// passes such as water, decals, crawlers, and liquid) when 2.5D tiling skipped it.
    #[cfg(feature = "clustered-lights")]
    pub fn ensure_light_grid_untimed(&self, encoder: &mut w::CommandEncoder) {
        if !self.skips_clustered_light_grid() || self.light_grid_encoded.get() {
            return;
        }
        if (self.active_stages & crate::STAGE_CLUSTERED_LIGHTS) == 0
            || self.active_local_lights == 0
        {
            return;
        }
        let [gx, gy, gz] = self.active_grid_dims;
        if gx == 0 || gy == 0 || gz == 0 {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("vela-lighting light grid (late)"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &self.grid_bg, &[]);
        pass.set_pipeline(&self.grid_reset_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.grid_inject_pipeline);
        pass.dispatch_workgroups(gx, gy, 1);
        self.light_grid_encoded.set(true);
    }

    #[cfg(feature = "hdr")]
    pub fn encode_prepass_method_gpu_cull(
        &mut self,
        encoder: &mut w::CommandEncoder,
        stream: &MeshStreamRef<'_>,
        flags: FrameCullFlags,
        late: bool,
    ) {
        match self.render_method {
            #[cfg(feature = "render-sw-raster")]
            crate::RenderMethod::HybridRaster => {
                self.encode_sw_raster_prepass(encoder, stream, flags, late);
            }
            #[cfg(feature = "render-visibility-true")]
            crate::RenderMethod::TrueVisibility => {
                self.encode_true_vis_prepass(encoder, stream, flags, late);
            }
            #[cfg(feature = "render-hybrid")]
            crate::RenderMethod::Hybrid => {
                self.encode_hybrid_prepass(encoder, stream, flags, late);
            }
            _ => self.encode_prepass_gpu_cull(encoder, stream, flags, late),
        }
    }

    #[cfg(feature = "hdr")]
    pub fn encode_hdr_resolve_dispatch(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
        stream: &MeshStreamRef<'_>,
        clear: Vec3,
    ) {
        match self.render_method {
            #[cfg(feature = "render-deferred-tiled")]
            crate::RenderMethod::DeferredTiled => {
                self.encode_deferred_tiled_into(encoder, target, stream, clear);
            }
            #[cfg(feature = "render-vis-compute")]
            crate::RenderMethod::VisTileCompute => {
                self.encode_vis_compute_into(encoder, target, stream, clear);
            }
            #[cfg(feature = "render-vrs-coarse")]
            crate::RenderMethod::CoarseVrs => {
                self.encode_vrs_coarse_into(encoder, target, stream, clear);
            }
            #[cfg(feature = "render-hybrid")]
            crate::RenderMethod::Hybrid => {
                self.encode_hybrid_resolve_into(encoder, target, stream, clear);
            }
            _ => self.encode_vis_resolve_into(encoder, target, stream, clear),
        }
    }

    /// Whether the active rendering method performs its own cluster compaction during prepass
    /// (allowing `encode_main_gpu_cull_into` to skip redundant `encode_cluster_*_compact`).
    pub fn method_replaces_cluster_compact(
        &self,
        stream: &MeshStreamRef<'_>,
        flags: FrameCullFlags,
        late: bool,
    ) -> bool {
        #[cfg(not(feature = "render-sw-raster"))]
        let _ = (stream, flags, late);
        match self.render_method {
            #[cfg(feature = "render-sw-raster")]
            crate::RenderMethod::HybridRaster => self.sw_raster_will_run(
                stream,
                flags,
                late,
                self.render_config.sw_raster.max_cluster_pixels,
            ),
            #[cfg(feature = "render-hybrid")]
            crate::RenderMethod::Hybrid => {
                self.hybrid_should_use_sw_raster(flags)
                    && self.sw_raster_will_run(
                        stream,
                        flags,
                        late,
                        self.render_config.hybrid.sw_cluster_px,
                    )
            }
            _ => false,
        }
    }
}
