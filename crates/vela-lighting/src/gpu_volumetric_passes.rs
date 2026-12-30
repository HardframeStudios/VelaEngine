//! Volumetric bind-group assembly and compute pass encoding for [`LitRenderer`].

use crate::gpu::LitRenderer;
#[cfg(feature = "volumetric-fog")]
use crate::gpu_timers::{SLOT_FROXEL_FOG, SLOT_GOD_RAYS};
#[cfg(feature = "volumetric-fog")]
use crate::{STAGE_FROXEL_FOG, STAGE_GOD_RAYS};
use wgpu as w;

impl LitRenderer {
    /// Rebuild volumetric compute bind groups whenever screen targets, shadows, lights, or volumetric buffers change.
    pub fn rebuild_volumetric_bind_groups(&mut self) {
        #[cfg(feature = "clustered-lights")]
        let (lb, hb, ib) = (&self.lights_buffer, &self.cell_headers, &self.cell_indices);
        #[cfg(not(feature = "clustered-lights"))]
        let (lb, hb, ib) = (
            &self.fallback.dummy_lights,
            &self.fallback.dummy_headers,
            &self.fallback.dummy_indices,
        );

        let occ_half = self
            .occlusion
            .as_ref()
            .and_then(|o| o.pyramid.levels.first());
        let half_depth = occ_half.unwrap_or_else(|| self.volumetric.half_depth_view());
        if let Some(gr_out) = self.volumetric.god_rays_view.as_ref() {
            self.volumetric.god_rays_bg =
                Some(self.device.create_bind_group(&w::BindGroupDescriptor {
                    label: Some("vela-lighting god rays bg"),
                    layout: &self.volumetric.god_rays_bgl,
                    entries: &[
                        w::BindGroupEntry {
                            binding: 0,
                            resource: self.volumetric.god_ray_ubo.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 1,
                            resource: w::BindingResource::TextureView(
                                &self.shadow_targets.array_view,
                            ),
                        },
                        w::BindGroupEntry {
                            binding: 3,
                            resource: w::BindingResource::Sampler(&self.shadow_sampler),
                        },
                        w::BindGroupEntry {
                            binding: 4,
                            resource: w::BindingResource::TextureView(half_depth),
                        },
                        w::BindGroupEntry {
                            binding: 5,
                            resource: lb.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 6,
                            resource: hb.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 7,
                            resource: ib.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 8,
                            resource: w::BindingResource::TextureView(gr_out),
                        },
                        #[cfg(feature = "local-shadows")]
                        w::BindGroupEntry {
                            binding: 9,
                            resource: w::BindingResource::TextureView(
                                &self.local_shadows.array_view,
                            ),
                        },
                        #[cfg(feature = "local-shadows")]
                        w::BindGroupEntry {
                            binding: 10,
                            resource: self.local_shadows.uniform.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 13,
                            resource: self.volumetric.fog_ubo.as_entire_binding(),
                        },
                    ],
                }));
        }

        let hiz_full = self
            .occlusion
            .as_ref()
            .and_then(|o| o.pyramid.full_view.as_ref())
            .or(self.volumetric.vol_pyramid_full_view.as_ref())
            .unwrap_or(&self.volumetric.dummy_r32_view);
        if let (Some(current), Some(sv), Some(iv)) = (
            self.volumetric.scatter_current.as_ref(),
            self.volumetric.scatter_views.as_ref(),
            self.volumetric.integrated_view.as_ref(),
        ) {
            let scatter = {
                self.device.create_bind_group(&w::BindGroupDescriptor {
                    label: Some("vela-lighting froxel scatter bg"),
                    layout: &self.volumetric.froxel_scatter_bgl,
                    entries: &[
                        w::BindGroupEntry {
                            binding: 0,
                            resource: self.volumetric.froxel_ubo.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 1,
                            resource: w::BindingResource::TextureView(
                                &self.shadow_targets.array_view,
                            ),
                        },
                        w::BindGroupEntry {
                            binding: 3,
                            resource: w::BindingResource::Sampler(&self.shadow_sampler),
                        },
                        w::BindGroupEntry {
                            binding: 4,
                            resource: w::BindingResource::TextureView(hiz_full),
                        },
                        #[cfg(feature = "local-shadows")]
                        w::BindGroupEntry {
                            binding: 5,
                            resource: w::BindingResource::TextureView(
                                &self.local_shadows.array_view,
                            ),
                        },
                        #[cfg(feature = "local-shadows")]
                        w::BindGroupEntry {
                            binding: 6,
                            resource: self.local_shadows.uniform.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 7,
                            resource: lb.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 8,
                            resource: hb.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 9,
                            resource: ib.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 10,
                            resource: self.volumetric.lfv_instances.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 11,
                            resource: self.volumetric.lfv_tiles.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 12,
                            resource: w::BindingResource::TextureView(current),
                        },
                        w::BindGroupEntry {
                            binding: 13,
                            resource: self.volumetric.fog_ubo.as_entire_binding(),
                        },
                    ],
                })
            };
            let make_integ = |out_idx: usize| {
                self.device.create_bind_group(&w::BindGroupDescriptor {
                    label: Some("vela-lighting froxel integrate bg"),
                    layout: &self.volumetric.froxel_integrate_bgl,
                    entries: &[
                        w::BindGroupEntry {
                            binding: 0,
                            resource: self.volumetric.froxel_ubo.as_entire_binding(),
                        },
                        w::BindGroupEntry {
                            binding: 1,
                            resource: w::BindingResource::TextureView(current),
                        },
                        w::BindGroupEntry {
                            binding: 2,
                            resource: w::BindingResource::TextureView(iv),
                        },
                        w::BindGroupEntry {
                            binding: 3,
                            resource: w::BindingResource::TextureView(&sv[out_idx ^ 1]),
                        },
                        w::BindGroupEntry {
                            binding: 4,
                            resource: w::BindingResource::Sampler(&self.linear_sampler),
                        },
                        w::BindGroupEntry {
                            binding: 5,
                            resource: w::BindingResource::TextureView(&sv[out_idx]),
                        },
                    ],
                })
            };
            self.volumetric.froxel_scatter_bgs = Some([scatter.clone(), scatter]);
            self.volumetric.froxel_integrate_bgs = Some([make_integ(0), make_integ(1)]);
        }
    }

    /// Encode volumetric compute passes (`DepthPyramid` reduction, half-res God-Rays, and 3D Froxels).
    /// Zero-cost no-op when `STAGE_GOD_RAYS | STAGE_FROXEL_FOG` are disabled.
    #[cfg(feature = "volumetric-fog")]
    pub fn encode_volumetrics(&mut self, encoder: &mut w::CommandEncoder) {
        let vol_mask = self.active_stages & (STAGE_GOD_RAYS | STAGE_FROXEL_FOG);
        if vol_mask == 0 {
            return;
        }

        // Late visibility draws can change depth after occlusion. Reduce the
        // final depth only as far as the active volume passes sample it, in
        // the pass of its first reader: each dispatch is its own usage scope.
        let source = (
            &self.screen.depth_view,
            [self.screen.width.max(1), self.screen.height.max(1)],
            self.screen.generation,
        );
        let clip = self.frame_cam.clip;
        let froxels = (vol_mask & STAGE_FROXEL_FOG) != 0;
        let mut pyramid_levels = if froxels {
            self.volumetric.froxel_active_dims[3] as usize
        } else {
            1
        };

        if froxels {
            let ping = self.volumetric.ping & 1;
            let [nx, ny, nz, _] = self.volumetric.froxel_active_dims;
            let ts = self
                .timers
                .as_mut()
                .and_then(|t| t.compute_writes(SLOT_FROXEL_FOG));
            let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some("vela-lighting froxel fog"),
                timestamp_writes: ts,
            });
            let volumetric = &mut self.volumetric;
            let pyr = self
                .occlusion
                .as_mut()
                .map_or(&mut volumetric.vol_pyramid, |o| &mut o.pyramid);
            pyr.build_levels_in(
                &self.device,
                &mut pass,
                source,
                clip,
                std::mem::take(&mut pyramid_levels),
            );
            if let (Some(sbgs), Some(ibgs)) = (
                volumetric.froxel_scatter_bgs.as_ref(),
                volumetric.froxel_integrate_bgs.as_ref(),
            ) {
                pass.set_pipeline(&volumetric.froxel_scatter_pipeline);
                pass.set_bind_group(0, &sbgs[ping], &[]);
                pass.dispatch_workgroups(nx.div_ceil(4), ny.div_ceil(4), nz.div_ceil(4));
                pass.set_pipeline(&volumetric.froxel_integrate_pipeline);
                pass.set_bind_group(0, &ibgs[ping], &[]);
                pass.dispatch_workgroups(nx.div_ceil(8), ny.div_ceil(8), 1);
                volumetric.ping ^= 1;
                volumetric.history_valid = true;
            }
        }

        if (vol_mask & STAGE_GOD_RAYS) != 0 {
            let wx = self.volumetric.god_rays_size[0].div_ceil(8).max(1);
            let wy = self.volumetric.god_rays_size[1].div_ceil(8).max(1);
            let ts = self
                .timers
                .as_mut()
                .and_then(|t| t.compute_writes(SLOT_GOD_RAYS));
            let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some("vela-lighting god rays"),
                timestamp_writes: ts,
            });
            let volumetric = &mut self.volumetric;
            let pyr = self
                .occlusion
                .as_mut()
                .map_or(&mut volumetric.vol_pyramid, |o| &mut o.pyramid);
            pyr.build_levels_in(&self.device, &mut pass, source, clip, pyramid_levels);
            if let Some(bg) = volumetric.god_rays_bg.as_ref() {
                pass.set_pipeline(&volumetric.god_rays_pipeline);
                pass.set_bind_group(0, bg, &[]);
                pass.dispatch_workgroups(wx, wy, 1);
            }
        }
    }
}
