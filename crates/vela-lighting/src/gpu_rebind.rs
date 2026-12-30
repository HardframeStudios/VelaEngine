use super::*;

impl LitRenderer {
    /// Bind a custom 2D texture array of spotlight cookie/gobo projection maps
    /// (indexed by 0-based `SpotLight::cookie_map`). Pass `None` to restore the white fallback.
    #[cfg(feature = "spot-cookies")]
    pub fn set_spot_cookies(&mut self, view: Option<w::TextureView>) {
        self.spot_cookies = view;
        self.rebuild_bind_groups();
    }

    /// Ambient occlusion and contact shadows of the opaque surfaces on the screen.
    pub fn screen_occlusion_views(&self) -> [&w::TextureView; 2] {
        #[cfg(feature = "gtao")]
        let gtao_v = if self.gtao_spatial_filter {
            &self.screen.gtao_filtered_view
        } else {
            &self.screen.gtao_raw_view
        };
        #[cfg(not(feature = "gtao"))]
        let gtao_v = &self.fallback.gtao_view;

        #[cfg(feature = "contact-shadows")]
        let contact_v = &self.screen.contact_view;
        #[cfg(not(feature = "contact-shadows"))]
        let contact_v = &self.fallback.white_view;
        [gtao_v, contact_v]
    }

    /// What group 0 of every lit pass binds now.
    pub fn lit_bind_inputs(&self) -> LitBindInputs<'_> {
        let [gtao_v, contact_v] = self.screen_occlusion_views();
        #[cfg(feature = "clustered-lights")]
        let (lb, hb, ib) = (&self.lights_buffer, &self.cell_headers, &self.cell_indices);
        #[cfg(not(feature = "clustered-lights"))]
        let (lb, hb, ib) = (
            &self.fallback.dummy_lights,
            &self.fallback.dummy_headers,
            &self.fallback.dummy_indices,
        );

        LitBindInputs {
            device: &self.device,
            layout: &self.lit_bgl,
            uniform: &self.lit_uniform,
            shadow_array: &self.shadow_targets.array_view,
            shadow_sampler: &self.shadow_sampler,
            gtao_view: gtao_v,
            contact_view: contact_v,
            #[cfg(feature = "ibl")]
            environment: &self.environment,
            #[cfg(feature = "local-shadows")]
            local_shadows: &self.local_shadows,
            #[cfg(feature = "spot-cookies")]
            spot_cookies: self
                .spot_cookies
                .as_ref()
                .unwrap_or(&self.fallback.white_array_view),
            linear_sampler: &self.linear_sampler,
            lights: lb,
            headers: hb,
            indices: ib,
            fog_uniform: &self.volumetric.fog_ubo,
            lfv_instances: &self.volumetric.lfv_instances,
            lfv_tiles: &self.volumetric.lfv_tiles,
            froxel_lut: self.volumetric.froxel_lut_view(&self.screen.fog),
            god_rays_view: self.volumetric.god_rays_view(&self.screen.fog),
            half_depth_view: self.half_depth_view(),
        }
    }

    /// The first level of the pyramid of the screen, for fog.
    pub fn half_depth_view(&self) -> &w::TextureView {
        let levels = self.screen.pyramid.as_ref().map(|p| &p.levels);
        levels
            .and_then(|levels| levels.first())
            .unwrap_or(&self.volumetric.dummy_r32_view)
    }

    /// See [`ScreenTargets::depth_pyramid`].
    pub fn depth_pyramid(&mut self) -> &mut DepthPyramid {
        self.screen
            .depth_pyramid(&self.device, &self.pyramid_pipeline)
    }

    /// Screen targets of another size in place of these. [`Self::rebuild_bind_groups`] is next.
    pub fn renew_screen(&mut self, width: u32, height: u32, gtao_downsample: u32) {
        let mut screen = ScreenTargets::new(&self.device, width, height, gtao_downsample);
        screen.retired = self.retired.clone();
        // The grid of froxels often stays the same at a slightly different size.
        screen.fog = std::mem::take(&mut self.screen.fog);
        if let Some(pyramid) = self.screen.pyramid.take() {
            // The groups made next bind it, so it needs its new levels now.
            let resized = pyramid.source != [screen.width, screen.height];
            if resized && self.occlusion.is_none() {
                screen.fog.forget_history();
            }
            screen.pyramid = Some(pyramid);
            screen.depth_pyramid(&self.device, &self.pyramid_pipeline);
        }
        self.screen.retire();
        self.screen = screen;
        // The next transparent surface makes it again. Until then it would keep the old screen.
        #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
        {
            self.blend_ssr_bg = None;
        }
    }

    /// Bind the screen and the shared buffers again. A frame does it by itself when one of them
    /// was replaced, also when the program put other targets into [`Self::screen`].
    pub fn rebuild_bind_groups(&mut self) {
        self.bound_screen = self.screen.generation;
        #[cfg(feature = "gtao")]
        {
            self.gtao_bg = build_ao_bg(
                &self.device,
                &self.gtao_bgl,
                &self.gtao_uniform,
                &self.screen.depth_view,
                &self.screen.vis_view,
                &self.screen.gtao_raw_view,
                None,
            );
            self.gtao_filter_bg = build_ao_bg(
                &self.device,
                &self.gtao_filter_bgl,
                &self.gtao_uniform,
                &self.screen.depth_view,
                &self.screen.vis_view,
                &self.screen.gtao_filtered_view,
                Some(&self.screen.gtao_raw_view),
            );
        }
        #[cfg(feature = "contact-shadows")]
        {
            self.contact_bg = build_ao_bg(
                &self.device,
                &self.contact_bgl,
                &self.contact_uniform,
                &self.screen.depth_view,
                &self.screen.vis_view,
                &self.screen.contact_view,
                None,
            );
        }
        #[cfg(feature = "clustered-lights")]
        {
            self.grid_bg = build_grid_bg(
                &self.device,
                &self.grid_bgl,
                &self.grid_uniform,
                &self.lights_buffer,
                &self.cell_headers,
                &self.cell_indices,
                &self.grid_allocator,
            );
        }

        self.lit_bg = build_lit_bg(self.lit_bind_inputs());
        #[cfg(feature = "hdr-transparency")]
        {
            self.blend_lit_bg = None;
        }

        #[cfg(feature = "hdr")]
        {
            // A screen that is new here gets its mips from its first frame.
            #[cfg(feature = "mip-blur")]
            if let Some(mips) = &mut self.vis_resolve.mips
                && self.screen.hdr_texture.mip_level_count() >= 3
            {
                mips.rebind(&self.device, &self.screen);
            }
            let [gtao_v, contact_v] = self.screen_occlusion_views();
            #[cfg(feature = "mip-blur")]
            let view = if self.vis_resolve.mips.is_some() {
                &self.screen.hdr_pyramid_view
            } else {
                &self.screen.hdr_view
            };
            #[cfg(not(feature = "mip-blur"))]
            let view = &self.screen.hdr_view;
            self.resolve_bg = build_resolve_bg(
                &self.device,
                &self.resolve_bgl,
                &self.resolve_uniform,
                view,
                gtao_v,
                contact_v,
                &self.linear_sampler,
            );
            self.vis_resolve.rebuild_bg(&self.device, &self.screen);
        }
        self.rebuild_volumetric_bind_groups();
    }
}

impl LitRenderer {
    /// Make the bind groups of transparent surfaces that a change of the frame took away, and
    /// return group 0 for them. It has no occlusion of the opaque surfaces: a transparent one
    /// does not read it, and with it the pass samples more textures than WebGPU guarantees.
    #[cfg(feature = "hdr-transparency")]
    pub fn prepare_blend(&mut self) -> &w::BindGroup {
        #[cfg(feature = "baked-light")]
        self.prepare_baked_blend();
        let made = self.blend_lit_bg.take().unwrap_or_else(|| {
            let mut entries = Vec::with_capacity(24);
            // `gtao_tex` and `contact_tex`.
            let bound = |entry: &w::BindGroupEntry<'_>| !matches!(entry.binding, 3 | 4);
            entries.extend(lit_entries(&self.lit_bind_inputs()).filter(bound));
            self.device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela-lighting blend lit bg"),
                layout: &self.blend_lit_bgl,
                entries: &entries,
            })
        });
        self.blend_lit_bg.insert(made)
    }

    /// Snapshot `screen.hdr_texture` (when `copy_hdr` is true) and return the cached Group 2
    /// SSR bind group for `blend_pipeline` (`AlphaMode::Blend`).
    #[cfg(all(feature = "hdr-transparency", feature = "ssr"))]
    pub fn prepare_blend_ssr(
        &mut self,
        encoder: &mut w::CommandEncoder,
        copy_hdr: bool,
    ) -> &w::BindGroup {
        let snap_gen = if copy_hdr {
            self.screen.snapshot_hdr(&self.device, encoder)
        } else {
            0
        };
        let key = (self.screen.generation, snap_gen);
        if self.blend_ssr_bg.is_none() || self.blend_ssr_key != key {
            let hdr_view = if copy_hdr {
                self.screen
                    .hdr_snapshot
                    .as_ref()
                    .map_or(&self.fallback.white_view, |(_, v)| v)
            } else {
                &self.fallback.white_view
            };
            self.blend_ssr_bg = Some(self.device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela-lighting blend ssr bg"),
                layout: &self.blend_ssr_bgl,
                entries: &[
                    w::BindGroupEntry {
                        binding: 10,
                        resource: w::BindingResource::TextureView(&self.screen.vis_view),
                    },
                    w::BindGroupEntry {
                        binding: 11,
                        resource: w::BindingResource::TextureView(&self.screen.depth_view),
                    },
                    w::BindGroupEntry {
                        binding: 13,
                        resource: w::BindingResource::TextureView(hdr_view),
                    },
                ],
            }));
            self.blend_ssr_key = key;
        }
        // SAFETY / invariant: `self.blend_ssr_bg` was just populated above when `None`.
        match self.blend_ssr_bg.as_ref() {
            Some(bg) => bg,
            None => &self.lit_bg,
        }
    }
}

impl LitRenderer {
    /// Destroy buffers and textures that others replace, after the next frame. In a browser
    /// they would take memory until the garbage collector runs. For a caller that takes a hold
    /// of [`Self::retired`] for every encoder it records into, as `LightingPipeline` does.
    pub fn free_replaced(&mut self) {
        if !self.retired.is_on() {
            self.retired = Retired::on();
        }
        let retired = &self.retired;
        self.screen.retired = retired.clone();
        self.volumetric.retired = retired.clone();
        #[cfg(feature = "local-shadows")]
        {
            self.local_shadows.retired = retired.clone();
        }
        let culler = &mut self.culler;
        culler.whole_insts.retired = retired.clone();
        culler.main_clusters.retired = retired.clone();
        #[cfg(feature = "csm")]
        for slot in (culler.shadow_static_clusters.iter_mut())
            .chain(&mut culler.shadow_movable_clusters)
            .chain(&mut culler.shadow_combined_clusters)
        {
            slot.retired = retired.clone();
        }
    }

    pub fn ensure_targets(&mut self, inputs: &FrameInputs<'_>) {
        let mut dirty = false;
        #[cfg(feature = "gtao")]
        let mut rebind = false;
        #[cfg(not(feature = "gtao"))]
        let rebind = false;
        let w = inputs.width.max(1);
        let h = inputs.height.max(1);

        #[cfg(feature = "gtao")]
        let ds = inputs.settings.gtao.downsample_factor.clamp(1, 2);
        #[cfg(not(feature = "gtao"))]
        let ds = 2u32;

        if self.screen.width != w || self.screen.height != h {
            self.screen = ScreenTargets::new(&self.device, w, h, ds);
            #[cfg(feature = "gtao")]
            {
                self.gtao_downsample = ds;
                self.gtao_spatial_filter = inputs.settings.gtao.spatial_filter;
            }
            dirty = true;
        } else {
            #[cfg(feature = "gtao")]
            {
                if self.gtao_downsample != ds {
                    dirty |= self.screen.set_gtao_downsample(&self.device, ds);
                    self.gtao_downsample = ds;
                }
                if self.gtao_spatial_filter != inputs.settings.gtao.spatial_filter {
                    self.gtao_spatial_filter = inputs.settings.gtao.spatial_filter;
                    rebind = true;
                }
            }
        }

        #[cfg(feature = "hdr")]
        let hdr_on = inputs.settings.hdr.enabled && inputs.settings.stage_enabled(crate::STAGE_HDR);
        #[cfg(not(feature = "hdr"))]
        let hdr_on = false;

        #[cfg(feature = "hdr")]
        {
            let settings = &inputs.settings;
            #[cfg(feature = "gtao")]
            {
                let gtao_active =
                    hdr_on && settings.gtao.enabled && settings.stage_enabled(crate::STAGE_GTAO);
                let keep_gtao = if gtao_active {
                    self.gtao_idle_frames = 0;
                    true
                } else if self.screen.gtao_filtered_texture.width() > 1
                    || self.screen.gtao_filtered_texture.height() > 1
                {
                    self.gtao_idle_frames = self.gtao_idle_frames.saturating_add(1);
                    self.gtao_idle_frames <= self.idle_keep_frames
                } else {
                    false
                };
                dirty |= self.screen.set_gtao(&self.device, keep_gtao, ds);
            }
            #[cfg(feature = "contact-shadows")]
            {
                let sun_active = inputs.sun.radiance.max_element() > 1e-6;
                let contact_active = hdr_on
                    && settings.contact.enabled
                    && settings.stage_enabled(crate::STAGE_CONTACT_SHADOWS)
                    && (sun_active || settings.debug_view == crate::DebugView::ContactShadows);
                let keep_contact = if contact_active {
                    self.contact_idle_frames = 0;
                    true
                } else if self.screen.contact_texture.width() > 1
                    || self.screen.contact_texture.height() > 1
                {
                    self.contact_idle_frames = self.contact_idle_frames.saturating_add(1);
                    self.contact_idle_frames <= self.idle_keep_frames
                } else {
                    false
                };
                dirty |= self.screen.set_contact(&self.device, keep_contact);
            }
            let hdr_scratch = hdr_on
                && (settings.hdr.linear_output
                    || (settings.hdr.edge_aa && settings.debug_view == crate::DebugView::Lit));
            #[cfg(feature = "mip-blur")]
            let mip_levels = crate::gpu_mip_blur::required_mip_levels(hdr_on, settings, w, h);
            #[cfg(not(feature = "mip-blur"))]
            let mip_levels = 0u32;
            if mip_levels == 0 {
                dirty |= self.screen.set_hdr_scratch(&self.device, hdr_scratch);
                #[cfg(feature = "mip-blur")]
                {
                    self.vis_resolve.mips = None;
                }
            }
            #[cfg(feature = "mip-blur")]
            {
                self.vis_resolve.linear_mips =
                    settings.hdr.linear_output && settings.hdr.mip_blur.is_none();
                self.vis_resolve.manual_mips = settings.hdr.linear_output
                    && settings.hdr.mip_blur.is_none()
                    && settings.hdr.blur_mips == Some(crate::HdrBlurMips::Manual);
                self.vis_resolve.defer_mips = settings.hdr.linear_output
                    && settings.hdr.mip_blur.is_none()
                    && match settings.hdr.blur_mips {
                        Some(crate::HdrBlurMips::AfterEffects) => true,
                        Some(_) => false,
                        None => settings.hdr.hdr_blur_mips_after_effects,
                    };
                if mip_levels > 0
                    && (self.screen.set_mip_scratch_levels(&self.device, mip_levels)
                        || self.vis_resolve.mips.is_none())
                {
                    use crate::gpu_mip_blur::MipPass;
                    if self.vis_resolve.mips.is_none() {
                        self.vis_resolve.mips = Some(MipPass::new(
                            &self.device,
                            &self.screen,
                            self.vis_resolve.mip_pipelines.clone(),
                        ));
                    }
                    dirty = true;
                }
            }
        }

        #[cfg(feature = "csm")]
        {
            let csm = &inputs.settings.csm;
            let target_shadow = if inputs.draws_sun_shadows() {
                self.sunless_frames = 0;
                csm.shadow_size.max(1)
            } else {
                self.sunless_frames = self.sunless_frames.saturating_add(1);
                let keep = inputs.settings.stage_enabled(crate::STAGE_CSM)
                    && self.sunless_frames <= csm.keep_frames;
                if keep { self.shadow_targets.size } else { 1 }
            };
            if self.shadow_targets.size != target_shadow {
                self.retired.retire_after_next(&self.shadow_targets.texture);
                self.shadow_targets = ShadowTargets::new(&self.device, target_shadow);
                dirty = true;
            }
        }

        #[cfg(feature = "clustered-lights")]
        {
            let limits = self.device.limits();
            let storage_limit = limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size);
            let max_lights = ((storage_limit / size_of::<GpuLocalLight>() as u64) as u32).max(1);
            let need_lights = (inputs.local_lights.len() as u32).clamp(1, max_lights);
            if need_lights > self.lights_capacity {
                self.lights_capacity = need_lights
                    .checked_next_power_of_two()
                    .unwrap_or(max_lights)
                    .min(max_lights);
                self.retired.retire_after_next(&self.lights_buffer);
                self.lights_buffer = storage_buffer(
                    &self.device,
                    "vela-lighting local lights",
                    (self.lights_capacity as u64) * size_of::<GpuLocalLight>() as u64,
                );
                self.uploaded_lights.clear();
                dirty = true;
            }
            let max_cells = ((storage_limit / 8) as u32).max(1);
            let need_cells = inputs
                .settings
                .light_grid
                .total_cells(w, h)
                .clamp(1, max_cells);
            if need_cells > self.cell_capacity {
                self.cell_capacity = need_cells
                    .checked_next_power_of_two()
                    .unwrap_or(max_cells)
                    .min(max_cells);
                self.retired.retire_after_next(&self.cell_headers);
                self.cell_headers = storage_buffer(
                    &self.device,
                    "vela-lighting cell headers",
                    (self.cell_capacity as u64) * 8,
                );
                dirty = true;
            }
            let lights_active = inputs.settings.stage_enabled(crate::STAGE_CLUSTERED_LIGHTS)
                && inputs.settings.light_grid.enabled
                && !inputs.local_lights.is_empty();
            if lights_active {
                self.lights_idle_frames = 0;
                let max_entries = ((storage_limit / 4) as u32).max(1);
                let need_entries = inputs
                    .settings
                    .light_grid
                    .max_culled_entries
                    .clamp(1024.min(max_entries), max_entries);
                if need_entries > self.indices_capacity {
                    self.indices_capacity = need_entries
                        .checked_next_power_of_two()
                        .unwrap_or(max_entries)
                        .min(max_entries);
                    self.cell_indices = storage_buffer(
                        &self.device,
                        "vela-lighting cell indices",
                        (self.indices_capacity as u64) * 4,
                    );
                    dirty = true;
                }
            } else if self.indices_capacity > 1 {
                self.lights_idle_frames = self.lights_idle_frames.saturating_add(1);
                if self.lights_idle_frames > self.idle_keep_frames {
                    self.indices_capacity = 1;
                    self.cell_indices =
                        storage_buffer(&self.device, "vela-lighting cell indices", 4);
                    dirty = true;
                }
            }
        }

        let vol_mask = if hdr_on {
            inputs.settings.stages & LightingSettings::compiled_stage_mask()
        } else {
            0
        };
        let shared_pyr = self.occlusion.is_some();
        if let Some(occ) = &mut self.occlusion {
            let ext = [w, h];
            let fog = (vol_mask & (crate::STAGE_GOD_RAYS | crate::STAGE_FROXEL_FOG)) != 0;
            // The groups made below bind a pyramid that is there, with fog or without.
            let made = occ.pyramid.texture.is_some();
            if (fog && !made) || (made && occ.pyramid.source != ext) {
                occ.pyramid.resize(&self.device, ext);
                dirty = true;
            }
        }
        self.volumetric.keep_frames = self.idle_keep_frames;
        if self
            .volumetric
            .ensure_resources(&self.device, inputs, vol_mask, &mut self.screen.fog)
        {
            dirty = true;
        }

        if dirty || rebind {
            self.rebuild_bind_groups();
        }
        if let Some(timers) = &mut self.timers {
            timers.set_frame_meta([w, h], dirty);
        }
    }
}
