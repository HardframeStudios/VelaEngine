use super::*;

impl VolumetricGpuState {
    pub fn froxel_lut_view(&self) -> &w::TextureView {
        #[cfg(feature = "external-froxels")]
        if let Some(view) = &self.external_froxels {
            return view;
        }
        self.integrated_view.as_ref().unwrap_or(&self.dummy_3d_view)
    }

    pub fn god_rays_view(&self) -> &w::TextureView {
        self.god_rays_view.as_ref().unwrap_or(&self.dummy_2d_view)
    }

    pub fn half_depth_view(&self) -> &w::TextureView {
        self.vol_pyramid
            .levels
            .first()
            .unwrap_or(&self.dummy_r32_view)
    }
}

impl LitRenderer {
    /// Supply a complete RGBA16F 3D volume (premultiplied scatter RGB, transmission A)
    /// at the far edges of `settings.froxel_fog` slices. Set before `upload_frame`.
    /// Keep the composite and far handoff, but skip GPU scatter and integration.
    #[cfg(feature = "external-froxels")]
    pub fn set_external_froxels(&mut self, view: Option<w::TextureView>) {
        self.volumetric.external_camera = None;
        if self.volumetric.external_froxels != view {
            self.volumetric.external_froxels = view;
            self.volumetric.external_dirty = true;
            self.volumetric.history_valid = false;
        }
    }

    /// Sample a volume produced asynchronously from `camera`. Updating only
    /// the pose does not rebuild bind groups or allocate another texture.
    #[cfg(feature = "external-froxels")]
    pub fn set_external_froxels_from(
        &mut self,
        view: w::TextureView,
        camera: crate::CameraSliceInput,
    ) {
        self.set_external_froxels(Some(view));
        self.volumetric.external_camera = Some(camera);
    }

    pub fn volume_compute_mask(&self, stages: u32) -> u32 {
        #[cfg(feature = "external-froxels")]
        if self.volumetric.external_froxels.is_some() {
            return stages & !crate::STAGE_FROXEL_FOG;
        }
        stages
    }

    pub fn froxel_dimensions(&self, inputs: &FrameInputs<'_>) -> [u32; 4] {
        let grid = inputs.settings.froxel_fog;
        #[cfg(feature = "external-froxels")]
        if let Some(view) = &self.volumetric.external_froxels {
            let size = view.texture().size();
            return [
                size.width,
                size.height,
                size.depth_or_array_layers,
                grid.tile_pixel_shift,
            ];
        }
        grid.grid_dims(inputs.width, inputs.height)
    }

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
            froxel_lut: self.volumetric.froxel_lut_view(),
            god_rays_view: self.volumetric.god_rays_view(),
            half_depth_view: self
                .occlusion
                .as_ref()
                .and_then(|o| o.pyramid.levels.first())
                .unwrap_or_else(|| self.volumetric.half_depth_view()),
        }
    }

    pub fn rebuild_bind_groups(&mut self) {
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
        #[cfg(any(
            feature = "render-deferred-tiled",
            feature = "render-vis-compute",
            feature = "render-vrs-coarse"
        ))]
        {
            let mut inputs = self.lit_bind_inputs();
            inputs.layout = &self.lit_compute_bgl;
            self.lit_compute_bg = build_lit_bg(inputs);
        }
        #[cfg(feature = "hdr-transparency")]
        {
            self.blend_lit_bg = None;
        }

        #[cfg(feature = "hdr")]
        {
            #[cfg(feature = "mip-blur")]
            if self.bound_hdr_generation != self.screen.hdr_generation {
                if self.screen.hdr_blur_view.is_none() {
                    self.vis_resolve.mips = None;
                } else if let Some(mips) = &mut self.vis_resolve.mips {
                    mips.rebind(&self.device, &self.screen);
                } else {
                    self.vis_resolve.mips = Some(crate::gpu_mip_blur::MipPass::new(
                        &self.device,
                        &self.screen,
                        self.vis_resolve.mip_pipelines.clone(),
                    ));
                }
            }
            self.bound_hdr_generation = self.screen.hdr_generation;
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
    /// Ensure a full-size, single-level HDR target and return its generation.
    #[cfg(feature = "hdr")]
    pub fn prepare_hdr(&mut self, width: u32, height: u32) -> u64 {
        let (w, h) = (width.max(1), height.max(1));
        if self.screen.width != w || self.screen.height != h {
            #[cfg(feature = "gtao")]
            let ds = self.gtao_downsample;
            #[cfg(not(feature = "gtao"))]
            let ds = 2u32;
            self.screen = ScreenTargets::new(&self.device, w, h, ds);
        }
        self.screen.set_hdr_scratch(&self.device, true);
        if self.bound_hdr_generation != self.screen.hdr_generation {
            self.rebuild_bind_groups();
        }
        self.screen.hdr_generation
    }

    pub fn ensure_targets(&mut self, inputs: &FrameInputs<'_>) {
        let mut dirty = false;
        let w = inputs.width.max(1);
        let h = inputs.height.max(1);

        #[cfg(feature = "gtao")]
        let ds = inputs.settings.gtao.downsample_factor.clamp(1, 2);
        #[cfg(not(feature = "gtao"))]
        let ds = 2u32;

        #[cfg(feature = "gtao")]
        let ds_changed = self.gtao_downsample != ds
            || self.gtao_spatial_filter != inputs.settings.gtao.spatial_filter;
        #[cfg(not(feature = "gtao"))]
        let ds_changed = false;

        if self.screen.width != w || self.screen.height != h || ds_changed {
            self.screen = ScreenTargets::new(&self.device, w, h, ds);
            #[cfg(feature = "gtao")]
            {
                self.gtao_downsample = ds;
                self.gtao_spatial_filter = inputs.settings.gtao.spatial_filter;
            }
            dirty = true;
        }

        #[cfg(feature = "hdr")]
        {
            let settings = &inputs.settings;
            let hdr_on = settings.hdr.enabled
                && settings.stage_enabled(crate::STAGE_HDR)
                && settings.render_method.uses_hdr_pipeline();
            #[cfg(feature = "clustered-lights")]
            let local_lights = inputs.local_lights.len() as u32;
            #[cfg(not(feature = "clustered-lights"))]
            let local_lights = 0u32;
            #[cfg(feature = "render-hybrid")]
            let method_hdr = if settings.render_method == crate::RenderMethod::Hybrid {
                crate::gpu_hybrid::hybrid_uses_compute_resolve(
                    settings,
                    w,
                    h,
                    local_lights,
                    self.discrete_gpu,
                )
            } else {
                settings.render_method.needs_hdr_scratch()
            };
            #[cfg(not(feature = "render-hybrid"))]
            let method_hdr = {
                let _ = local_lights;
                settings.render_method.needs_hdr_scratch()
            };
            let hdr_scratch = hdr_on
                && (settings.hdr.linear_output
                    || method_hdr
                    || (settings.hdr.edge_aa && settings.debug_view == crate::DebugView::Lit));
            #[cfg(feature = "mip-blur")]
            let mip_levels = crate::gpu_mip_blur::required_mip_levels(hdr_on, settings, w, h);
            #[cfg(not(feature = "mip-blur"))]
            let mip_levels = 0u32;
            if mip_levels == 0 {
                dirty |= self.screen.set_hdr_scratch(&self.device, hdr_scratch);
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
                if mip_levels > 0 {
                    dirty |= self.screen.set_mip_scratch_levels(&self.device, mip_levels);
                }
            }
        }

        #[cfg(feature = "csm")]
        {
            let target_shadow = if inputs.settings.stage_enabled(crate::STAGE_CSM) {
                inputs.settings.csm.shadow_size.max(1)
            } else {
                1
            };
            if self.shadow_targets.size != target_shadow {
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
                self.cell_headers = storage_buffer(
                    &self.device,
                    "vela-lighting cell headers",
                    (self.cell_capacity as u64) * 8,
                );
                dirty = true;
            }
            let max_entries = ((storage_limit / 4) as u32).max(1);
            self.grid_demand.poll();
            let grid = &inputs.settings.light_grid;
            let need_entries = self
                .grid_demand
                .wanted(grid.max_culled_entries, grid.max_grown_entries)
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
        }

        #[cfg(feature = "external-froxels")]
        {
            dirty |= std::mem::take(&mut self.volumetric.external_dirty);
        }
        let vol_mask = self
            .volume_compute_mask(inputs.settings.stages & LightingSettings::compiled_stage_mask());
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
        if self
            .volumetric
            .ensure_resources(&self.device, inputs, vol_mask, shared_pyr)
        {
            dirty = true;
        }

        // Swapping in an already sized screen changes bindings, not allocation telemetry.
        let reallocated = dirty;
        #[cfg(feature = "hdr")]
        let dirty = dirty || self.bound_hdr_generation != self.screen.hdr_generation;
        if dirty {
            self.rebuild_bind_groups();
        }
        if let Some(timers) = &mut self.timers {
            timers.set_frame_meta([w, h], reallocated);
        }
    }
}
