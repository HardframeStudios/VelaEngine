use super::*;

impl LitRenderer {
    /// Bind a custom 2D texture array of spotlight cookie/gobo projection maps
    /// (indexed by 0-based `SpotLight::cookie_map`). Pass `None` to restore the white fallback.
    #[cfg(feature = "spot-cookies")]
    pub fn set_spot_cookies(&mut self, view: Option<w::TextureView>) {
        self.spot_cookies = view;
        self.rebuild_bind_groups();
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

        #[cfg(feature = "clustered-lights")]
        let (lb, hb, ib) = (&self.lights_buffer, &self.cell_headers, &self.cell_indices);
        #[cfg(not(feature = "clustered-lights"))]
        let (lb, hb, ib) = (
            &self.fallback.dummy_lights,
            &self.fallback.dummy_headers,
            &self.fallback.dummy_indices,
        );

        #[cfg(feature = "shadow-cache")]
        let static_arr = &self.shadow_targets.static_array_view;
        #[cfg(not(feature = "shadow-cache"))]
        let static_arr = &self.shadow_targets.active_array_view;

        self.lit_bg = build_lit_bg(LitBindInputs {
            device: &self.device,
            layout: &self.lit_bgl,
            uniform: &self.lit_uniform,
            shadow_array: &self.shadow_targets.active_array_view,
            static_shadow_array: static_arr,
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
        });

        #[cfg(feature = "hdr")]
        {
            let view = &self.screen.hdr_view;
            #[cfg(feature = "mip-blur")]
            let pyramid = self
                .vis_resolve
                .mips
                .as_ref()
                .map(|_| self.screen.hdr_texture.create_view(&Default::default()));
            #[cfg(feature = "mip-blur")]
            let view = pyramid.as_ref().unwrap_or(view);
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
