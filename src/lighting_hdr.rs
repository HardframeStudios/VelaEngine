//! Offscreen linear-HDR camera entry points and prepared HDR target handles.
use super::*;

/// Prepared scene-linear `Rgba16Float` target owned by a [`LightingPipeline`].
/// Cache downstream bind groups against `generation`, which increments whenever
/// the underlying HDR texture or view is recreated.
#[cfg(feature = "hdr")]
#[derive(Clone, Copy)]
pub struct HdrTarget<'a> {
    pub view: &'a w::TextureView,
    pub depth: &'a w::TextureView,
    pub extent: [u32; 2],
    pub generation: u64,
}

/// Records passes of the application into a frame. `pipe.renderer.screen` holds the light in
/// `hdr_view` and the reverse depth in `depth_view`; the list has the camera that rasterized them,
/// jitter included. The pipeline is mutable for `renderer.timers`, which times such a pass.
#[cfg(feature = "hdr")]
pub type PassHook<'a> =
    &'a mut (dyn FnMut(&mut LightingPipeline, &RenderList, &mut w::CommandEncoder) + 'a);

/// Records work that the frame depends on, such as poses.
#[cfg(feature = "hdr")]
pub type ComputeHook<'a> =
    &'a mut (dyn FnMut(&LightingPipeline, &mut w::CommandEncoder) -> Result<(), RenderError> + 'a);

/// Passes of the application in a frame, for [`LightingPipeline::render_captured_with_passes`].
///
/// The two in the light draw scene-linear colors, before exposure, tone mapping and post. A frame
/// without HDR or in a debug view has no light and leaves them out.
#[cfg(feature = "hdr")]
#[derive(Default)]
pub struct FramePasses<'a> {
    /// After the pool allocations, before the shadows: `GpuSkin` goes here.
    pub compute: Option<ComputeHook<'a>>,
    /// Opaque things, the sky and their fog are drawn; clouds, glass and blended things are not.
    /// Write depth to be hidden and refracted by them like an opaque thing.
    pub before_transparent: Option<PassHook<'a>>,
    /// The scene is complete in linear light.
    pub after_transparent: Option<PassHook<'a>>,
    /// The display colors are in the target.
    pub overlay: Option<&'a mut (dyn FnMut(&mut w::CommandEncoder) + 'a)>,
}

impl LightingPipeline {
    /// Construct an offscreen linear-HDR lighting pipeline sharing an existing
    /// [`SharedGpuScene`]. Eagerly allocates the full-size `Rgba16Float` HDR
    /// target so [`Self::hdr_target`] is immediately sampleable without a
    /// throwaway display attachment or first-frame placeholder.
    #[cfg(feature = "hdr")]
    pub fn hdr_with_gpu_scene(
        device: &w::Device,
        queue: &w::Queue,
        width: u32,
        height: u32,
        shadow_size: u32,
        scene_gpu: SharedGpuScene,
    ) -> Self {
        let mut pipe = Self::with_gpu_scene(
            device,
            queue,
            gpu_targets::HDR_FORMAT,
            width,
            height,
            shadow_size,
            scene_gpu,
        );
        pipe.settings.hdr.enabled = true;
        pipe.settings.hdr.linear_output = true;
        pipe.settings.stages |= STAGE_HDR;
        pipe.renderer.prepare_hdr(width, height);
        pipe
    }

    /// Read-only snapshot of active screen target views and both generation
    /// counters (`generation` and `hdr_generation`).
    pub fn screen_views(&self) -> vela_lighting::ScreenViews<'_> {
        self.renderer.screen.views()
    }

    /// Generate or refresh the HDR blur-mip pyramid (`ScreenViews::hdr_pyramid_view`)
    /// from the current linear-HDR target, usable mid-`effects` between custom passes.
    #[cfg(all(feature = "hdr", feature = "mip-blur"))]
    pub fn encode_hdr_blur_mips(&self, encoder: &mut w::CommandEncoder) {
        self.renderer.encode_hdr_blur_mips_untimed(encoder);
    }

    /// Draw a [`vela_lighting::CrawlerHdrPass`] inside an `effects` closure into `hdr_view` + `vis_view`.
    #[cfg(feature = "gpu-crawlers")]
    pub fn draw_crawlers_hdr(
        &self,
        pass: &vela_lighting::CrawlerHdrPass,
        encoder: &mut w::CommandEncoder,
        worm_count: u32,
    ) {
        pass.encode(
            encoder,
            &self.renderer.lit_bg,
            &self.renderer.screen,
            worm_count,
        );
    }

    /// Snapshot `hdr_texture` and draw a [`vela_lighting::HdrWaterPass`] inside an `effects` closure.
    #[cfg(feature = "hdr-water")]
    pub fn draw_water_hdr(
        &self,
        pass: &mut vela_lighting::HdrWaterPass,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        list: &RenderList,
        mut config: vela_lighting::HdrWaterConfig,
    ) {
        if config.cull_frustum {
            let [min, max] = config.basin_bounds();
            let planes = list.frustum_planes();
            if !crate::view::in_frustum(crate::geometry::Bounds::from_min_max(min, max), &planes) {
                return;
            }
        }
        config.near_far_ortho = [
            list.near,
            list.far,
            if list.parallel().is_some() { 1. } else { 0. },
        ];
        pass.encode(
            &self.renderer.device,
            queue,
            encoder,
            &self.renderer.lit_bg,
            &self.renderer.screen,
            config,
        );
    }

    /// Draw an opt-in [`vela_lighting::HdrDecalsPass`] (projected OBB decals) inside an `effects`
    /// closure into `hdr_view` against `depth_view` and `vis_view` with full Group 0 lighting.
    #[cfg(feature = "decals")]
    pub fn draw_decals_hdr(
        &self,
        pass: &mut vela_lighting::HdrDecalsPass,
        encoder: &mut w::CommandEncoder,
        decal_count: u32,
    ) {
        pass.encode(
            &self.renderer.device,
            encoder,
            &self.renderer.lit_bg,
            &self.renderer.screen,
            decal_count,
        );
    }

    /// Accumulate a [`crate::gpu::liquid::LiquidPass`] against the reverse-Z scene depth buffer
    /// and resolve it into `hdr_view` with full Group 0 indoor lighting via [`vela_lighting::HdrLiquidResolve`].
    #[cfg(feature = "hdr-liquid")]
    pub fn draw_liquid_hdr(
        &self,
        pass: &mut crate::gpu::liquid::LiquidPass,
        resolve: &mut vela_lighting::HdrLiquidResolve,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        list: &RenderList,
        config: vela_lighting::HdrLiquidConfig,
    ) {
        if pass.instances.is_empty() {
            return;
        }
        let size = self.renderer.screen.hdr_texture.size();
        pass.resize(&self.renderer.device, size);
        pass.accumulate(encoder, &self.renderer.screen.depth_view);
        let p = list.projection_matrix();
        resolve.encode(
            &self.renderer.device,
            queue,
            encoder,
            &self.renderer.lit_bg,
            &self.renderer.screen,
            vela_lighting::HdrLiquidInputs {
                front: &pass.front,
                column: &pass.column,
                layers_gen: pass.layers_gen,
                inv_view: list.view_matrix().inverse().into(),
                proj_xy: [p.x_axis.x, p.y_axis.y],
                spacing: pass.last_spacing,
                config,
            },
        );
    }

    /// Current linear-HDR output view, reverse-Z depth view, extent and generation.
    #[cfg(feature = "hdr")]
    pub fn hdr_target(&self) -> HdrTarget<'_> {
        let size = self.renderer.screen.hdr_texture.size();
        HdrTarget {
            view: &self.renderer.screen.hdr_view,
            depth: &self.renderer.screen.depth_view,
            extent: [size.width, size.height],
            generation: self.renderer.screen.hdr_generation,
        }
    }

    /// Ensure the offscreen linear-HDR target is allocated at `extent` right now
    /// and return its view and generation.
    #[cfg(feature = "hdr")]
    pub fn prepare_hdr_target(&mut self, extent: [u32; 2]) -> HdrTarget<'_> {
        self.renderer.prepare_hdr(extent[0], extent[1]);
        self.hdr_target()
    }

    /// Capture once, run streaming decisions, then submit with `render_captured`.
    pub fn capture_view(
        &mut self,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        target: &w::TextureView,
    ) -> Result<(), RenderError> {
        self.capture_extent(
            scene,
            camera,
            [target.texture().width(), target.texture().height()],
        )
    }

    /// Capture once for an explicit `[width, height]` without allocating a
    /// display target view, then submit with [`Self::render_captured_hdr`] or
    /// [`Self::render_captured`].
    pub fn capture_extent(
        &mut self,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        extent: [u32; 2],
    ) -> Result<(), RenderError> {
        self.list.gpu_clusters = self.supports_gpu_cull();
        self.list.cluster_group = if !self.list.gpu_clusters && self.renderer.occlusion.is_some() {
            crate::clusters::OCCLUSION_GROUP
        } else {
            0
        };
        self.list.fit_device(&self.renderer.device);
        #[cfg(feature = "advanced-lighting")]
        self.materials.fit_clusters(&mut self.list);
        self.list.capture(scene, camera, extent[0], extent[1])?;
        Ok(())
    }

    /// Capture a view for an explicit `[width, height]` using an explicit camera `world`
    /// transform without mutating `scene` or bumping `scene.graph.epoch`. Ideal for zero-latency
    /// bone-mounted PiP rifle scopes and secondary cameras without invalidating CSM / local
    /// shadow caches. Requires `scene` to already be clean (e.g. after `scene.update_world()`).
    pub fn capture_extent_at(
        &mut self,
        scene: &crate::scene::Scene,
        camera: crate::scene::Object,
        world: glam::Mat4,
        extent: [u32; 2],
    ) -> Result<(), RenderError> {
        self.list.gpu_clusters = self.supports_gpu_cull();
        self.list.cluster_group = if !self.list.gpu_clusters && self.renderer.occlusion.is_some() {
            crate::clusters::OCCLUSION_GROUP
        } else {
            0
        };
        self.list.fit_device(&self.renderer.device);
        #[cfg(feature = "advanced-lighting")]
        self.materials.fit_clusters(&mut self.list);
        self.list.extract_at(
            scene,
            camera,
            glam::Affine3A::from_mat4(world),
            extent[0],
            extent[1],
        )?;
        Ok(())
    }

    /// Render the scene directly into this pipeline's linear-HDR target at
    /// `extent` without a display view, returning the prepared [`HdrTarget`].
    #[cfg(feature = "hdr")]
    pub fn render_hdr(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        extent: [u32; 2],
    ) -> Result<HdrTarget<'_>, RenderError> {
        self.render_hdr_with(queue, scene, camera, extent, |_| {})
    }

    /// [`Self::render_hdr`] with an overlay encoder hook before submission.
    #[cfg(feature = "hdr")]
    pub fn render_hdr_with(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        extent: [u32; 2],
        overlay: impl FnOnce(&mut w::CommandEncoder),
    ) -> Result<HdrTarget<'_>, RenderError> {
        self.capture_extent(scene, camera, extent)?;
        self.render_captured_hdr(queue, scene, camera, extent, overlay)
    }

    /// Submit `capture_extent`'s list directly into the offscreen linear-HDR
    /// target at `extent`, returning the prepared [`HdrTarget`].
    #[cfg(feature = "hdr")]
    pub fn render_captured_hdr(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        extent: [u32; 2],
        overlay: impl FnOnce(&mut w::CommandEncoder),
    ) -> Result<HdrTarget<'_>, RenderError> {
        self.render_captured_hdr_with_effects(
            queue,
            scene,
            camera,
            extent,
            (|_, _| Ok(()), |_, _, _| {}),
            overlay,
        )
    }

    /// When previous frames skipped geometries, check whether the pool freed room before
    /// extracting shadows so newly fitting static casters return on this very frame.
    pub fn refresh_refused_before_extract(&mut self, extractor: &mut SceneLightingExtractor) {
        if self.refused_meshes.is_empty() {
            return;
        }
        let shared = self.scene_gpu.clone();
        let mut gpu = crate::gpu::lock_scene(&shared);
        gpu.pool.release_dead();
        self.refresh_refused_in_pool(&gpu.pool, extractor);
    }

    /// Clear cached geometry refusals whose stored footprint now fits, and invalidate shadow
    /// caches only when at least one live refusal was actually cleared.
    pub fn refresh_refused_in_pool(
        &mut self,
        pool: &crate::gpu::GeometryPool,
        extractor: &mut SceneLightingExtractor,
    ) {
        let limit = crate::gpu::GeometryPool::storage_limit(&self.renderer.device);
        if self.refused_meshes.refresh(pool, limit) {
            extractor.invalidate_static_shadows();
            #[cfg(feature = "csm")]
            self.movable_layer_valid.fill(false);
        }
    }

    /// Upload local-shadow uniforms, views and static/movable caster streams, skipping
    /// geometries that exceed device buffer limits.
    #[cfg(feature = "local-shadows")]
    pub fn upload_local_shadow_streams(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pool: &mut crate::gpu::GeometryPool,
        extracted: &SceneLightingExtractor,
        settings: &LightingSettings,
    ) -> Result<(), crate::gpu::BufferTooLarge> {
        self.renderer.prepare_local_shadows(
            extracted.local_shadows.allocated_budget,
            settings.local_shadows.resolution,
        );
        self.renderer
            .local_shadows
            .upload_uniform(queue, &extracted.local_shadows.uniform);
        let mut view_mask = extracted.local_shadows.dirty_mask;
        while view_mask != 0 {
            let slot = view_mask.trailing_zeros() as usize;
            view_mask &= view_mask - 1;
            self.renderer.local_shadows.upload_view(
                queue,
                slot,
                &extracted.local_shadows.views[slot],
            );
        }
        let mut smask = extracted.local_shadows.static_dirty_mask;
        while smask != 0 {
            let slot = smask.trailing_zeros() as usize;
            smask &= smask - 1;
            let list = &extracted.local_shadows.static_lists[slot];
            self.local_shadow_streams[slot].upload_tolerant(
                device,
                queue,
                crate::gpu::StreamInput {
                    rows: list.draw_rows(),
                    batches: &list.batches,
                    clusters: &[],
                    boxes: &[],
                },
                pool,
                &mut self.refused_meshes,
            )?;
        }
        let mut mmask = extracted.local_shadows.movable_dirty_mask;
        while mmask != 0 {
            let slot = mmask.trailing_zeros() as usize;
            mmask &= mmask - 1;
            let list = &extracted.local_shadows.movable_lists[slot];
            self.local_movable_streams[slot].upload_tolerant(
                device,
                queue,
                crate::gpu::StreamInput {
                    rows: list.draw_rows(),
                    batches: &list.batches,
                    clusters: &[],
                    boxes: &[],
                },
                pool,
                &mut self.refused_meshes,
            )?;
        }
        Ok(())
    }

    /// Offscreen linear-HDR counterpart to [`Self::render_captured_with_effects`].
    /// Takes an explicit `[width, height]` instead of a display view, forces
    /// linear HDR output (skipping display post-processing), submits, and
    /// returns the prepared [`HdrTarget`] and generation token.
    #[cfg(feature = "hdr")]
    pub fn render_captured_hdr_with_effects(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        extent: [u32; 2],
        (compute, effects): (
            impl FnOnce(&Self, &mut w::CommandEncoder) -> Result<(), RenderError>,
            impl FnOnce(&Self, &RenderList, &mut w::CommandEncoder),
        ),
        overlay: impl FnOnce(&mut w::CommandEncoder),
    ) -> Result<HdrTarget<'_>, RenderError> {
        let extent = [extent[0].max(1), extent[1].max(1)];
        self.render_captured_core(
            queue,
            scene,
            camera,
            (None, extent),
            (compute, effects),
            overlay,
        )?;
        Ok(self.hdr_target())
    }

    pub fn render_captured_core(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        target: (Option<&w::TextureView>, [u32; 2]),
        (compute, effects): (
            impl FnOnce(&Self, &mut w::CommandEncoder) -> Result<(), RenderError>,
            impl FnOnce(&Self, &RenderList, &mut w::CommandEncoder),
        ),
        overlay: impl FnOnce(&mut w::CommandEncoder),
    ) -> Result<(), RenderError> {
        let before = None::<fn(&mut Self, &RenderList, &mut w::CommandEncoder)>;
        let effects = |pipe: &mut Self, list: &RenderList, encoder: &mut w::CommandEncoder| {
            effects(pipe, list, encoder);
        };
        let hooks = (compute, before, effects);
        self.render_captured_frame(queue, scene, camera, target, (hooks, false), overlay)
    }

    /// Submit `capture_view`'s list with passes of the application in the frame, see
    /// [`FramePasses`]. Without passes in the light this is [`Self::render_captured`].
    #[cfg(feature = "hdr")]
    pub fn render_captured_with_passes(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        target: &w::TextureView,
        passes: FramePasses<'_>,
    ) -> Result<(), RenderError> {
        let size = target.texture().size();
        let target = (Some(target), [size.width, size.height]);
        self.render_captured_passes(queue, scene, camera, target, passes)
    }

    /// Offscreen linear-HDR counterpart to [`Self::render_captured_with_passes`].
    #[cfg(feature = "hdr")]
    pub fn render_captured_hdr_with_passes(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        extent: [u32; 2],
        passes: FramePasses<'_>,
    ) -> Result<HdrTarget<'_>, RenderError> {
        let target = (None, extent.map(|side| side.max(1)));
        self.render_captured_passes(queue, scene, camera, target, passes)?;
        Ok(self.hdr_target())
    }

    #[cfg(feature = "hdr")]
    pub fn render_captured_passes(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        target: (Option<&w::TextureView>, [u32; 2]),
        passes: FramePasses<'_>,
    ) -> Result<(), RenderError> {
        let settings = &self.settings;
        let lit = (target.0.is_none() || settings.hdr.enabled && settings.stage_enabled(STAGE_HDR))
            && settings.debug_view == DebugView::Lit;
        let before = passes.before_transparent.filter(|_| lit);
        let after = passes.after_transparent.filter(|_| lit);
        let in_light = before.is_some() || after.is_some();
        let compute = |pipe: &Self, encoder: &mut w::CommandEncoder| {
            passes.compute.map_or(Ok(()), |hook| hook(pipe, encoder))
        };
        let effects = |pipe: &mut Self, list: &RenderList, encoder: &mut w::CommandEncoder| {
            if let Some(hook) = after {
                hook(pipe, list, encoder);
            }
        };
        let overlay = |encoder: &mut w::CommandEncoder| {
            if let Some(hook) = passes.overlay {
                hook(encoder);
            }
        };
        let hooks = ((compute, before, effects), in_light);
        self.render_captured_frame(queue, scene, camera, target, hooks, overlay)
    }

    /// The frame behind every `render_captured*`. `in_light` keeps the light linear until the
    /// hooks are done, and tone maps after them if no post chain does.
    pub fn render_captured_frame(
        &mut self,
        queue: &w::Queue,
        scene: &mut crate::scene::Scene,
        camera: crate::scene::Object,
        (target, [width, height]): (Option<&w::TextureView>, [u32; 2]),
        ((compute, before_transparent, effects), in_light): (
            (
                impl FnOnce(&Self, &mut w::CommandEncoder) -> Result<(), RenderError>,
                Option<impl FnOnce(&mut Self, &RenderList, &mut w::CommandEncoder)>,
                impl FnOnce(&mut Self, &RenderList, &mut w::CommandEncoder),
            ),
            bool,
        ),
        overlay: impl FnOnce(&mut w::CommandEncoder),
    ) -> Result<(), RenderError> {
        #[cfg(not(feature = "hdr"))]
        let _ = in_light;
        #[cfg(not(feature = "post"))]
        let _ = camera;
        let (mut list, mut extractor) = (
            std::mem::take(&mut self.list),
            std::mem::take(&mut self.extractor),
        );
        let settings = self.settings;
        #[cfg(feature = "hdr")]
        let settings = {
            let mut settings = settings;
            if target.is_none() {
                settings.hdr.enabled = true;
                settings.hdr.linear_output = true;
                settings.stages |= STAGE_HDR;
            }
            settings
        };
        #[cfg(feature = "post")]
        let (settings, post_active) = {
            let mut settings = settings;
            let active = target.is_some()
                && self.post.is_some()
                && settings.hdr.enabled
                && settings.stage_enabled(STAGE_HDR)
                && settings.debug_view == DebugView::Lit;
            settings.hdr.linear_output |= active;
            let id = active.then_some((scene.id.get(), camera, scene.origin_generation));
            let origin = std::mem::replace(&mut self.motion.origin, scene.origin);
            if self.post_camera != id
                && let Some(post) = &mut self.post
            {
                if self
                    .post_camera
                    .zip(id)
                    .is_some_and(|((a, b, _), (c, d, _))| (a, b) == (c, d))
                {
                    // An origin shift is not a cut: the last frame moves to the new coordinates.
                    let shift = glam::DVec3::from(scene.origin) - glam::DVec3::from(origin);
                    self.motion
                        .follow_origin(shift, &list.table, &mut post.previous);
                } else {
                    post.reset_history();
                }
            }
            if !active {
                self.motion.transforms.clear();
            }
            self.post_camera = id;
            self.renderer.taa_active = active
                && (self.post.as_ref()).is_some_and(|post| post.settings.temporal.taa_enabled());
            (settings, active)
        };
        // The resolve may write display colors at once: then there is no light to draw into.
        #[cfg(feature = "hdr")]
        let (settings, tonemap) = {
            let mut settings = settings;
            let tonemap = in_light && !settings.hdr.linear_output;
            settings.hdr.linear_output |= in_light;
            (settings, tonemap)
        };
        #[cfg(feature = "post")]
        let mut post_frame = None;
        #[cfg(feature = "temporal-upscaling")]
        let [width, height] = {
            let render = self.scene_extent([width, height], post_active);
            self.texture_gradient_scale = [
                render[0] as f32 / width.max(1) as f32,
                render[1] as f32 / height.max(1) as f32,
            ];
            render
        };
        self.renderer.origin = scene.origin;
        #[cfg(feature = "post")]
        if let Some(post) = &mut self.post {
            post.origin = scene.origin;
        }
        let light = Light::from_scene(scene);
        #[cfg(feature = "transmission")]
        let settings = self.prepare_optics(scene, settings, light);
        self.sync_shadow_cache(&mut extractor);
        self.renderer
            .volumetric
            .follow_origin(scene.id, scene.origin);
        #[cfg(feature = "post")]
        let mut list = list;
        let prepared = (|| -> Result<Light, RenderError> {
            let default_r = SunLight::default().source_radius;
            let radius = crate::lights::DirectionalLight::primary_from_scene(scene).map_or(
                self.sun_radius,
                |(_, s)| {
                    if (self.sun_radius - default_r).abs() > 1e-6
                        && (s.source_radius - default_r).abs() <= 1e-6
                    {
                        self.sun_radius
                    } else {
                        s.source_radius
                    }
                },
            );
            let sun = sun_from_light(light, radius);
            self.refresh_refused_before_extract(&mut extractor);
            extractor.extract(scene, &list, sun, &settings, width, height);
            #[cfg(feature = "post")]
            if post_active && let Some(post) = &self.post {
                let frame = crate::post::PostFrame {
                    view: glam::Mat4::from(list.view),
                    projection: list.projection,
                    jitter_uv: post.jitter_uv([width, height]),
                    sun_direction: sun.direction,
                    sun_radiance: sun.radiance,
                    sun_radius: sun.angular_radius(settings.fog.sun_angular_radius),
                    exposure: settings.exposure * settings.hdr.exposure,
                    delta_seconds: self.post_delta_seconds,
                };
                // Keep extraction/cascade fitting stable. Only rasterization gets jitter.
                self.renderer.volumetric.history_projection = Some(frame.projection);
                list.projection = crate::post::jitter_projection(frame.projection, frame.jitter_uv);
                list.clip = list.projection * frame.view;
                post_frame = Some(frame);
            }
            self.prepare(queue, &list, &mut extractor, sun, settings, [width, height])?;
            Ok(light)
        })();
        let mut cloud_res = Ok(());
        if let Ok(light) = prepared {
            let mut encoder = self
                .renderer
                .device
                .create_command_encoder(&Default::default());
            cloud_res = compute(self, &mut encoder);
            #[cfg(feature = "clouds")]
            if cloud_res.is_ok() {
                cloud_res = self
                    .encode_clouds(queue, &mut encoder, &list, light, [width, height])
                    .map_err(RenderError::from);
            }
            #[cfg(not(feature = "clouds"))]
            let _ = light;
            if cloud_res.is_ok() {
                #[cfg(all(feature = "hdr", feature = "mip-blur"))]
                let defer_mip_blur = self.renderer.vis_resolve.defer_mips;
                #[cfg(not(all(feature = "hdr", feature = "mip-blur")))]
                let defer_mip_blur = false;
                #[cfg(feature = "post")]
                let defer_post = post_active;
                #[cfg(not(feature = "post"))]
                let defer_post = false;
                if let Some(timers) = &mut self.renderer.timers {
                    timers.defer_finish = defer_post || defer_mip_blur || in_light;
                }
                self.encode_opaque_into(&mut encoder, target, &mut extractor, scene.background);
                if let Some(hook) = before_transparent {
                    hook(self, &list, &mut encoder);
                }
                #[cfg(feature = "clouds")]
                self.draw_clouds_into(&mut encoder, target);
                #[cfg(feature = "transmission")]
                self.draw_optics(queue, &mut encoder, &list, light);
                #[cfg(feature = "hdr-transparency")]
                self.draw_transparent_into(&mut encoder, target);
                #[cfg(feature = "transmission")]
                self.finish_optics_into(&mut encoder, target);
                effects(self, &list, &mut encoder);
                #[cfg(feature = "hdr")]
                if tonemap && let Some(target) = target {
                    self.renderer.encode_tonemap(&mut encoder, target);
                }
                #[cfg(all(feature = "hdr", feature = "mip-blur"))]
                if defer_mip_blur {
                    if !self.renderer.vis_resolve.mips_encoded.get() {
                        self.renderer.encode_hdr_blur_mips(&mut encoder);
                    }
                    if !defer_post && let Some(timers) = &mut self.renderer.timers {
                        timers.defer_finish = false;
                        timers.finish(&mut encoder);
                    }
                }
                if in_light
                    && !defer_post
                    && let Some(timers) = &mut self.renderer.timers
                {
                    timers.defer_finish = false;
                    timers.finish(&mut encoder);
                }
                #[cfg(feature = "post")]
                if let (Some(frame), Some(target)) = (post_frame, target) {
                    self.encode_post(queue, &mut encoder, scene, &list, target, frame);
                }
                overlay(&mut encoder);
            }
            // Also a frame that failed: the hook counts on what it has encoded. Skinning, for
            // one, dispatches every pose once.
            queue.submit([encoder.finish()]);
        }
        self.prepared.instances = None;
        #[cfg(feature = "post")]
        if let Some(frame) = post_frame {
            list.projection = frame.projection;
            list.clip = frame.projection * frame.view;
        }
        self.note_refused(&mut list, &mut extractor);
        (self.list, self.extractor) = (list, extractor);
        prepared.map(|_| ()).and(cloud_res)
    }
}
