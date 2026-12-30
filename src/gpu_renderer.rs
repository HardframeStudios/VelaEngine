//! Core single-pass GPU [`Renderer`] and render-pass helpers.

#[cfg(any(feature = "clouds", feature = "pbr"))]
use super::begin_load_pass;
use super::{
    BufferTooLarge, GpuScene, RenderError, SHADER, ShadowCache, SharedGpuScene, Stream,
    compute_auto_shadow_frustum, depth_attachment, depth_texture, lock_scene,
    scene_depth_pipeline_layout, scene_pipeline, scene_pipeline_layout, wgpu as w,
};
#[cfg(feature = "clouds")]
use super::{CloudEncode, CloudRenderer};
pub use super::{begin_pass, pipeline};
use crate::{
    lights::DirectionalLight,
    scene::{Object, Scene},
    shader::{
        CompiledShader, FAST_PIPELINE_OPTIONS, NodeMaterial, ShaderContract, ShaderError,
        bind_group_layout_from_contract, create_checked_shader_module,
        create_trusted_shader_module, scene_contract,
    },
    view::{Light, RenderList},
};
use glam::Mat4;

pub struct Renderer {
    pub device: w::Device,
    /// Surface/target color format this renderer's pipelines target.
    pub surface_format: w::TextureFormat,
    /// The `Frame` uniform of `scene.glsl`: 14 `vec4f`.
    pub uniform: w::Buffer,
    pub main: w::RenderPipeline,
    #[cfg(feature = "vertex-colors")]
    pub builtin_colors: bool,
    #[cfg(feature = "vertex-colors")]
    pub color_pipeline_builds: u32,
    #[cfg(feature = "vertex-colors")]
    pub vertex_colors: Option<Box<super::vertex_colors::ColorPass>>,
    #[cfg(feature = "textures")]
    pub textures: Option<super::textures::TextureBindings>,
    #[cfg(feature = "pbr")]
    pub pbr: Option<Box<super::pbr::PbrBindings>>,
    pub group: w::BindGroup,
    pub shadow: w::RenderPipeline,
    pub shadow_group: w::BindGroup,
    pub map: w::TextureView,
    pub sampler: w::Sampler,
    /// Shared GPU geometry pool and persistent instance buffer (shareable with [`crate::lighting::LightingPipeline`]).
    pub scene_gpu: SharedGpuScene,
    /// [`crate::gpu::InstanceBuffer::generation`] the bind groups were built for.
    pub bound_instances: u64,
    /// Bytes written to the instance buffer during the last `prepare`.
    pub uploaded_bytes: u64,
    pub color: Stream,
    pub casters: Stream,
    /// The view of the last [`Renderer::render`], retained between frames.
    pub list: RenderList,
    /// Reusable caster list for automatic directional shadows in [`Renderer::render`].
    pub shadow_list: RenderList,
    /// Destroy buffers of the shared scene that larger ones replace, after the last pass that
    /// uses them. Set it before the first frame. On by default in a browser, see
    /// [`GpuScene::free_replaced`].
    pub frees_replaced: bool,
    /// Lazily constructed sphere-cloud renderer used when [`Renderer::render`] sees [`crate::cloud::SphereCloud`]s.
    #[cfg(feature = "clouds")]
    pub cloud: Option<CloudRenderer>,
    /// Depth target of [`Renderer::render`] and the size it was created for.
    pub depth: Option<(w::TextureView, [u32; 2])>,
    /// Whether the last `prepare` received a light view.
    pub shadows: bool,
    /// Dimension of the square light depth texture in texels.
    pub shadow_size: u32,
    /// Reverse-Z depth offset, packed into `frame.sun.w`. Zero is a valid bias:
    /// shadows are switched by `frame.radiance.w`, not by this value. A light with
    /// perspective takes it in texels, where the default is half a texel, and the
    /// shader divides by the clip `w`.
    pub shadow_bias: f32,
    /// Render-layer bitmask of meshes allowed to cast shadows (default `u32::MAX`), as
    /// `CascadeConfig::shadow_layers` of `LightingPipeline`. The camera's layers do not matter,
    /// so a mesh hidden from it by layers still casts. Set this to the camera's layers for the
    /// default of three.js, where only what the camera sees casts.
    pub shadow_layers: u32,
    /// Application-controlled shader input, packed into `frame.eye.w`.
    pub time_seconds: f32,
    /// Opt-in directional shadow-map cache for camera-only flythroughs (`None` = disabled).
    pub shadow_cache: Option<ShadowCache>,
    /// Opt-in screen-space contact-shadow/AO pass from retained forward depth (`None` = zero-cost off).
    #[cfg(feature = "forward-ao")]
    pub forward_ao: Option<super::ao::ForwardAoOptions>,
    /// Lazily initialized GPU resources for [`Self::forward_ao`].
    #[cfg(feature = "forward-ao")]
    pub forward_ao_pass: Option<super::ao::ForwardAoPass>,
}

impl Renderer {
    /// Build lazy paths at load time, before sparse updates or transparent objects appear.
    #[cfg(feature = "pipeline-cache")]
    pub fn prewarm(&mut self, clouds: bool) -> &mut Self {
        lock_scene(&self.scene_gpu)
            .instances
            .prepare_scatter(&self.device);
        #[cfg(feature = "clouds")]
        if clouds {
            self.cloud
                .get_or_insert_with(|| CloudRenderer::new(&self.device, self.surface_format));
        }
        #[cfg(not(feature = "clouds"))]
        let _ = clouds;
        #[cfg(feature = "pbr")]
        if let Some(pbr) = &mut self.pbr {
            pbr.ensure_blend_pipeline(&self.device, self.surface_format);
        }
        self
    }
    /// Use an sRGB render target. `shadow_size` is the dimension of the square
    /// light depth texture; set to 1 for a minimal placeholder without shadows.
    pub fn new(device: &w::Device, format: w::TextureFormat, shadow_size: u32) -> Self {
        Self::with_gpu_scene(device, format, shadow_size, GpuScene::shared(device))
    }
    /// Construct a renderer sharing an existing [`SharedGpuScene`] with another renderer.
    pub fn with_gpu_scene(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        scene_gpu: SharedGpuScene,
    ) -> Self {
        // SAFETY: `SHADER` is built from `scene.glsl` against `scene_contract()`, accesses only
        // in-bounds instance/vertex indices, and has no unbounded loops.
        let renderer = unsafe {
            Self::with_trusted_shader_and_scene(device, format, shadow_size, SHADER, scene_gpu)
        };
        #[cfg(feature = "vertex-colors")]
        let renderer = renderer.with_builtin_colors();
        renderer
    }
    /// Supply a compiled WGSL shader matching [`scene_contract`] (runs with safe bounds checks).
    /// The text is not validated first, so a mistake in it panics inside `wgpu`;
    /// [`CompiledShader::from_wgsl`] with [`Self::with_compiled_shader`] returns an error instead.
    /// With the `glsl` feature a shader that matches the contract may leave bindings unused; one
    /// with groups of its own, or without the feature, must use all four of the contract.
    pub fn with_shader(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        source: &str,
    ) -> Self {
        Self::with_shader_and_scene(
            device,
            format,
            shadow_size,
            source,
            GpuScene::shared(device),
        )
    }
    /// Construct a renderer from a [`CompiledShader`] validated against [`scene_contract`].
    pub fn with_compiled_shader(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        compiled: &CompiledShader,
    ) -> Result<Self, ShaderError> {
        scene_contract().validate_wgsl(&compiled.wgsl)?;
        Ok(Self::with_checked_wgsl(
            device,
            format,
            shadow_size,
            &compiled.wgsl,
        ))
    }
    /// A renderer for WGSL that was checked against [`scene_contract`] already. It takes the layout
    /// of the contract, so the shader may leave bindings unused.
    pub fn with_checked_wgsl(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        wgsl: &str,
    ) -> Self {
        let shader = create_checked_shader_module(device, Some("vela scene"), wgsl);
        let (main, shadow) = contract_pipelines(device, &shader, format, &scene_contract(), false);
        Self::from_pipelines(
            device,
            format,
            shadow_size,
            main,
            shadow,
            GpuScene::shared(device),
        )
    }
    /// Compile GLSL `#version 450` source against [`crate::shader::scene_contract`] and construct a renderer.
    #[cfg(feature = "glsl")]
    pub fn with_glsl(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        glsl_source: &str,
        includes: &[(&str, &str)],
    ) -> Result<Self, ShaderError> {
        let compiled = crate::shader::compile_glsl_str(
            glsl_source,
            includes,
            crate::shader::scene_contract(),
        )?;
        Ok(Self::with_checked_wgsl(
            device,
            format,
            shadow_size,
            &compiled.wgsl,
        ))
    }
    /// Compile a Three.js-style TSL [`NodeMaterial`] against [`scene_contract`] and construct a renderer.
    pub fn with_node_material(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        material: &NodeMaterial,
    ) -> Result<Self, ShaderError> {
        let compiled = material.compile()?;
        Ok(Self::with_checked_wgsl(
            device,
            format,
            shadow_size,
            &compiled.wgsl,
        ))
    }
    /// Supply both a custom WGSL shader and a shared [`SharedGpuScene`] (checked module, text not
    /// validated first, as in [`Self::with_shader`]).
    pub fn with_shader_and_scene(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        source: &str,
        scene_gpu: SharedGpuScene,
    ) -> Self {
        let shader = create_checked_shader_module(device, Some("vela scene"), source);
        #[cfg(feature = "glsl")]
        {
            let contract = scene_contract();
            if contract.validate_wgsl(source).is_ok() {
                let (main, shadow) = contract_pipelines(device, &shader, format, &contract, false);
                return Self::from_pipelines(device, format, shadow_size, main, shadow, scene_gpu);
            }
        }
        Self::from_shader_module(device, format, shadow_size, &shader, scene_gpu)
    }
    /// Use the unchecked fast path only for the engine's build-time validated `scene.glsl`.
    /// Other WGSL gets the same runtime checks as [`Self::with_shader_and_scene`].
    pub fn with_trusted_shader_and_scene(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        source: &str,
        scene_gpu: SharedGpuScene,
    ) -> Self {
        if source != SHADER {
            return Self::with_shader_and_scene(device, format, shadow_size, source, scene_gpu);
        }
        // SAFETY: Only the engine's exact build-time validated shader reaches this path.
        let shader = unsafe { create_trusted_shader_module(device, Some("vela scene"), SHADER) };
        Self::from_shader_module(device, format, shadow_size, &shader, scene_gpu)
    }
    /// Shared constructor wiring pipelines, uniforms, shadow resources, and bind groups for `shader`.
    /// The layout is inferred from the module, so it must use every binding of [`scene_contract`];
    /// [`contract_pipelines`] with [`Self::from_pipelines`] does without.
    pub fn from_shader_module(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        shader: &w::ShaderModule,
        scene_gpu: SharedGpuScene,
    ) -> Self {
        let main_layout = scene_pipeline_layout(device);
        let depth_layout = scene_depth_pipeline_layout(device);
        let main = scene_pipeline(
            device,
            shader,
            Some(format),
            false,
            Some(&main_layout),
            false,
            FAST_PIPELINE_OPTIONS,
        );
        let shadow = scene_pipeline(
            device,
            shader,
            None,
            false,
            Some(&depth_layout),
            false,
            FAST_PIPELINE_OPTIONS,
        );
        Self::from_pipelines(device, format, shadow_size, main, shadow, scene_gpu)
    }

    pub fn from_pipelines(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        main: w::RenderPipeline,
        shadow: w::RenderPipeline,
        scene_gpu: SharedGpuScene,
    ) -> Self {
        let shadow_size = shadow_size.max(1);
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela view"),
            size: 14 * 16,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let map = depth_texture(device, shadow_size, shadow_size);
        #[cfg(feature = "lighting")]
        let sampler = vela_lighting::reverse_z_shadow_sampler(device);
        #[cfg(not(feature = "lighting"))]
        let sampler = device.create_sampler(&w::SamplerDescriptor {
            label: Some("vela shadows"),
            compare: Some(w::CompareFunction::GreaterEqual),
            min_filter: w::FilterMode::Linear,
            mag_filter: w::FilterMode::Linear,
            ..Default::default()
        });
        let (group, shadow_group, bound_instances) = {
            let gpu = lock_scene(&scene_gpu);
            let (g, sg) = bind_groups(
                device,
                (&main, &shadow),
                (&uniform, &gpu.instances.buffer),
                (&map, &sampler),
            );
            (g, sg, gpu.instances.generation)
        };
        Self {
            device: device.clone(),
            surface_format: format,
            #[cfg(feature = "textures")]
            textures: None,
            #[cfg(feature = "vertex-colors")]
            builtin_colors: false,
            #[cfg(feature = "vertex-colors")]
            color_pipeline_builds: 0,
            #[cfg(feature = "vertex-colors")]
            vertex_colors: None,
            #[cfg(feature = "pbr")]
            pbr: None,
            uniform,
            main,
            group,
            shadow,
            shadow_group,
            map,
            sampler,
            scene_gpu,
            bound_instances,
            uploaded_bytes: 0,
            color: Stream::default(),
            casters: Stream::default(),
            frees_replaced: Retired::NEEDED,
            list: RenderList::new(),
            shadow_list: RenderList::new(),
            #[cfg(feature = "clouds")]
            cloud: None,
            depth: None,
            shadows: false,
            shadow_size,
            shadow_bias: crate::view::SHADOW_BIAS,
            time_seconds: 0.,
            shadow_cache: None,
            #[cfg(feature = "forward-ao")]
            forward_ao: None,
            #[cfg(feature = "forward-ao")]
            forward_ao_pass: None,
        }
    }
    /// Attach an externally owned [`SharedGpuScene`] (for sharing with `LightingPipeline`).
    pub fn share_gpu_scene(&mut self, scene_gpu: SharedGpuScene) {
        self.scene_gpu = scene_gpu;
        self.bound_instances = u64::MAX;
    }
    /// Enable opt-in directional shadow-map caching for camera-only flythroughs.
    pub fn enable_shadow_cache(&mut self, cache: ShadowCache) -> &mut Self {
        self.shadow_cache = Some(cache);
        self
    }

    /// Disable directional shadow-map caching.
    pub fn disable_shadow_cache(&mut self) -> &mut Self {
        self.shadow_cache = None;
        self
    }

    /// Enable or disable the opt-in screen-space contact-shadow/AO pass (`None` = zero-cost off).
    #[cfg(feature = "forward-ao")]
    pub fn set_forward_ao(&mut self, options: Option<super::ao::ForwardAoOptions>) -> &mut Self {
        self.forward_ao = options;
        self
    }

    /// Invalidate any cached shadow map (no-op when `shadow_cache` is `None`).
    pub fn invalidate_shadow_cache(&mut self) {
        if let Some(cache) = &mut self.shadow_cache {
            cache.invalidate();
        }
    }

    /// Increment `shadow_cache.caster_revision` and invalidate the cached shadow map.
    pub fn bump_shadow_caster_revision(&mut self) -> u64 {
        self.shadow_cache
            .as_mut()
            .map_or(0, ShadowCache::bump_revision)
    }

    /// Shared frame capture, optional shadow-cache check, and GPU upload for
    /// [`Self::render`] and [`Self::render_with_opaque_hook`].
    pub fn prepare_render_frame(
        &mut self,
        queue: &w::Queue,
        scene: &mut Scene,
        camera: Object,
        extent: [u32; 2],
    ) -> Result<(Light, bool), RenderError> {
        let mut list = std::mem::take(&mut self.list);
        let mut shadow_list = std::mem::take(&mut self.shadow_list);
        let mut prepared = list
            .capture(scene, camera, extent[0], extent[1])
            .map_err(RenderError::from);
        let light = if prepared.is_ok() {
            Light::from_scene(scene)
        } else {
            Light::BLACK
        };
        let mut skip_shadow_draw = false;
        if prepared.is_ok() {
            let sun_cfg = DirectionalLight::primary_from_scene(scene)
                .filter(|(_, sun)| {
                    sun.cast_shadow && self.shadow_size > 1 && light.radiance.max_element() > 0.0
                })
                .map(|(_, sun)| sun.shadow_extent);
            let mut cached_override: Option<(Mat4, f32)> = None;
            let mut use_shadow = false;
            if let Some(shadow_extent) = sun_cfg {
                #[cfg(feature = "pbr")]
                if let (Some(cache), Some(pbr)) = (&mut self.shadow_cache, &mut self.pbr)
                    && std::mem::take(&mut pbr.coverage_dirty)
                {
                    cache.invalidate();
                }
                let fixed = self.shadow_cache.as_ref().and_then(|c| c.fixed_light_vp);
                let frustum = match fixed {
                    Some(vp) => Some(super::AutoShadowFrustum::fixed(vp, self.shadow_size)),
                    None => compute_auto_shadow_frustum(
                        &list,
                        light.direction,
                        shadow_extent,
                        self.shadow_size,
                    ),
                };
                if let Some(frustum) = frustum {
                    let check_vp = frustum.view_projection;
                    if let Some(cache) = &mut self.shadow_cache
                        && cache.matches(&list, self.shadow_size, check_vp)
                    {
                        cache.hits += 1;
                        cached_override = Some((cache.light_vp, cache.texel_per_w));
                        skip_shadow_draw = true;
                    } else {
                        use_shadow = shadow_list
                            .extract_casters_from_table(
                                scene,
                                &list.table,
                                frustum.light_world,
                                frustum.projection,
                                (frustum.near, frustum.far),
                            )
                            .is_ok()
                            && (!shadow_list.rows().is_empty()
                                || !shadow_list.instances().is_empty());
                        if let Some(cache) = &mut self.shadow_cache {
                            if use_shadow {
                                cached_override = Some((check_vp, frustum.texel_per_w));
                                cache.record(
                                    &list,
                                    self.shadow_size,
                                    check_vp,
                                    frustum.texel_per_w,
                                );
                            } else {
                                cache.invalidate();
                            }
                        }
                    }
                } else if let Some(cache) = &mut self.shadow_cache {
                    cache.invalidate();
                }
            } else if let Some(cache) = &mut self.shadow_cache {
                cache.invalidate();
            }
            let shadow_ref = use_shadow.then_some(&shadow_list);
            prepared = self
                .prepare_internal(queue, &list, light, shadow_ref, true, cached_override)
                .map_err(RenderError::from);
        }
        self.list = list;
        self.shadow_list = shadow_list;
        prepared.inspect_err(|_| self.invalidate_shadow_cache())?;
        if self.depth.as_ref().is_none_or(|(_, made)| *made != extent) {
            let view = depth_texture(&self.device, extent[0], extent[1]);
            self.depth = Some((view, extent));
        }
        Ok((light, skip_shadow_draw))
    }

    /// A failed cloud pass drops the encoder before the shadow map is drawn.
    #[cfg(feature = "clouds")]
    pub fn encode_clouds(
        &mut self,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        light: Light,
        extent: [u32; 2],
    ) -> Result<bool, BufferTooLarge> {
        let has_clouds = self.list.has_clouds();
        if has_clouds {
            let cloud = self
                .cloud
                .get_or_insert_with(|| CloudRenderer::new(&self.device, self.surface_format));
            cloud.time_seconds = self.time_seconds;
            cloud
                .encode(
                    queue,
                    encoder,
                    CloudEncode {
                        list: &self.list,
                        light,
                        width: extent[0],
                        height: extent[1],
                    },
                )
                .inspect_err(|_| self.invalidate_shadow_cache())?;
        } else if let Some(cloud) = &mut self.cloud {
            cloud.active_batches = 0;
        }
        Ok(has_clouds)
    }

    /// True when the last prepared frame has blended forward PBR draws queued.
    pub fn has_blended_draws(&self) -> bool {
        #[cfg(feature = "pbr")]
        {
            self.pbr
                .as_deref()
                .is_some_and(|pbr| !pbr.blended.is_empty())
        }
        #[cfg(not(feature = "pbr"))]
        {
            false
        }
    }

    /// Draw the scene into `target` as `camera` sees it and submit, like three.js
    /// `renderer.render(scene, camera)`: world matrices are updated, lights come from
    /// [`crate::lights`], the clear color is `scene.background`, directional shadows run
    /// automatically when the primary visible [`DirectionalLight`] (first visible
    /// `DirectionalLight` in component insertion order; see [`DirectionalLight::primary_from_scene`])
    /// has `cast_shadow = true` and `shadow_size > 1`, and [`crate::cloud::SphereCloud`] objects
    /// render lazily in the same pass.
    /// For a view into a nonzero mip level, use [`Self::render_mip`].
    pub fn render(
        &mut self,
        queue: &w::Queue,
        scene: &mut Scene,
        camera: Object,
        target: &w::TextureView,
    ) -> Result<(), RenderError> {
        self.render_mip(queue, scene, camera, target, 0)
    }

    /// Render to a single-mip view. Pass the view's `base_mip_level` as `mip`.
    /// wgpu exposes only the underlying texture's size through a view.
    pub fn render_mip(
        &mut self,
        queue: &w::Queue,
        scene: &mut Scene,
        camera: Object,
        target: &w::TextureView,
        mip: u32,
    ) -> Result<(), RenderError> {
        #[cfg(feature = "forward-ao")]
        if self.forward_ao.is_some() {
            return self.render_mip_with_opaque_hook(
                queue,
                scene,
                camera,
                target,
                mip,
                |_, _, _, _| {},
            );
        }
        let size = target
            .texture()
            .size()
            .mip_level_size(mip, w::TextureDimension::D2);
        let extent = [size.width, size.height];
        let (light, skip_shadow_draw) = self.prepare_render_frame(queue, scene, camera, extent)?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut gpu = lock_scene(&self.scene_gpu);
            gpu.instances.flush_scatter(&mut encoder);
        }
        #[cfg(feature = "clouds")]
        let has_clouds = self.encode_clouds(queue, &mut encoder, light, extent)?;
        #[cfg(not(feature = "clouds"))]
        let _ = light;
        if !skip_shadow_draw {
            self.draw_shadows(&mut encoder);
        }
        if let Some((depth, _)) = &self.depth {
            let mut pass = begin_pass(&mut encoder, target, depth, scene.background);
            self.draw_opaque(&mut pass);
            #[cfg(feature = "clouds")]
            if has_clouds && let Some(cloud) = &self.cloud {
                cloud.draw(&mut pass);
            }
            #[cfg(feature = "pbr")]
            self.draw_blended(&mut pass);
        }
        queue.submit([encoder.finish()]);
        Ok(())
    }

    /// Like [`Self::render`], but splits the main pass so `after_opaque` runs between
    /// [`Self::draw_opaque`] and clouds / [`Self::draw_blended`] with the populated `target`,
    /// retained reverse-Z `depth` view (finalized and ready for sampling or read-only
    /// `CompareFunction::Equal` passes via [`begin_load_pass`]), and `&Self` for scene buffers.
    /// Forward AO runs after the hook, before clouds and blended draws.
    /// For higher mip levels use [`Self::render_mip_with_opaque_hook`].
    pub fn render_with_opaque_hook<F>(
        &mut self,
        queue: &w::Queue,
        scene: &mut Scene,
        camera: Object,
        target: &w::TextureView,
        after_opaque: F,
    ) -> Result<(), RenderError>
    where
        F: FnOnce(&Self, &mut w::CommandEncoder, &w::TextureView, &w::TextureView),
    {
        self.render_mip_with_opaque_hook(queue, scene, camera, target, 0, after_opaque)
    }

    /// Like [`Self::render_with_opaque_hook`] for a view with `base_mip_level = mip`.
    pub fn render_mip_with_opaque_hook<F>(
        &mut self,
        queue: &w::Queue,
        scene: &mut Scene,
        camera: Object,
        target: &w::TextureView,
        mip: u32,
        after_opaque: F,
    ) -> Result<(), RenderError>
    where
        F: FnOnce(&Self, &mut w::CommandEncoder, &w::TextureView, &w::TextureView),
    {
        let size = target
            .texture()
            .size()
            .mip_level_size(mip, w::TextureDimension::D2);
        let extent = [size.width, size.height];
        let (light, skip_shadow_draw) = self.prepare_render_frame(queue, scene, camera, extent)?;
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut gpu = lock_scene(&self.scene_gpu);
            gpu.instances.flush_scatter(&mut encoder);
        }
        #[cfg(feature = "clouds")]
        let has_clouds = self.encode_clouds(queue, &mut encoder, light, extent)?;
        #[cfg(not(feature = "clouds"))]
        let has_clouds = false;
        #[cfg(not(feature = "clouds"))]
        let _ = light;
        if !skip_shadow_draw {
            self.draw_shadows(&mut encoder);
        }
        #[cfg(feature = "forward-ao")]
        let ao_opts = self.forward_ao;
        #[cfg(feature = "forward-ao")]
        if ao_opts.is_some() && self.forward_ao_pass.is_none() {
            self.forward_ao_pass = Some(super::ao::ForwardAoPass::new(
                &self.device,
                self.surface_format,
            ));
        }
        if let Some((depth, _)) = &self.depth {
            {
                let mut pass = begin_pass(&mut encoder, target, depth, scene.background);
                self.draw_opaque(&mut pass);
            }
            after_opaque(self, &mut encoder, target, depth);
            #[cfg(feature = "forward-ao")]
            if let (Some(opts), Some(ao_pass)) = (ao_opts, &self.forward_ao_pass) {
                ao_pass.encode(
                    &self.device,
                    queue,
                    &mut encoder,
                    super::ao::ForwardAoEncode {
                        target,
                        depth,
                        list: &self.list,
                        options: opts,
                    },
                );
            }
            let has_blended = self.has_blended_draws();
            #[cfg(any(feature = "clouds", feature = "pbr"))]
            if has_clouds || has_blended {
                let mut pass = begin_load_pass(&mut encoder, target, depth, !has_clouds);
                #[cfg(feature = "clouds")]
                if has_clouds && let Some(cloud) = &self.cloud {
                    cloud.draw(&mut pass);
                }
                #[cfg(feature = "pbr")]
                if has_blended {
                    self.draw_blended(&mut pass);
                }
            }
            #[cfg(not(any(feature = "clouds", feature = "pbr")))]
            let _ = (has_clouds, has_blended);
        }
        queue.submit([encoder.finish()]);
        Ok(())
    }
    /// Upload one frame. Submit the previous draws **before** calling again:
    /// queue writes precede the next submission. Use one renderer per in-flight view.
    pub fn prepare(
        &mut self,
        queue: &w::Queue,
        view: &RenderList,
        light: Light,
        shadow: Option<&RenderList>,
    ) -> Result<(), BufferTooLarge> {
        self.prepare_with_mode(queue, view, light, shadow, false)
    }
    /// Upload one frame, optionally using GPU compute scatter for sparse instance edits
    /// (requires `gpu.instances.flush_scatter(&mut encoder)` before rendering).
    pub fn prepare_with_mode(
        &mut self,
        queue: &w::Queue,
        view: &RenderList,
        light: Light,
        shadow: Option<&RenderList>,
        allow_scatter: bool,
    ) -> Result<(), BufferTooLarge> {
        self.prepare_internal(queue, view, light, shadow, allow_scatter, None)
    }

    pub fn prepare_internal(
        &mut self,
        queue: &w::Queue,
        view: &RenderList,
        light: Light,
        shadow: Option<&RenderList>,
        allow_scatter: bool,
        cached_shadow: Option<(Mat4, f32)>,
    ) -> Result<(), BufferTooLarge> {
        // A light view extracted from another scene state has rows of another table.
        let shadow = shadow.filter(|s| {
            (s.scene_id, s.graph_epoch, s.mesh_epoch, s.instanced_epoch)
                == (
                    view.scene_id,
                    view.graph_epoch,
                    view.mesh_epoch,
                    view.instanced_epoch,
                )
        });
        let shared = self.scene_gpu.clone();
        let mut gpu = lock_scene(&shared);
        if self.frees_replaced {
            gpu.free_replaced();
        }
        gpu.pool.retired.collect();
        gpu.pool.release_dead();
        if allow_scatter {
            gpu.instances
                .upload_scattered(&self.device, queue, &view.table)?;
        } else {
            gpu.instances.upload(&self.device, queue, &view.table)?;
        }
        self.uploaded_bytes = gpu.instances.uploaded_bytes;
        #[cfg(feature = "textures")]
        if let Some(textures) = &mut self.textures {
            gpu.pool.enable_uvs(&self.device, queue);
            #[cfg(feature = "instance-uv-phase")]
            textures.sync_with_format(
                &self.device,
                queue,
                &self.main,
                self.surface_format,
                &view.table,
            );
            #[cfg(not(feature = "instance-uv-phase"))]
            textures.sync(&self.device, queue, &self.main, &view.table);
        }
        #[cfg(feature = "pbr")]
        if let Some(pbr) = &mut self.pbr {
            gpu.pool.enable_uvs(&self.device, queue);
            #[cfg(feature = "instance-uv-phase")]
            pbr.sync_with_format(
                &self.device,
                queue,
                &self.main,
                self.surface_format,
                &view.table,
            );
            #[cfg(not(feature = "instance-uv-phase"))]
            pbr.sync(&self.device, queue, &self.main, &view.table);
        }
        if self.bound_instances != gpu.instances.generation {
            (self.group, self.shadow_group) = bind_groups(
                &self.device,
                (&self.main, &self.shadow),
                (&self.uniform, &gpu.instances.buffer),
                (&self.map, &self.sampler),
            );
            self.bound_instances = gpu.instances.generation;
        }
        self.color
            .upload_with_culling(&self.device, queue, view.into(), &mut gpu.pool, false)?;
        self.shadows = shadow.is_some() || cached_shadow.is_some();
        if let Some(s) = shadow {
            self.casters.upload_with_culling(
                &self.device,
                queue,
                s.into(),
                &mut gpu.pool,
                false,
            )?;
            self.casters
                .resolve_clusters(&self.device, queue, &gpu.pool);
        }
        #[cfg(feature = "pbr")]
        if let Some(pbr) = &mut self.pbr {
            pbr.partition(view, &mut self.color);
        }
        self.color.resolve_clusters(&self.device, queue, &gpu.pool);
        #[cfg(feature = "vertex-colors")]
        if self.builtin_colors {
            self.prepare_colors(queue, &gpu);
        }
        drop(gpu);
        #[cfg(feature = "pbr")]
        if let Some(pbr) = &mut self.pbr
            && !pbr.blended.is_empty()
        {
            pbr.ensure_blend_pipeline(&self.device, self.surface_format);
        }
        let mut data = [[0_f32; 4]; 14];
        data[..4].copy_from_slice(&view.view_projection().to_cols_array_2d());
        let (shadow_vp, shadow_texel_per_w) = if let Some(pair) = cached_shadow {
            pair
        } else if let Some(s) = shadow {
            let p = s.projection_matrix();
            let scale = p.x_axis.x.abs().min(p.y_axis.y.abs()).max(1e-6);
            (
                s.view_projection(),
                2.0 / (scale * self.shadow_size.max(1) as f32),
            )
        } else {
            (Mat4::IDENTITY, 0.0)
        };
        data[4..8].copy_from_slice(&shadow_vp.to_cols_array_2d());
        data[8] = view.eye().extend(self.time_seconds).to_array();
        if let Some(dir) = view.parallel() {
            data[9] = dir.extend(1.).to_array()
        }
        data[10] = light
            .direction
            .normalize_or_zero()
            .extend(self.shadow_bias * shadow.map_or(1., RenderList::bias_scale))
            .to_array();
        data[11] = light
            .radiance
            .extend(if self.shadows { 1. } else { 0. })
            .to_array();
        let projection = if cached_shadow.is_some() {
            shadow_vp
        } else {
            shadow.map_or(Mat4::IDENTITY, RenderList::projection_matrix)
        };
        data[10][3] *= super::shadow_bias_scale(projection, shadow_texel_per_w);
        data[12] = light.sky.extend(shadow_texel_per_w).to_array();
        data[13] = light.ground.extend(0.).to_array();
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&data));
        Ok(())
    }
    /// The row stream of the main view: one `u32` instance row per drawn instance.
    pub fn row_buffer(&self) -> Option<&w::Buffer> {
        self.color.buffer.as_ref()
    }
    pub fn shadow_map(&self) -> &w::TextureView {
        &self.map
    }
    /// Encode before the main pass. This is a no-op without a light view.
    pub fn draw_shadows(&self, encoder: &mut w::CommandEncoder) {
        if !self.shadows {
            return;
        }
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela shadows"),
            depth_stencil_attachment: Some(depth_attachment(&self.map)),
            ..Default::default()
        });
        #[cfg(all(feature = "pbr", feature = "instance-uv-phase"))]
        let shadow_pipe = self
            .pbr
            .as_deref()
            .and_then(|pbr| pbr.phase_shadow_pipeline())
            .unwrap_or(&self.shadow);
        #[cfg(not(all(feature = "pbr", feature = "instance-uv-phase")))]
        let shadow_pipe = &self.shadow;
        pass.set_pipeline(shadow_pipe);
        pass.set_bind_group(0, &self.shadow_group, &[]);
        let gpu = lock_scene(&self.scene_gpu);
        if let Some(done) = when_done([gpu.pool.retired.hold()]) {
            pass.on_submitted_work_done(done);
        }
        #[cfg(feature = "pbr")]
        if let Some(pbr) = &self.pbr {
            pbr.bind_pass(&mut pass, &gpu.pool);
        }
        self.casters.draw(&mut pass, &gpu.pool);
    }
    /// Add scene draws to a caller-owned single-sample, reverse-Z pass.
    pub fn draw(&self, pass: &mut w::RenderPass<'_>) {
        self.draw_opaque(pass);
        #[cfg(feature = "pbr")]
        self.draw_blended(pass);
    }

    /// Draw solids and cutouts before other depth-writing passes.
    pub fn draw_opaque(&self, pass: &mut w::RenderPass<'_>) {
        let main_pipe = &self.main;
        #[cfg(all(feature = "textures", feature = "instance-uv-phase"))]
        let main_pipe = self
            .textures
            .as_ref()
            .and_then(|t| t.phase_main_pipeline())
            .unwrap_or(main_pipe);
        #[cfg(all(feature = "pbr", feature = "instance-uv-phase"))]
        let main_pipe = self
            .pbr
            .as_deref()
            .and_then(|p| p.phase_main_pipeline())
            .unwrap_or(main_pipe);
        #[cfg(all(
            feature = "pbr",
            any(feature = "forward-hooks", feature = "forward-transmittance")
        ))]
        let main_pipe = self
            .pbr
            .as_deref()
            .and_then(|p| {
                #[cfg(feature = "instance-uv-phase")]
                let has_phases = p.has_uv_phases;
                #[cfg(not(feature = "instance-uv-phase"))]
                let has_phases = false;
                p.forward_ext
                    .as_ref()
                    .map(|ext| ext.active_main(has_phases))
            })
            .unwrap_or(main_pipe);
        #[cfg(feature = "vertex-colors")]
        let tinted = self.bind_colors(pass);
        #[cfg(not(feature = "vertex-colors"))]
        let tinted = false;
        if !tinted {
            pass.set_pipeline(main_pipe);
        }
        pass.set_bind_group(0, &self.group, &[]);
        let gpu = lock_scene(&self.scene_gpu);
        if let Some(done) = when_done([gpu.pool.retired.hold()]) {
            pass.on_submitted_work_done(done);
        }
        #[cfg(feature = "textures")]
        if let (Some(textures), Some(uvs)) = (&self.textures, &gpu.pool.uvs) {
            pass.set_bind_group(1, &textures.group, &[]);
            pass.set_vertex_buffer(2, uvs.slice(..));
        }
        #[cfg(feature = "pbr")]
        if let Some(pbr) = &self.pbr {
            pbr.bind_pass(pass, &gpu.pool);
            #[cfg(any(feature = "forward-hooks", feature = "forward-transmittance"))]
            if let Some(ext) = &pbr.forward_ext {
                pass.set_bind_group(super::pbr_hooks::FORWARD_EXT_GROUP, &ext.group2, &[]);
            }
        }
        self.color.draw(pass, &gpu.pool);
    }
}

/// The scene bind group of the main pipeline and the depth-only one of the
/// shadow pipeline, both over the frame uniform and the instance storage buffer.
pub fn bind_groups(
    device: &w::Device,
    (main, shadow): (&w::RenderPipeline, &w::RenderPipeline),
    (uniform, instances): (&w::Buffer, &w::Buffer),
    (map, sampler): (&w::TextureView, &w::Sampler),
) -> (w::BindGroup, w::BindGroup) {
    let entries = [
        w::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        },
        w::BindGroupEntry {
            binding: 3,
            resource: instances.as_entire_binding(),
        },
        w::BindGroupEntry {
            binding: 1,
            resource: w::BindingResource::TextureView(map),
        },
        w::BindGroupEntry {
            binding: 2,
            resource: w::BindingResource::Sampler(sampler),
        },
    ];
    let group = device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela scene"),
        layout: &main.get_bind_group_layout(0),
        entries: &entries,
    });
    let shadow_group = device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela depth"),
        layout: &shadow.get_bind_group_layout(0),
        entries: &entries[..2],
    });
    (group, shadow_group)
}
