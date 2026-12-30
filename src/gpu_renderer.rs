//! Core single-pass GPU [`Renderer`] and render-pass helpers.

#[path = "gpu_pipelines.rs"]
pub mod pipelines;
pub use pipelines::*;

use super::{
    BufferTooLarge, GpuScene, RenderError, SHADER, SharedGpuScene, Stream, lock_scene, wgpu as w,
};
#[cfg(feature = "clouds")]
use super::{CloudEncode, CloudRenderer};
use crate::{
    lights::DirectionalLight,
    scene::{Object, Scene},
    shader::{
        CompiledShader, NodeMaterial, ShaderError, create_checked_shader_module,
        create_trusted_shader_module, scene_contract,
    },
    view::{Light, RenderList, ShadowExtractOptions},
};
use glam::Mat4;

pub struct Renderer {
    pub device: w::Device,
    /// Surface/target color format this renderer's pipelines target.
    pub surface_format: w::TextureFormat,
    /// The `Frame` uniform of `scene.glsl`: 14 `vec4f`.
    pub uniform: w::Buffer,
    pub main: w::RenderPipeline,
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
    /// Opt-in shadow-map cache for camera-only flythroughs in [`Renderer::render`].
    pub shadow_cache: ForwardShadowCache,
    /// Light-space caster LOD / texel-radius filtering for automatic shadows in [`Renderer::render`].
    pub shadow_extract: ShadowExtractOptions,
    /// Lazily constructed sphere-cloud renderer used when [`Renderer::render`] sees [`crate::cloud::SphereCloud`]s.
    #[cfg(feature = "clouds")]
    pub cloud: Option<CloudRenderer>,
    /// Opt-in orthographic contact-shadow / ambient-occlusion pass settings.
    #[cfg(feature = "forward-ao")]
    pub forward_ao: Option<super::forward_ao::ForwardAoOptions>,
    /// Lazily built pipeline for [`Self::forward_ao`].
    #[cfg(feature = "forward-ao")]
    pub forward_ao_pass: Option<super::forward_ao::ForwardAoPass>,
    /// Depth target of [`Renderer::render`] and the size it was created for.
    pub depth: Option<(w::TextureView, [u32; 2])>,
    /// Whether the last `prepare` received a light view (or reused a cached shadow map).
    pub shadows: bool,
    /// Dimension of the square light depth texture in texels.
    pub shadow_size: u32,
    /// Reverse-Z depth offset, packed into `frame.sun.w`. Zero is a valid bias:
    /// shadows are switched by `frame.radiance.w`, not by this value.
    pub shadow_bias: f32,
    /// Application-controlled shader input, packed into `frame.eye.w`.
    pub time_seconds: f32,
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
        #[cfg(feature = "forward-ao")]
        if self.forward_ao.is_some() {
            self.forward_ao_pass.get_or_insert_with(|| {
                super::forward_ao::ForwardAoPass::new(&self.device, self.surface_format)
            });
        }
        self
    }
    /// Use an sRGB render target. `shadow_size` is the dimension of the square
    /// light depth texture; set to 1 for a minimal placeholder without shadows.
    pub fn new(device: &w::Device, format: w::TextureFormat, shadow_size: u32) -> Self {
        Self::with_trusted_shader_and_scene(
            device,
            format,
            shadow_size,
            SHADER,
            GpuScene::shared(device),
        )
    }
    /// Like [`Renderer::new`], sharing an existing [`SharedGpuScene`].
    pub fn with_gpu_scene(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        scene_gpu: SharedGpuScene,
    ) -> Self {
        Self::with_trusted_shader_and_scene(device, format, shadow_size, SHADER, scene_gpu)
    }
    /// Supply a custom WGSL shader matching [`scene_contract`]. The module is validated by `wgpu`.
    /// Callers who want contract checking first can compile via [`Self::with_compiled_shader`].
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
        Ok(Self::with_shader(
            device,
            format,
            shadow_size,
            &compiled.wgsl,
        ))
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
        Ok(Self::with_shader(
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
        Ok(Self::with_shader(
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
        Self::from_shader_module(device, format, shadow_size, &shader, scene_gpu)
    }
    /// Build a renderer from the build-time validated default `scene.glsl` shader (unchecked fast path).
    pub fn with_trusted_shader_and_scene(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        source: &str,
        scene_gpu: SharedGpuScene,
    ) -> Self {
        // SAFETY: Build-time Naga-validated `scene.glsl` shader matching `scene_contract()`.
        let shader = unsafe { create_trusted_shader_module(device, Some("vela scene"), source) };
        Self::from_shader_module(device, format, shadow_size, &shader, scene_gpu)
    }
    /// Shared constructor wiring pipelines, uniforms, shadow resources, and bind groups for `shader`.
    pub fn from_shader_module(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        shader: &w::ShaderModule,
        scene_gpu: SharedGpuScene,
    ) -> Self {
        let main = pipeline(device, shader, Some(format));
        let shadow = pipeline(device, shader, None);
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
            list: RenderList::new(),
            shadow_list: RenderList::new(),
            shadow_cache: ForwardShadowCache::default(),
            shadow_extract: ShadowExtractOptions::default(),
            #[cfg(feature = "clouds")]
            cloud: None,
            #[cfg(feature = "forward-ao")]
            forward_ao: None,
            #[cfg(feature = "forward-ao")]
            forward_ao_pass: None,
            depth: None,
            shadows: false,
            shadow_size,
            shadow_bias: 0.0008,
            time_seconds: 0.,
        }
    }
    /// Attach an externally owned [`SharedGpuScene`] (for sharing with `LightingPipeline`).
    pub fn share_gpu_scene(&mut self, scene_gpu: SharedGpuScene) {
        self.scene_gpu = scene_gpu;
        self.bound_instances = u64::MAX;
        self.shadow_cache.invalidate();
    }
    /// Retained reverse-Z depth texture view of the last [`Renderer::render`].
    pub fn depth_view(&self) -> Option<&w::TextureView> {
        self.depth.as_ref().map(|(view, _)| view)
    }
    /// Enable or disable shadow-map caching in [`Renderer::render`].
    pub fn set_shadow_cache(&mut self, enabled: bool) -> &mut Self {
        self.shadow_cache.enabled = enabled;
        if !enabled {
            self.shadow_cache.invalidate();
        }
        self
    }
    /// Update the explicit caller caster revision for [`ForwardShadowCache`].
    pub fn set_shadow_caster_revision(&mut self, revision: u64) -> &mut Self {
        self.shadow_cache.caster_revision = revision;
        self
    }
    /// Force the next [`Renderer::render`] frame to rebuild and re-draw the shadow map.
    pub fn invalidate_shadow_cache(&mut self) -> &mut Self {
        self.shadow_cache.invalidate();
        self
    }
    /// Inspect shadow-cache state and hit/miss counters.
    pub fn shadow_cache(&self) -> &ForwardShadowCache {
        &self.shadow_cache
    }
    /// Configure light-space shadow LOD / texel-radius filtering for [`Renderer::render`].
    pub fn set_shadow_extract(&mut self, options: ShadowExtractOptions) -> &mut Self {
        if self.shadow_extract != options {
            self.shadow_extract = options;
            self.shadow_cache.invalidate();
        }
        self
    }
    /// Enable or disable the opt-in screen-space contact-shadow / ambient-occlusion pass.
    #[cfg(feature = "forward-ao")]
    pub fn set_forward_ao(
        &mut self,
        options: Option<super::forward_ao::ForwardAoOptions>,
    ) -> &mut Self {
        self.forward_ao = options;
        self
    }
    /// Draw the scene into `target` as `camera` sees it and submit, like three.js
    /// `renderer.render(scene, camera)`: world matrices are updated, lights come from
    /// [`crate::lights`] (the first visible [`DirectionalLight`] in ascending slot order drives
    /// the directional sun and shadow pass), the clear color is `scene.background`, directional
    /// shadows run automatically when that primary sun has `cast_shadow = true` and
    /// `shadow_size > 1`, and [`crate::cloud::SphereCloud`] objects render lazily in the same pass.
    pub fn render(
        &mut self,
        queue: &w::Queue,
        scene: &mut Scene,
        camera: Object,
        target: &w::TextureView,
    ) -> Result<(), RenderError> {
        self.render_with_hooks(queue, scene, camera, target, (None, None))
    }
    /// Like [`Renderer::render`], invoking `hook` inside the opaque render pass right after
    /// [`Renderer::draw_opaque`] and before clouds / blended draws (ideal for custom depth-`Equal`
    /// receivers or overlays sharing the scene depth buffer and uniforms).
    pub fn render_with_opaque_hook<F>(
        &mut self,
        queue: &w::Queue,
        scene: &mut Scene,
        camera: Object,
        target: &w::TextureView,
        mut hook: F,
    ) -> Result<(), RenderError>
    where
        F: FnMut(&mut w::RenderPass<'_>, &OpaqueHookContext<'_>),
    {
        self.render_with_hooks(queue, scene, camera, target, (Some(&mut hook), None))
    }
    /// Like [`Renderer::render`], invoking `hook` on the command encoder right after the opaque
    /// pass completes and before clouds / blended draws, with read-only access to the retained
    /// forward depth view (ideal for world-space weather/contact passes without a G-buffer).
    pub fn render_with_post_opaque_hook<F>(
        &mut self,
        queue: &w::Queue,
        scene: &mut Scene,
        camera: Object,
        target: &w::TextureView,
        mut hook: F,
    ) -> Result<(), RenderError>
    where
        F: FnMut(&mut w::CommandEncoder, &PostOpaqueHookContext<'_>),
    {
        self.render_with_hooks(queue, scene, camera, target, (None, Some(&mut hook)))
    }

    pub fn current_material_shadow_revision(&self) -> u64 {
        #[cfg(feature = "pbr")]
        if let Some(pbr) = &self.pbr {
            return pbr.shadow_revision;
        }
        0
    }

    pub fn render_with_hooks(
        &mut self,
        queue: &w::Queue,
        scene: &mut Scene,
        camera: Object,
        target: &w::TextureView,
        mut hooks: super::pipelines::RenderHooks<'_>,
    ) -> Result<(), RenderError> {
        let size = target.texture().size();
        let extent = [size.width, size.height];
        let mut list = std::mem::take(&mut self.list);
        let mut shadow_list = std::mem::take(&mut self.shadow_list);
        let mut prepared = list
            .capture(scene, camera, size.width, size.height)
            .map_err(RenderError::from);
        let light = if prepared.is_ok() {
            Light::from_scene(scene)
        } else {
            Light::BLACK
        };
        let mut draw_shadow_pass = false;
        if prepared.is_ok() {
            let mat_rev = self.current_material_shadow_revision();
            let sun_opt = DirectionalLight::primary_from_scene(scene).map(|(_, sun)| sun);
            let want_shadow = sun_opt.is_some_and(|sun| {
                sun.cast_shadow && self.shadow_size > 1 && light.radiance.max_element() > 0.0
            });
            let shadow_frame = if want_shadow && let Some(sun) = sun_opt {
                let bounds_key_match = self.shadow_cache.bounds_valid
                    && self.shadow_cache.table_id == list.table.id
                    && self.shadow_cache.caster_version == list.table.caster_version
                    && self.shadow_cache.mesh_epoch == list.mesh_epoch
                    && self.shadow_cache.instanced_epoch == list.instanced_epoch;
                let bounds = if bounds_key_match {
                    Some((self.shadow_cache.bounds_min, self.shadow_cache.bounds_max))
                } else {
                    table_scene_bounds(&list.table)
                };
                if let Some((min_pt, max_pt)) = bounds {
                    self.shadow_cache.bounds_valid = true;
                    self.shadow_cache.bounds_min = min_pt;
                    self.shadow_cache.bounds_max = max_pt;
                } else {
                    self.shadow_cache.bounds_valid = false;
                }
                let frustum = bounds.and_then(|(min_pt, max_pt)| {
                    compute_auto_shadow_frustum_from_bounds(
                        min_pt,
                        max_pt,
                        light.direction,
                        sun.shadow_extent,
                        self.shadow_size,
                    )
                });
                if let Some(frustum) = frustum {
                    let cache_hit = self.shadow_cache.enabled
                        && self.shadow_cache.valid
                        && bounds_key_match
                        && self.shadow_cache.material_revision == mat_rev
                        && self.shadow_cache.cached_caster_revision
                            == self.shadow_cache.caster_revision
                        && self.shadow_cache.shadow_size == self.shadow_size
                        && mat4_bits_eq(self.shadow_cache.shadow_vp, frustum.shadow_vp);
                    if cache_hit {
                        self.shadow_cache.hits = self.shadow_cache.hits.wrapping_add(1);
                        ShadowFrame::Cached {
                            shadow_vp: self.shadow_cache.shadow_vp,
                            texel_per_w: self.shadow_cache.shadow_texel_per_w,
                        }
                    } else {
                        let mut opts = self.shadow_extract;
                        if opts.texel_size <= 0.0 && opts.min_texel_radius > 0.0 {
                            opts.texel_size = frustum.texel;
                        }
                        let extracted = shadow_list
                            .extract_casters_from_table_with(
                                scene,
                                &list.table,
                                frustum.light_world,
                                frustum.projection,
                                (frustum.near, frustum.far),
                                opts,
                            )
                            .is_ok()
                            && (!shadow_list.rows().is_empty()
                                || !shadow_list.instances().is_empty());
                        if extracted {
                            draw_shadow_pass = true;
                            self.shadow_cache.valid = self.shadow_cache.enabled;
                            self.shadow_cache.table_id = list.table.id;
                            self.shadow_cache.caster_version = list.table.caster_version;
                            self.shadow_cache.mesh_epoch = list.mesh_epoch;
                            self.shadow_cache.instanced_epoch = list.instanced_epoch;
                            self.shadow_cache.material_revision = mat_rev;
                            self.shadow_cache.cached_caster_revision =
                                self.shadow_cache.caster_revision;
                            self.shadow_cache.shadow_vp = frustum.shadow_vp;
                            self.shadow_cache.shadow_texel_per_w = frustum.texel_per_w;
                            self.shadow_cache.shadow_size = self.shadow_size;
                            self.shadow_cache.misses = self.shadow_cache.misses.wrapping_add(1);
                            ShadowFrame::Render(&shadow_list)
                        } else {
                            self.shadow_cache.valid = false;
                            ShadowFrame::None
                        }
                    }
                } else {
                    self.shadow_cache.valid = false;
                    ShadowFrame::None
                }
            } else {
                self.shadow_cache.valid = false;
                ShadowFrame::None
            };
            prepared = self
                .prepare_frame(queue, &list, light, shadow_frame, true)
                .map_err(RenderError::from);
        }
        self.list = list;
        self.shadow_list = shadow_list;
        prepared?;
        if self.depth.as_ref().is_none_or(|(_, made)| *made != extent) {
            let view = depth_texture(&self.device, size.width, size.height);
            self.depth = Some((view, extent));
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut gpu = lock_scene(&self.scene_gpu);
            gpu.instances.flush_scatter(&mut encoder);
        }
        #[cfg(feature = "clouds")]
        let has_clouds = self.list.has_clouds();
        #[cfg(feature = "clouds")]
        if has_clouds {
            let cloud = self
                .cloud
                .get_or_insert_with(|| CloudRenderer::new(&self.device, self.surface_format));
            cloud.time_seconds = self.time_seconds;
            cloud.encode(
                queue,
                &mut encoder,
                CloudEncode {
                    list: &self.list,
                    light,
                    width: size.width,
                    height: size.height,
                },
            )?;
        } else if let Some(cloud) = &mut self.cloud {
            cloud.active_batches = 0;
        }
        if draw_shadow_pass {
            self.draw_shadows(&mut encoder);
        }
        #[cfg(feature = "forward-ao")]
        let run_ao = self
            .forward_ao
            .filter(|o| o.strength > 0.0 || o.contact_strength > 0.0);
        #[cfg(feature = "forward-ao")]
        if run_ao.is_some() {
            self.forward_ao_pass.get_or_insert_with(|| {
                super::forward_ao::ForwardAoPass::new(&self.device, self.surface_format)
            });
        }
        #[cfg(feature = "forward-ao")]
        let split_after_opaque = run_ao.is_some() || hooks.1.is_some();
        #[cfg(not(feature = "forward-ao"))]
        let split_after_opaque = hooks.1.is_some();

        #[cfg(feature = "pbr")]
        let has_blended = self
            .pbr
            .as_deref()
            .is_some_and(|pbr| !pbr.blended.is_empty());
        #[cfg(not(feature = "pbr"))]
        let has_blended = false;
        #[cfg(feature = "clouds")]
        let has_late_draws = has_clouds || has_blended;
        #[cfg(not(feature = "clouds"))]
        let has_late_draws = has_blended;

        if let Some((depth, _)) = &self.depth {
            {
                let mut pass = begin_pass(&mut encoder, target, depth, scene.background);
                self.draw_opaque(&mut pass);
                if let Some(opaque_hook) = hooks.0.as_mut() {
                    let ctx = OpaqueHookContext {
                        device: &self.device,
                        queue,
                        list: &self.list,
                        light,
                        target_size: extent,
                        uniform: &self.uniform,
                        group: &self.group,
                        shadow_map: &self.map,
                        shadow_sampler: &self.sampler,
                        color: &self.color,
                        scene_gpu: &self.scene_gpu,
                    };
                    opaque_hook(&mut pass, &ctx);
                }
                if !split_after_opaque {
                    #[cfg(feature = "clouds")]
                    if has_clouds && let Some(cloud) = &self.cloud {
                        cloud.draw(&mut pass);
                    }
                    #[cfg(feature = "pbr")]
                    self.draw_blended(&mut pass);
                }
            }
            if split_after_opaque {
                #[cfg(feature = "forward-ao")]
                if let (Some(options), Some(ao_pass)) = (run_ao, &self.forward_ao_pass) {
                    ao_pass.encode(super::forward_ao::ForwardAoDraw {
                        device: &self.device,
                        queue,
                        encoder: &mut encoder,
                        target,
                        depth,
                        size: extent,
                        view: self.list.view,
                        projection: self.list.projection,
                        sun_dir: light.direction,
                        options,
                    });
                }
                if let Some(post_hook) = hooks.1.as_mut() {
                    let ctx = PostOpaqueHookContext {
                        device: &self.device,
                        queue,
                        target,
                        depth,
                        list: &self.list,
                        light,
                        target_size: extent,
                        uniform: &self.uniform,
                        group: &self.group,
                        scene_gpu: &self.scene_gpu,
                    };
                    post_hook(&mut encoder, &ctx);
                }
                #[cfg(any(feature = "clouds", feature = "pbr"))]
                if has_late_draws {
                    let mut pass = begin_pass_load(&mut encoder, target, depth);
                    #[cfg(feature = "clouds")]
                    if has_clouds && let Some(cloud) = &self.cloud {
                        cloud.draw(&mut pass);
                    }
                    #[cfg(feature = "pbr")]
                    self.draw_blended(&mut pass);
                }
                #[cfg(not(any(feature = "clouds", feature = "pbr")))]
                let _ = has_late_draws;
            }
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
    /// Upload one frame while reusing the previously rendered shadow map with `shadow_vp` and
    /// `texel_per_w`, skipping caster upload and `draw_shadows`.
    pub fn prepare_with_cached_shadow(
        &mut self,
        queue: &w::Queue,
        view: &RenderList,
        light: Light,
        shadow_vp: Mat4,
        texel_per_w: f32,
    ) -> Result<(), BufferTooLarge> {
        self.prepare_frame(
            queue,
            view,
            light,
            ShadowFrame::Cached {
                shadow_vp,
                texel_per_w,
            },
            false,
        )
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
        let shadow_frame = match shadow {
            Some(s) => ShadowFrame::Render(s),
            None => ShadowFrame::None,
        };
        self.prepare_frame(queue, view, light, shadow_frame, allow_scatter)
    }

    pub fn prepare_frame(
        &mut self,
        queue: &w::Queue,
        view: &RenderList,
        light: Light,
        shadow: ShadowFrame<'_>,
        allow_scatter: bool,
    ) -> Result<(), BufferTooLarge> {
        // A light view extracted from another scene state has rows of another table.
        let shadow = match shadow {
            ShadowFrame::Render(s)
                if (s.scene_id, s.graph_epoch, s.mesh_epoch, s.instanced_epoch)
                    == (
                        view.scene_id,
                        view.graph_epoch,
                        view.mesh_epoch,
                        view.instanced_epoch,
                    ) =>
            {
                ShadowFrame::Render(s)
            }
            ShadowFrame::Render(_) | ShadowFrame::None => ShadowFrame::None,
            ShadowFrame::Cached {
                shadow_vp,
                texel_per_w,
            } => ShadowFrame::Cached {
                shadow_vp,
                texel_per_w,
            },
        };
        let shared = self.scene_gpu.clone();
        let mut gpu = lock_scene(&shared);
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
            textures.sync(
                &self.device,
                queue,
                &self.main,
                #[cfg(feature = "instance-uv-phase")]
                self.surface_format,
                &view.table,
            );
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
        self.shadows = !matches!(shadow, ShadowFrame::None);
        if let ShadowFrame::Render(s) = shadow {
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
        drop(gpu);
        #[cfg(feature = "pbr")]
        if let Some(pbr) = &mut self.pbr
            && !pbr.blended.is_empty()
        {
            pbr.ensure_blend_pipeline(&self.device, self.surface_format);
        }
        let mut data = [[0_f32; 4]; 14];
        data[..4].copy_from_slice(&view.view_projection().to_cols_array_2d());
        let (shadow_mat, shadow_texel_per_w) = match shadow {
            ShadowFrame::None => (Mat4::IDENTITY, 0.0),
            ShadowFrame::Render(s) => {
                let p = s.projection_matrix();
                let scale = p.x_axis.x.abs().min(p.y_axis.y.abs()).max(1e-6);
                (
                    s.view_projection(),
                    2.0 / (scale * self.shadow_size.max(1) as f32),
                )
            }
            ShadowFrame::Cached {
                shadow_vp,
                texel_per_w,
            } => (shadow_vp, texel_per_w),
        };
        data[4..8].copy_from_slice(&shadow_mat.to_cols_array_2d());
        data[8] = view.eye().extend(self.time_seconds).to_array();
        if let Some(dir) = view.parallel() {
            data[9] = dir.extend(1.).to_array()
        }
        data[10] = light
            .direction
            .normalize_or_zero()
            .extend(self.shadow_bias)
            .to_array();
        data[11] = light
            .radiance
            .extend(if self.shadows { 1. } else { 0. })
            .to_array();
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
        #[cfg(all(feature = "pbr", feature = "instance-uv-phase"))]
        let pbr_phase = self
            .pbr
            .as_deref()
            .and_then(|pbr| pbr.phase_main_pipeline());
        #[cfg(not(all(feature = "pbr", feature = "instance-uv-phase")))]
        let pbr_phase: Option<&w::RenderPipeline> = None;
        #[cfg(all(feature = "textures", feature = "instance-uv-phase"))]
        let tex_phase = self
            .textures
            .as_ref()
            .and_then(|tex| tex.phase_main_pipeline());
        #[cfg(not(all(feature = "textures", feature = "instance-uv-phase")))]
        let tex_phase: Option<&w::RenderPipeline> = None;
        let main_pipe = pbr_phase.or(tex_phase).unwrap_or(&self.main);
        pass.set_pipeline(main_pipe);
        pass.set_bind_group(0, &self.group, &[]);
        let gpu = lock_scene(&self.scene_gpu);
        #[cfg(feature = "textures")]
        if let (Some(textures), Some(uvs)) = (&self.textures, &gpu.pool.uvs) {
            pass.set_bind_group(1, &textures.group, &[]);
            pass.set_vertex_buffer(2, uvs.slice(..));
        }
        #[cfg(feature = "pbr")]
        if let Some(pbr) = &self.pbr {
            pbr.bind_color_pass(pass, &gpu.pool);
        }
        self.color.draw(pass, &gpu.pool);
    }
}
