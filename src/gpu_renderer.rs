//! Core single-pass GPU [`Renderer`] and render-pass helpers.

use super::{
    BufferTooLarge, DEPTH_FORMAT, GpuScene, ROW_ATTRIBUTES, RenderError, SHADER, SharedGpuScene,
    Stream, VERTEX_ATTRIBUTES, lock_scene, wgpu as w,
};
#[cfg(feature = "clouds")]
use super::{CloudEncode, CloudRenderer};
use crate::{
    geometry::Vertex,
    lights::DirectionalLight,
    scene::{Object, Scene},
    shader::{
        CompiledShader, FAST_PIPELINE_OPTIONS, NodeMaterial, ShaderError,
        create_checked_shader_module, create_trusted_shader_module, scene_contract,
    },
    view::{Camera, InstanceTable, Light, RenderList},
};
use glam::{Affine3A, Mat4, Vec3};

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
    /// Lazily constructed sphere-cloud renderer used when [`Renderer::render`] sees [`crate::cloud::SphereCloud`]s.
    #[cfg(feature = "clouds")]
    pub cloud: Option<CloudRenderer>,
    /// Depth target of [`Renderer::render`] and the size it was created for.
    pub depth: Option<(w::TextureView, [u32; 2])>,
    /// Whether the last `prepare` received a light view.
    pub shadows: bool,
    /// Dimension of the square light depth texture in texels.
    pub shadow_size: u32,
    /// Reverse-Z depth offset, a share of the depth of the light view. `frame.sun.w` holds it
    /// times [`RenderList::bias_scale`]. Zero is a valid bias: shadows are switched by
    /// `frame.radiance.w`, not by this value.
    pub shadow_bias: f32,
    /// Render-layer bitmask of meshes allowed to cast shadows (default `u32::MAX`), as
    /// `CascadeConfig::shadow_layers` of `LightingPipeline`. The camera's layers do not matter,
    /// so a mesh hidden from it by layers still casts. Set this to the camera's layers for the
    /// default of three.js, where only what the camera sees casts.
    pub shadow_layers: u32,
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
            let options = pbr.options();
            pbr.blend_pipeline.get_or_insert_with(|| {
                scene_pipeline(
                    &self.device,
                    &pbr.shader,
                    Some(self.surface_format),
                    true,
                    Some(&pbr.layout),
                    true,
                    options,
                )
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
    /// Construct a renderer sharing an existing [`SharedGpuScene`] with another renderer.
    pub fn with_gpu_scene(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        scene_gpu: SharedGpuScene,
    ) -> Self {
        Self::with_trusted_shader_and_scene(device, format, shadow_size, SHADER, scene_gpu)
    }
    /// Supply a compiled WGSL shader matching [`scene_contract`] (runs with safe bounds checks).
    /// The text is not validated first, so a mistake in it panics inside `wgpu`;
    /// [`CompiledShader::from_wgsl`] with [`Self::with_compiled_shader`] returns an error instead.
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
            #[cfg(feature = "clouds")]
            cloud: None,
            depth: None,
            shadows: false,
            shadow_size,
            shadow_bias: 0.0008,
            shadow_layers: u32::MAX,
            time_seconds: 0.,
        }
    }
    /// Attach an externally owned [`SharedGpuScene`] (for sharing with `LightingPipeline`).
    pub fn share_gpu_scene(&mut self, scene_gpu: SharedGpuScene) {
        self.scene_gpu = scene_gpu;
        self.bound_instances = u64::MAX;
    }
    /// Draw the scene into `target` as `camera` sees it and submit, like three.js
    /// `renderer.render(scene, camera)`: world matrices are updated, lights come from
    /// [`crate::lights`], the clear color is `scene.background`, directional shadows run
    /// automatically when the primary [`DirectionalLight`] has `cast_shadow = true` and
    /// `shadow_size > 1`, and [`crate::cloud::SphereCloud`] objects render lazily in the same pass.
    pub fn render(
        &mut self,
        queue: &w::Queue,
        scene: &mut Scene,
        camera: Object,
        target: &w::TextureView,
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
        if prepared.is_ok() {
            let use_shadow = DirectionalLight::primary_from_scene(scene).is_some_and(|(_, sun)| {
                sun.cast_shadow
                    && self.shadow_size > 1
                    && light.radiance.max_element() > 0.0
                    && build_auto_shadow_view(
                        &mut shadow_list,
                        scene,
                        &list,
                        light.direction,
                        sun.shadow_extent,
                        self.shadow_size,
                        self.shadow_layers,
                    )
            });
            let shadow_ref = use_shadow.then_some(&shadow_list);
            prepared = self
                .prepare_with_mode(queue, &list, light, shadow_ref, true)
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
        self.draw_shadows(&mut encoder);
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
        self.shadows = shadow.is_some();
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
        drop(gpu);
        #[cfg(feature = "pbr")]
        if let Some(pbr) = &mut self.pbr
            && !pbr.blended.is_empty()
        {
            pbr.ensure_blend_pipeline(&self.device, self.surface_format);
        }
        let mut data = [[0_f32; 4]; 14];
        data[..4].copy_from_slice(&view.view_projection().to_cols_array_2d());
        data[4..8].copy_from_slice(
            &shadow
                .map_or(Mat4::IDENTITY, RenderList::view_projection)
                .to_cols_array_2d(),
        );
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
        let shadow_texel_per_w = shadow.map_or(0.0, |s| {
            let p = s.projection_matrix();
            let scale = p.x_axis.x.abs().min(p.y_axis.y.abs()).max(1e-6);
            2.0 / (scale * self.shadow_size.max(1) as f32)
        });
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
        let main_pipe = self
            .pbr
            .as_deref()
            .and_then(|pbr| pbr.phase_main_pipeline())
            .unwrap_or(&self.main);
        #[cfg(not(all(feature = "pbr", feature = "instance-uv-phase")))]
        let main_pipe = &self.main;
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
            pbr.bind_pass(pass, &gpu.pool);
        }
        self.color.draw(pass, &gpu.pool);
    }
}

/// Corners of the box around the rows of `table` that `keep` accepts. The test is a type of its
/// own, so that a pass over all rows costs nothing for it.
pub fn world_box(table: &InstanceTable, keep: impl Fn(usize) -> bool) -> (Vec3, Vec3) {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for i in 0..table.len() {
        if !table.cx[i].is_finite() || !keep(i) {
            continue;
        }
        let c = Vec3::new(table.cx[i], table.cy[i], table.cz[i]);
        let h = Vec3::new(table.hx[i], table.hy[i], table.hz[i]);
        lo = lo.min(c - h);
        hi = hi.max(c + h);
    }
    (lo, hi)
}

/// How far down the light, from `center`, the part of a box lies that shadows of width
/// `radius` around `center` can reach; `None` if they pass it.
pub fn shadow_reach(
    (lo, hi): (Vec3, Vec3),
    center: Vec3,
    radius: f32,
    [right, up, dir]: [Vec3; 3],
) -> Option<f32> {
    // Points under the shadow map are `center - t * dir` give or take `side`. Every axis
    // bounds `t` as it does for a ray against a box.
    let side = radius * (right.abs() + up.abs());
    let (mut first, mut last) = (0.0_f32, f32::INFINITY);
    for axis in 0..3 {
        let (near, far) = (
            center[axis] - side[axis] - hi[axis],
            center[axis] + side[axis] - lo[axis],
        );
        if dir[axis].abs() < 1e-6 {
            if near > 0.0 || far < 0.0 {
                return None;
            }
            continue;
        }
        let (a, b) = (near / dir[axis], far / dir[axis]);
        first = first.max(a.min(b));
        last = last.min(a.max(b));
    }
    (first <= last && last.is_finite()).then_some(last)
}

/// Fit a texel-snapped orthographic shadow frustum around the meshes of `main_list.table` on
/// `shadow_layers` and extract the casters among them. Meshes on other layers do not widen it;
/// it only grows down the light to those below the casters that the view of `main_list` sees.
/// `prepare` then scales the bias by [`RenderList::bias_scale`]; do so where you use your own.
pub fn build_auto_shadow_view(
    shadow_list: &mut RenderList,
    scene: &Scene,
    main_list: &RenderList,
    dir: Vec3,
    shadow_extent: f32,
    shadow_size: u32,
    shadow_layers: u32,
) -> bool {
    let table = &main_list.table;
    // Rows only need a look at their kind if some kind is left out. The first one is blank.
    let mut kinds = table.kinds.kinds.iter().skip(1);
    let mixed = kinds.any(|kind| kind.layers & shadow_layers == 0);
    let (min_pt, max_pt) = if mixed {
        world_box(table, |row| table.kind_of(row).layers & shadow_layers != 0)
    } else {
        world_box(table, |_| true)
    };
    // Without any row the box is inside out and infinite.
    if !min_pt.is_finite() || !max_pt.is_finite() {
        return false;
    }
    let center = 0.5 * (min_pt + max_pt);
    let radius = if shadow_extent > 0.0 {
        shadow_extent.max(0.25)
    } else {
        ((0.5 * (max_pt - min_pt)).length() * 1.05).max(0.5)
    };
    let dir = dir.normalize_or(Vec3::Y);
    let up_ref = if dir.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
    let right = up_ref.cross(dir).normalize();
    let up = dir.cross(right);
    let texel = (2.0 * radius) / (shadow_size.max(1) as f32);
    let snapped_center = right * ((center.dot(right) / texel).round() * texel)
        + up * ((center.dot(up) / texel).round() * texel)
        + dir * center.dot(dir);
    let near = 0.1_f32;
    let above = radius * 2.0 + 1.0;
    let mut below = above;
    if mixed {
        for i in 0..table.len() {
            let layers = table.kind_of(i).layers;
            if layers & shadow_layers != 0 || layers & main_list.layers == 0 {
                continue;
            }
            let c = Vec3::new(table.cx[i], table.cy[i], table.cz[i]);
            let h = Vec3::new(table.hx[i], table.hy[i], table.hz[i]);
            if c.is_finite()
                && let Some(reach) =
                    shadow_reach((c - h, c + h), snapped_center, radius, [right, up, dir])
            {
                // The lookup is offset along the normal by a texel or so.
                below = below.max(reach + 0.1 * radius);
            }
        }
    }
    let far = above + below;
    let eye = snapped_center + dir * above;
    let light_world = Affine3A::from_cols(right.into(), up.into(), dir.into(), eye.into());
    let Ok(proj) = Camera::orthographic(radius * 2.0, near, far).projection_matrix(1.0) else {
        return false;
    };
    let extracted = shadow_list
        .extract_casters_from_table(scene, table, light_world, proj, (near, far), shadow_layers)
        .is_ok();
    // A receiver far below must not move the shadows of the casters on each other.
    shadow_list.bias_depth = (below > above).then_some(2.0 * above - near);
    extracted && (!shadow_list.rows().is_empty() || !shadow_list.instances().is_empty())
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

pub fn depth_texture(device: &w::Device, width: u32, height: u32) -> w::TextureView {
    device
        .create_texture(&w::TextureDescriptor {
            label: Some("vela depth"),
            size: w::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

pub fn depth_attachment(view: &w::TextureView) -> w::RenderPassDepthStencilAttachment<'_> {
    w::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(w::Operations {
            load: w::LoadOp::Clear(0.),
            store: w::StoreOp::Store,
        }),
        stencil_ops: None,
    }
}

/// Convenience for a standalone frame. The returned pass is still yours to extend.
pub fn begin_pass<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
) -> w::RenderPass<'a> {
    begin_pass_timed(encoder, target, depth, clear, None)
}

/// Like `begin_pass`, with native pass-boundary timestamps.
pub fn begin_pass_timed<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
    timestamp_writes: Option<w::RenderPassTimestampWrites<'_>>,
) -> w::RenderPass<'a> {
    begin_pass_opts(
        encoder,
        target,
        depth,
        clear,
        timestamp_writes,
        w::StoreOp::Store,
    )
}

/// TBDR-friendly pass that discards transient depth after rendering (avoids DRAM writeback).
pub fn begin_pass_fast<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
    timestamp_writes: Option<w::RenderPassTimestampWrites<'_>>,
) -> w::RenderPass<'a> {
    begin_pass_opts(
        encoder,
        target,
        depth,
        clear,
        timestamp_writes,
        w::StoreOp::Discard,
    )
}

pub fn begin_pass_opts<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
    timestamp_writes: Option<w::RenderPassTimestampWrites<'_>>,
    depth_store: w::StoreOp,
) -> w::RenderPass<'a> {
    let color = w::Color {
        r: clear.x as f64,
        g: clear.y as f64,
        b: clear.z as f64,
        a: 1.,
    };
    encoder.begin_render_pass(&w::RenderPassDescriptor {
        label: Some("vela color"),
        timestamp_writes,
        color_attachments: &[Some(w::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: w::Operations {
                load: w::LoadOp::Clear(color),
                store: w::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(w::Operations {
                load: w::LoadOp::Clear(0.),
                store: depth_store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    })
}

/// The opaque pipeline for a color format, or the depth-only shadow pipeline for `None`.
pub fn pipeline(
    device: &w::Device,
    shader: &w::ShaderModule,
    format: Option<w::TextureFormat>,
) -> w::RenderPipeline {
    pipeline_with_uv(device, shader, format, false)
}

pub fn pipeline_with_uv(
    device: &w::Device,
    shader: &w::ShaderModule,
    format: Option<w::TextureFormat>,
    textured: bool,
) -> w::RenderPipeline {
    scene_pipeline(
        device,
        shader,
        format,
        textured,
        None,
        false,
        FAST_PIPELINE_OPTIONS,
    )
}

/// Parameters for [`scene_pipeline_with`], supporting optional vertex/fragment override
/// constants and custom blend states (e.g. premultiplied forward glass or UV phase).
pub struct ScenePipelineSpec<'a> {
    pub format: Option<w::TextureFormat>,
    pub textured: bool,
    pub layout: Option<&'a w::PipelineLayout>,
    pub blend: Option<w::BlendState>,
    pub vertex_options: w::PipelineCompilationOptions<'static>,
    pub fragment_options: w::PipelineCompilationOptions<'static>,
}

/// Build a forward scene or shadow pipeline from a typed [`ScenePipelineSpec`].
pub fn scene_pipeline_with(
    device: &w::Device,
    shader: &w::ShaderModule,
    spec: ScenePipelineSpec<'_>,
) -> w::RenderPipeline {
    let is_blend = spec.blend.is_some();
    let targets = [spec.format.map(|format| w::ColorTargetState {
        format,
        blend: spec.blend,
        write_mask: w::ColorWrites::ALL,
    })];
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some(if is_blend {
            "vela blend"
        } else {
            "vela opaque"
        }),
        layout: spec.layout,
        vertex: w::VertexState {
            module: shader,
            entry_point: Some(if spec.format.is_some() {
                "vertex"
            } else {
                "depth"
            }),
            compilation_options: spec.vertex_options,
            buffers: &[
                Some(w::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as u64,
                    step_mode: w::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRIBUTES,
                }),
                Some(w::VertexBufferLayout {
                    array_stride: 4,
                    step_mode: w::VertexStepMode::Instance,
                    attributes: &ROW_ATTRIBUTES,
                }),
                Some(w::VertexBufferLayout {
                    array_stride: 8,
                    step_mode: w::VertexStepMode::Vertex,
                    attributes: &w::vertex_attr_array![3 => Float32x2],
                }),
            ][..if spec.textured { 3 } else { 2 }],
        },
        primitive: Default::default(),
        depth_stencil: Some(w::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(!is_blend),
            depth_compare: Some(w::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: (spec.format.is_some() || (spec.textured && spec.layout.is_some())).then_some(
            w::FragmentState {
                module: shader,
                entry_point: Some(if spec.format.is_some() {
                    "fragment"
                } else {
                    "coverage"
                }),
                compilation_options: spec.fragment_options,
                targets: if spec.format.is_some() { &targets } else { &[] },
            },
        ),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}

/// Explicit layouts let the PBR coverage, opaque and blend passes share the
/// same material group. The legacy shaders retain automatic layout inference.
pub fn scene_pipeline(
    device: &w::Device,
    shader: &w::ShaderModule,
    format: Option<w::TextureFormat>,
    textured: bool,
    layout: Option<&w::PipelineLayout>,
    blend: bool,
    options: w::PipelineCompilationOptions<'static>,
) -> w::RenderPipeline {
    scene_pipeline_with(
        device,
        shader,
        ScenePipelineSpec {
            format,
            textured,
            layout,
            blend: blend.then_some(w::BlendState::ALPHA_BLENDING),
            vertex_options: FAST_PIPELINE_OPTIONS,
            fragment_options: options,
        },
    )
}

/// Select a cross-platform surface present mode (`Fifo` with vsync, `Immediate`/`Mailbox`/`AutoNoVsync` unlocked).
pub fn pick_present_mode(modes: &[w::PresentMode], vsync: bool) -> w::PresentMode {
    if vsync {
        if modes.contains(&w::PresentMode::Fifo) {
            return w::PresentMode::Fifo;
        }
    } else {
        for pref in [
            w::PresentMode::Immediate,
            w::PresentMode::Mailbox,
            w::PresentMode::AutoNoVsync,
        ] {
            if modes.contains(&pref) {
                return pref;
            }
        }
    }
    modes.first().copied().unwrap_or(w::PresentMode::Fifo)
}
