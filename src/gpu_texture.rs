//! Portable array sampling for the built-in forward renderer. The group is
//! constant across draws; the packed instance row selects the layer, not the batch.
use super::{
    GeometryPool, GpuScene, Renderer, SharedGpuScene, pipeline, scene_pipeline, wgpu as w,
};
#[cfg(feature = "instance-uv-phase")]
use super::{ScenePipelineSpec, scene_pipeline_with};
#[cfg(feature = "instance-uv-phase")]
use crate::shader::scene_textured_builtin_contract;
use crate::shader::{
    FAST_PIPELINE_OPTIONS, ShaderContract, bind_group_layout_from_contract, scene_textured_contract,
};
use crate::{
    geometry::Geometry,
    shader::{CompiledShader, ShaderError, create_checked_shader_module, scene_textured_contract},
    texture::Texture,
    view::InstanceTable,
};

/// Three map bindings, suitable for [`Renderer::with_textured_shader`].
#[cfg(feature = "instance-uv-phase")]
pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/scene_textured_plain.wgsl"));
#[cfg(not(feature = "instance-uv-phase"))]
pub const SHADER: &str = BUILTIN_SHADER;

/// The built-in renderer also binds UV phases when enabled.
pub const BUILTIN_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/scene_textured.wgsl"));

#[cfg(feature = "instance-uv-phase")]
pub const TEXTURED_UV_PHASE_VERTEX_OPTIONS: w::PipelineCompilationOptions<'static> =
    w::PipelineCompilationOptions {
        constants: &[("101", 1.0)],
        zero_initialize_workgroup_memory: false,
    };

impl GeometryPool {
    pub fn uv_buffer(device: &w::Device, capacity: u64) -> w::Buffer {
        let usage = w::BufferUsages::VERTEX | w::BufferUsages::COPY_SRC | w::BufferUsages::COPY_DST;
        #[cfg(feature = "advanced-lighting")]
        let usage = usage | w::BufferUsages::STORAGE;
        Self::make_buffer(device, "vela UVs", capacity * 8, usage)
    }

    /// An untextured renderer can populate a shared pool first. Backfill its
    /// resident slots once, then keep both streams at identical vertex offsets.
    pub fn enable_uvs(&mut self, device: &w::Device, queue: &w::Queue) {
        if self.uvs.is_some() {
            return;
        }
        let buffer = Self::uv_buffer(device, self.vertex_capacity);
        for slot in self.slots.values() {
            if slot.index_count != 0
                && let Some(data) = slot.owner.upgrade()
            {
                Self::write_uvs(queue, &buffer, u64::from(slot.base_vertex), &Geometry(data));
            }
        }
        self.uvs = Some(buffer);
    }

    pub fn write_uvs(queue: &w::Queue, buffer: &w::Buffer, base: u64, geometry: &Geometry) {
        if let Some(uvs) = geometry.uvs() {
            queue.write_buffer(buffer, base * 8, bytemuck::cast_slice(uvs));
        } else if let Some(size) = w::BufferSize::new(geometry.vertices().len() as u64 * 8)
            && let Some(mut dst) = queue.write_buffer_with(buffer, base * 8, size)
        {
            // A reused slot may previously have had UVs.
            dst.slice(..).fill(0);
        }
    }
}

pub struct TextureBindings {
    pub maps: Texture,
    pub ids: w::Buffer,
    pub group: w::BindGroup,
    /// Transform changes don't affect the row-to-map association.
    pub stamp: Option<(u32, u64, u64, usize)>,
    #[cfg(feature = "instance-uv-phase")]
    pub supports_uv_phase: bool,
    #[cfg(feature = "instance-uv-phase")]
    pub shader: Option<w::ShaderModule>,
    #[cfg(feature = "instance-uv-phase")]
    pub layout: Option<w::PipelineLayout>,
    #[cfg(feature = "instance-uv-phase")]
    pub uv_phases: Option<w::Buffer>,
    #[cfg(feature = "instance-uv-phase")]
    pub has_uv_phases: bool,
    #[cfg(feature = "instance-uv-phase")]
    pub phase_main: Option<w::RenderPipeline>,
}

impl TextureBindings {
    pub fn bind(
        device: &w::Device,
        main: &w::RenderPipeline,
        maps: &Texture,
        ids: &w::Buffer,
    ) -> w::BindGroup {
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela base maps"),
            layout: &main.get_bind_group_layout(1),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(&maps.view),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::Sampler(&maps.sampler),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: ids.as_entire_binding(),
                },
            ],
        })
    }

    #[cfg(feature = "instance-uv-phase")]
    pub fn bind_with_phases(
        device: &w::Device,
        main: &w::RenderPipeline,
        maps: &Texture,
        ids: &w::Buffer,
        uv_phases: Option<&w::Buffer>,
    ) -> w::BindGroup {
        let phase_buf = uv_phases.unwrap_or(ids);
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela base maps"),
            layout: &main.get_bind_group_layout(1),
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(&maps.view),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::Sampler(&maps.sampler),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: ids.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 21,
                    resource: phase_buf.as_entire_binding(),
                },
            ],
        })
    }

    #[cfg(feature = "instance-uv-phase")]
    pub fn phase_main_pipeline(&self) -> Option<&w::RenderPipeline> {
        self.has_uv_phases
            .then_some(self.phase_main.as_ref())
            .flatten()
    }

    pub fn sync(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        main: &w::RenderPipeline,
        table: &InstanceTable,
    ) {
        let stamp = table.row_stamp();
        if self.stamp == Some(stamp) {
            return;
        }
        let bytes = table.len() as u64 * 4;
        if bytes > self.ids.size() {
            self.ids =
                GeometryPool::storage_buffer(device, "vela map IDs", bytes.next_power_of_two());
            #[cfg(feature = "instance-uv-phase")]
            if self.supports_uv_phase {
                self.group = Self::bind_with_phases(
                    device,
                    main,
                    &self.maps,
                    &self.ids,
                    self.uv_phases.as_ref(),
                );
            } else {
                self.group = Self::bind(device, main, &self.maps, &self.ids);
            }
            #[cfg(not(feature = "instance-uv-phase"))]
            {
                self.group = Self::bind(device, main, &self.maps, &self.ids);
            }
        }
        if let Some(size) = w::BufferSize::new(bytes) {
            let Some(mut dst) = queue.write_buffer_with(&self.ids, 0, size) else {
                return;
            };
            let layers = self.maps.texture.depth_or_array_layers();
            // Zero is the untinted-by-texture identity; GPU IDs are one-based.
            dst.slice(..)
                .into_chunks::<4>()
                .0
                .write_iter((0..table.len()).map(|row| {
                    table
                        .instance_material_id_at(row)
                        .or_else(|| table.kind_of(row).key.base_map)
                        .filter(|&i| i < layers)
                        .map_or(0, |i| i + 1)
                        .to_ne_bytes()
                }));
        }
        self.stamp = Some(stamp);
    }

    #[cfg(feature = "instance-uv-phase")]
    pub fn sync_with_format(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        main: &w::RenderPipeline,
        format: w::TextureFormat,
        table: &InstanceTable,
    ) {
        let stamp = (
            table.scene_id,
            table.mesh_epoch,
            table.instanced_epoch,
            table.len(),
        );
        let stale = self.stamp != Some(stamp);
        self.sync(device, queue, main, table);
        if !self.supports_uv_phase {
            return;
        }
        let active = !table.uv_phases.is_empty();
        let was_active = self.has_uv_phases;
        self.has_uv_phases = active;
        if !active {
            return;
        }
        let bytes = (table.uv_phases.len() as u64 * 4).max(4);
        let resized = self.uv_phases.as_ref().is_none_or(|b| bytes > b.size());
        if resized {
            self.uv_phases = Some(GeometryPool::storage_buffer(
                device,
                "vela textured UV phases",
                bytes.next_power_of_two().max(1024),
            ));
            self.group = Self::bind_with_phases(
                device,
                main,
                &self.maps,
                &self.ids,
                self.uv_phases.as_ref(),
            );
        }
        if (stale || resized || !was_active)
            && let Some(buf) = &self.uv_phases
        {
            queue.write_buffer(buf, 0, bytemuck::cast_slice(&table.uv_phases));
        }
        if self.phase_main.is_none()
            && let (Some(shader), Some(layout)) = (&self.shader, &self.layout)
        {
            self.phase_main = Some(scene_pipeline_with(
                device,
                shader,
                ScenePipelineSpec {
                    format: Some(format),
                    textured: true,
                    layout: Some(layout),
                    blend: None,
                    vertex_options: TEXTURED_UV_PHASE_VERTEX_OPTIONS,
                    fragment_options: FAST_PIPELINE_OPTIONS,
                    depth_compare: w::CompareFunction::Greater,
                    depth_write: None,
                },
            ));
        }
    }
}

pub fn textured_layout(device: &w::Device, contract: &ShaderContract) -> w::PipelineLayout {
    let frame = super::scene_frame_layout(device);
    let maps = bind_group_layout_from_contract(device, contract, 1, Some("vela base maps"));
    device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
        label: Some("vela textured scene"),
        bind_group_layouts: &[Some(&frame), Some(&maps)],
        immediate_size: 0,
    })
}

impl Renderer {
    /// Opt into base color mapping. Ordinary renderers retain the original
    /// vertex layout and shader, with no texture lookups or dummy bindings.
    pub fn with_textures(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        maps: Texture,
    ) -> Self {
        Self::with_textures_and_scene(device, format, shadow_size, maps, GpuScene::shared(device))
    }

    pub fn with_textures_and_scene(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        maps: Texture,
        scene_gpu: SharedGpuScene,
    ) -> Self {
        let shader =
            create_checked_shader_module(device, Some("vela textured scene"), BUILTIN_SHADER);
        #[cfg(feature = "instance-uv-phase")]
        {
            let layout = textured_layout(device, &scene_textured_builtin_contract());
            let main = scene_pipeline(
                device,
                &shader,
                Some(format),
                true,
                Some(&layout),
                false,
                FAST_PIPELINE_OPTIONS,
            );
            let shadow = pipeline(device, &shader, None);
            let ids = GeometryPool::storage_buffer(device, "vela map IDs", 1024);
            let group = TextureBindings::bind_with_phases(device, &main, &maps, &ids, None);
            let mut renderer =
                Self::from_pipelines(device, format, shadow_size, main, shadow, scene_gpu);
            renderer.textures = Some(TextureBindings {
                maps,
                ids,
                group,
                stamp: None,
                supports_uv_phase: true,
                shader: Some(shader),
                layout: Some(layout),
                uv_phases: None,
                has_uv_phases: false,
                phase_main: None,
            });
            #[cfg(feature = "vertex-colors")]
            let renderer = renderer.with_builtin_colors();
            renderer
        }
        #[cfg(not(feature = "instance-uv-phase"))]
        {
            let renderer =
                Self::with_textured_shader(device, format, shadow_size, maps, scene_gpu, &shader);
            #[cfg(feature = "vertex-colors")]
            let renderer = renderer.with_builtin_colors();
            renderer
        }
    }

    /// A custom module matching `scene_textured_contract`, sharing the base-map
    /// array, row bindings and geometry pool used by the built-in material. It must use every
    /// binding of the contract; [`Self::with_compiled_textured_shader`] does without.
    pub fn with_textured_shader(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        maps: Texture,
        scene_gpu: SharedGpuScene,
        shader: &w::ShaderModule,
    ) -> Self {
        let layout = textured_layout(device, &scene_textured_contract());
        let main = scene_pipeline(
            device,
            shader,
            Some(format),
            true,
            Some(&layout),
            false,
            FAST_PIPELINE_OPTIONS,
        );
        let shadow = pipeline(device, shader, None);
        Self::from_textured_pipelines(device, format, shadow_size, maps, scene_gpu, (main, shadow))
    }

    /// Like [`Self::with_textured_shader`], for a shader checked against
    /// `scene_textured_contract`. It may leave bindings of the contract unused.
    pub fn with_compiled_textured_shader(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        maps: Texture,
        scene_gpu: SharedGpuScene,
        compiled: &CompiledShader,
    ) -> Result<Self, ShaderError> {
        let contract = scene_textured_contract();
        contract.validate_wgsl(&compiled.wgsl)?;
        let label = Some("vela textured scene");
        let shader = create_checked_shader_module(device, label, &compiled.wgsl);
        let pipelines = contract_pipelines(device, &shader, format, &contract, true);
        Ok(Self::from_textured_pipelines(
            device,
            format,
            shadow_size,
            maps,
            scene_gpu,
            pipelines,
        ))
    }

    /// The opaque and the depth-only pipeline of a textured scene shader, with their resources.
    pub fn from_textured_pipelines(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        maps: Texture,
        scene_gpu: SharedGpuScene,
        (main, shadow): (w::RenderPipeline, w::RenderPipeline),
    ) -> Self {
        let ids = GeometryPool::storage_buffer(device, "vela map IDs", 1024);
        let group = TextureBindings::bind(device, &main, &maps, &ids);
        let mut renderer =
            Self::from_pipelines(device, format, shadow_size, main, shadow, scene_gpu);
        renderer.textures = Some(TextureBindings {
            maps,
            ids,
            group,
            stamp: None,
            #[cfg(feature = "instance-uv-phase")]
            supports_uv_phase: false,
            #[cfg(feature = "instance-uv-phase")]
            shader: None,
            #[cfg(feature = "instance-uv-phase")]
            layout: None,
            #[cfg(feature = "instance-uv-phase")]
            uv_phases: None,
            #[cfg(feature = "instance-uv-phase")]
            has_uv_phases: false,
            #[cfg(feature = "instance-uv-phase")]
            phase_main: None,
        });
        renderer
    }
}
