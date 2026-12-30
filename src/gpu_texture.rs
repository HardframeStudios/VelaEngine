//! Portable array sampling for the built-in forward renderer. The group is
//! constant across draws; the packed instance row selects the layer, not the batch.
use super::{
    GeometryPool, GpuScene, Renderer, SharedGpuScene, pipeline, pipeline_with_uv, wgpu as w,
};
use crate::{
    geometry::Geometry, shader::create_checked_shader_module, texture::Texture, view::InstanceTable,
};

pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/scene_textured.wgsl"));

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
    pub phase_main: Option<w::RenderPipeline>,
    #[cfg(feature = "instance-uv-phase")]
    pub uv_phase_active: bool,
}

impl TextureBindings {
    pub fn bind(
        device: &w::Device,
        main: &w::RenderPipeline,
        maps: &Texture,
        ids: &w::Buffer,
        #[cfg(feature = "instance-uv-phase")] uv_phases: Option<&w::Buffer>,
        #[cfg(feature = "instance-uv-phase")] supports_uv_phase: bool,
    ) -> w::BindGroup {
        let mut entries = Vec::with_capacity(4);
        entries.push(w::BindGroupEntry {
            binding: 0,
            resource: w::BindingResource::TextureView(&maps.view),
        });
        entries.push(w::BindGroupEntry {
            binding: 1,
            resource: w::BindingResource::Sampler(&maps.sampler),
        });
        entries.push(w::BindGroupEntry {
            binding: 2,
            resource: ids.as_entire_binding(),
        });
        #[cfg(feature = "instance-uv-phase")]
        if supports_uv_phase {
            entries.push(w::BindGroupEntry {
                binding: 21,
                resource: uv_phases.unwrap_or(ids).as_entire_binding(),
            });
        }
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela base maps"),
            layout: &main.get_bind_group_layout(1),
            entries: &entries,
        })
    }

    #[cfg(feature = "instance-uv-phase")]
    pub fn phase_main_pipeline(&self) -> Option<&w::RenderPipeline> {
        self.uv_phase_active
            .then_some(self.phase_main.as_ref())
            .flatten()
    }

    pub fn sync(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        main: &w::RenderPipeline,
        #[cfg(feature = "instance-uv-phase")] format: w::TextureFormat,
        table: &InstanceTable,
    ) {
        let stamp = (
            table.scene_id,
            table.mesh_epoch,
            table.instanced_epoch,
            table.len(),
        );
        #[cfg(feature = "instance-uv-phase")]
        let want_phase = self.supports_uv_phase && !table.uv_phases.is_empty();
        #[cfg(feature = "instance-uv-phase")]
        if self.stamp == Some(stamp) && self.uv_phase_active == want_phase {
            return;
        }
        #[cfg(not(feature = "instance-uv-phase"))]
        if self.stamp == Some(stamp) {
            return;
        }
        let bytes = table.len() as u64 * 4;
        let mut rebind = false;
        if bytes > self.ids.size() {
            self.ids =
                GeometryPool::storage_buffer(device, "vela map IDs", bytes.next_power_of_two());
            rebind = true;
        }
        if let Some(size) = w::BufferSize::new(bytes)
            && let Some(mut dst) = queue.write_buffer_with(&self.ids, 0, size)
        {
            let layers = self.maps.texture.depth_or_array_layers();
            // Zero is the untinted-by-texture identity; GPU IDs are one-based.
            dst.slice(..)
                .into_chunks::<4>()
                .0
                .write_iter((0..table.len()).map(|row| {
                    table
                        .kind_of(row)
                        .key
                        .base_map
                        .filter(|&i| i < layers)
                        .map_or(0, |i| i + 1)
                        .to_ne_bytes()
                }));
        }
        #[cfg(feature = "instance-uv-phase")]
        {
            self.uv_phase_active = want_phase;
            if want_phase {
                let pbytes = (table.uv_phases.len() as u64 * 4).max(4);
                let need_alloc = self.uv_phases.as_ref().is_none_or(|b| b.size() < pbytes);
                if need_alloc {
                    self.uv_phases = Some(GeometryPool::storage_buffer(
                        device,
                        "vela textured uv phases",
                        pbytes.next_power_of_two(),
                    ));
                    rebind = true;
                }
                if let Some(buf) = &self.uv_phases {
                    queue.write_buffer(buf, 0, bytemuck::cast_slice(&table.uv_phases));
                }
                if self.phase_main.is_none()
                    && let Some(shader) = &self.shader
                {
                    let phase_opts = w::PipelineCompilationOptions {
                        constants: &[("101", 1.0)],
                        zero_initialize_workgroup_memory: false,
                    };
                    self.phase_main = Some(super::scene_pipeline_with(
                        device,
                        shader,
                        super::ScenePipelineSpec {
                            format: Some(format),
                            textured: true,
                            layout: self.layout.as_ref(),
                            blend: None,
                            vertex_options: phase_opts,
                            fragment_options: crate::shader::FAST_PIPELINE_OPTIONS,
                            depth_compare: None,
                            depth_write: None,
                        },
                    ));
                }
            }
        }
        if rebind {
            self.group = Self::bind(
                device,
                main,
                &self.maps,
                &self.ids,
                #[cfg(feature = "instance-uv-phase")]
                self.uv_phases.as_ref(),
                #[cfg(feature = "instance-uv-phase")]
                self.supports_uv_phase,
            );
        }
        self.stamp = Some(stamp);
    }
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
        let shader = create_checked_shader_module(device, Some("vela textured scene"), SHADER);
        Self::with_textured_shader_inner(
            device,
            format,
            shadow_size,
            maps,
            scene_gpu,
            &shader,
            #[cfg(feature = "instance-uv-phase")]
            true,
        )
    }

    /// A custom module matching `scene_textured_contract`, sharing the base-map
    /// array, row bindings and geometry pool used by the built-in material.
    pub fn with_textured_shader(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        maps: Texture,
        scene_gpu: SharedGpuScene,
        shader: &w::ShaderModule,
    ) -> Self {
        Self::with_textured_shader_inner(
            device,
            format,
            shadow_size,
            maps,
            scene_gpu,
            shader,
            #[cfg(feature = "instance-uv-phase")]
            false,
        )
    }

    pub fn with_textured_shader_inner(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        maps: Texture,
        scene_gpu: SharedGpuScene,
        shader: &w::ShaderModule,
        #[cfg(feature = "instance-uv-phase")] supports_uv_phase: bool,
    ) -> Self {
        #[cfg(feature = "instance-uv-phase")]
        let layout = supports_uv_phase.then(|| {
            let contract = crate::shader::scene_textured_builtin_contract();
            let frame = crate::shader::bind_group_layout_from_contract(
                device,
                &contract,
                0,
                Some("vela textured frame"),
            );
            let maps_layout = crate::shader::bind_group_layout_from_contract(
                device,
                &contract,
                1,
                Some("vela textured maps"),
            );
            device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela textured"),
                bind_group_layouts: &[Some(&frame), Some(&maps_layout)],
                immediate_size: 0,
            })
        });
        #[cfg(feature = "instance-uv-phase")]
        let main = if let Some(layout) = layout.as_ref() {
            super::scene_pipeline_with(
                device,
                shader,
                super::ScenePipelineSpec {
                    format: Some(format),
                    textured: true,
                    layout: Some(layout),
                    blend: None,
                    vertex_options: crate::shader::FAST_PIPELINE_OPTIONS,
                    fragment_options: crate::shader::FAST_PIPELINE_OPTIONS,
                    depth_compare: None,
                    depth_write: None,
                },
            )
        } else {
            pipeline_with_uv(device, shader, Some(format), true)
        };
        #[cfg(not(feature = "instance-uv-phase"))]
        let main = pipeline_with_uv(device, shader, Some(format), true);
        let shadow = pipeline(device, shader, None);
        let ids = GeometryPool::storage_buffer(device, "vela map IDs", 1024);
        let group = TextureBindings::bind(
            device,
            &main,
            &maps,
            &ids,
            #[cfg(feature = "instance-uv-phase")]
            None,
            #[cfg(feature = "instance-uv-phase")]
            supports_uv_phase,
        );
        let mut renderer =
            Self::from_pipelines(device, format, shadow_size, main, shadow, scene_gpu);
        renderer.textures = Some(TextureBindings {
            maps,
            ids,
            group,
            stamp: None,
            #[cfg(feature = "instance-uv-phase")]
            supports_uv_phase,
            #[cfg(feature = "instance-uv-phase")]
            shader: supports_uv_phase.then(|| shader.clone()),
            #[cfg(feature = "instance-uv-phase")]
            layout,
            #[cfg(feature = "instance-uv-phase")]
            uv_phases: None,
            #[cfg(feature = "instance-uv-phase")]
            phase_main: None,
            #[cfg(feature = "instance-uv-phase")]
            uv_phase_active: false,
        });
        renderer
    }
}
