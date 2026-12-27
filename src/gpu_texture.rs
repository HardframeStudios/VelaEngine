//! Portable array sampling for the built-in forward renderer. The group is
//! constant across draws; the packed instance row selects the layer, not the batch.
use super::{
    GeometryPool, GpuScene, Renderer, SharedGpuScene, contract_pipelines, pipeline,
    pipeline_with_uv, wgpu as w,
};
use crate::{
    geometry::Geometry,
    shader::{CompiledShader, ShaderError, create_checked_shader_module, scene_textured_contract},
    texture::Texture,
    view::InstanceTable,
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

    pub fn sync(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        main: &w::RenderPipeline,
        table: &InstanceTable,
    ) {
        let stamp = (
            table.scene_id,
            table.mesh_epoch,
            table.instanced_epoch,
            table.len(),
        );
        if self.stamp == Some(stamp) {
            return;
        }
        let bytes = table.len() as u64 * 4;
        if bytes > self.ids.size() {
            self.ids =
                GeometryPool::storage_buffer(device, "vela map IDs", bytes.next_power_of_two());
            self.group = Self::bind(device, main, &self.maps, &self.ids);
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
                        .kind_of(row)
                        .key
                        .base_map
                        .filter(|&i| i < layers)
                        .map_or(0, |i| i + 1)
                        .to_ne_bytes()
                }));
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
        Self::with_textured_shader(device, format, shadow_size, maps, scene_gpu, &shader)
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
        let main = pipeline_with_uv(device, shader, Some(format), true);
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
        });
        renderer
    }
}
