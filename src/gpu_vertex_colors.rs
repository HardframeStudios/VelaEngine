//! Optional linear vertex tint for the built-in opaque forward shaders.
use super::{
    GeometryPool, GpuScene, Renderer, ScenePipelineSpec, bind_groups, scene_pipeline_streams,
    textures::TextureBindings, wgpu as w,
};
use crate::{
    geometry::{Data, Geometry},
    shader::{FAST_PIPELINE_OPTIONS, create_checked_shader_module},
};
use std::{collections::HashMap, sync::Weak};

pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/scene_vc.wgsl"));
pub const TEXTURED_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/scene_textured_vc.wgsl"));

pub fn colors(geometry: &Geometry) -> Option<&[[f32; 4]]> {
    let stream = geometry.colors()?;
    #[cfg(feature = "virtual-geometry")]
    if geometry.dag().is_some() {
        static WARNING: std::sync::Once = std::sync::Once::new();
        WARNING.call_once(|| {
            eprintln!("Vela: ClusterDag does not support COLOR_0; using white vertex colors")
        });
        return None;
    }
    Some(stream)
}

pub fn pack_color([r, g, b, a]: [f32; 4]) -> [u8; 4] {
    let byte = |v: f32| (v.clamp(0., 1.) * 255.).round() as u8;
    let srgb = |v: f32| {
        byte(if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1. / 2.4) - 0.055
        })
    };
    [srgb(r), srgb(g), srgb(b), byte(a)]
}

/// Created only for a draw list with colors. Automatic layouts require fresh
/// groups for the variant even though their resources are identical.
pub struct ColorPass {
    pub pipeline: w::RenderPipeline,
    pub group: w::BindGroup,
    pub maps: Option<w::BindGroup>,
    pub stream: w::Buffer,
    pub vertices: w::Buffer,
    pub instances: w::Buffer,
    pub ids: Option<w::Buffer>,
    pub vertex_moves: Option<u64>,
    pub owners: HashMap<usize, (Weak<Data>, u32)>,
}

impl ColorPass {
    pub fn new(renderer: &Renderer, gpu: &GpuScene) -> Self {
        let device = &renderer.device;
        let textured = renderer.textures.is_some();
        let source = if textured { TEXTURED_SHADER } else { SHADER };
        let shader = create_checked_shader_module(device, Some("vela vertex colors"), source);
        let pipeline = scene_pipeline_streams::<true>(
            device,
            &shader,
            ScenePipelineSpec {
                format: Some(renderer.surface_format),
                textured,
                layout: None,
                blend: None,
                vertex_options: FAST_PIPELINE_OPTIONS,
                fragment_options: FAST_PIPELINE_OPTIONS,
                depth_compare: w::CompareFunction::Greater,
                depth_write: None,
            },
        );
        let (group, _) = bind_groups(
            device,
            (&pipeline, &renderer.shadow),
            (&renderer.uniform, &gpu.instances.buffer),
            (&renderer.map, &renderer.sampler),
        );
        let maps = renderer
            .textures
            .as_ref()
            .map(|t| TextureBindings::bind(device, &pipeline, &t.maps, &t.ids));
        Self {
            pipeline,
            group,
            maps,
            stream: GeometryPool::make_buffer(
                device,
                "vela sRGB8 + A8",
                gpu.pool.vertex_capacity * 4,
                w::BufferUsages::VERTEX | w::BufferUsages::COPY_DST,
            ),
            vertices: gpu.pool.vertices.clone(),
            instances: gpu.instances.buffer.clone(),
            ids: renderer.textures.as_ref().map(|t| t.ids.clone()),
            vertex_moves: None,
            owners: HashMap::with_capacity(gpu.pool.slots.len()),
        }
    }

    /// Keep the same base vertices as the pool, including white slots in mixed scenes.
    pub fn sync(&mut self, queue: &w::Queue, pool: &GeometryPool) {
        if self.vertex_moves == Some(pool.vertex_moves) {
            return;
        }
        self.owners.retain(|_, (owner, _)| owner.strong_count() > 0);
        for (&key, slot) in &pool.slots {
            if slot.index_count == 0
                || self
                    .owners
                    .get(&key)
                    .is_some_and(|(_, base)| *base == slot.base_vertex)
            {
                continue;
            }
            let Some(data) = slot.owner.upgrade() else {
                continue;
            };
            let Some(size) = w::BufferSize::new(u64::from(slot.vertex_count) * 4) else {
                continue;
            };
            let Some(mut dst) =
                queue.write_buffer_with(&self.stream, u64::from(slot.base_vertex) * 4, size)
            else {
                return;
            };
            if let Some(colors) = colors(&Geometry(data)) {
                dst.slice(..)
                    .into_chunks::<4>()
                    .0
                    .write_iter(colors.iter().copied().map(pack_color));
            } else {
                dst.slice(..).fill(255);
            }
            self.owners
                .insert(key, (slot.owner.clone(), slot.base_vertex));
        }
        self.vertex_moves = Some(pool.vertex_moves);
    }

    pub fn bind(&self, pass: &mut w::RenderPass<'_>, pool: &GeometryPool) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        if let (Some(maps), Some(uvs)) = (&self.maps, &pool.uvs) {
            pass.set_bind_group(1, maps, &[]);
            pass.set_vertex_buffer(2, uvs.slice(..));
        }
        pass.set_vertex_buffer(2 + u32::from(self.maps.is_some()), self.stream.slice(..));
    }
}

impl Renderer {
    pub fn with_builtin_colors(mut self) -> Self {
        self.builtin_colors = true;
        self
    }

    pub fn prepare_colors(&mut self, queue: &w::Queue, gpu: &GpuScene) {
        if !self.color.has_vertex_colors {
            self.vertex_colors = None;
            return;
        }
        if self.vertex_colors.as_ref().is_none_or(|pass| {
            pass.vertices != gpu.pool.vertices
                || pass.instances != gpu.instances.buffer
                || pass.ids.as_ref() != self.textures.as_ref().map(|t| &t.ids)
        }) {
            self.vertex_colors = Some(Box::new(ColorPass::new(self, gpu)));
        }
        if let Some(pass) = &mut self.vertex_colors {
            pass.sync(queue, &gpu.pool);
        }
    }
}
