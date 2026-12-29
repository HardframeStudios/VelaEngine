//! Optional linear vertex tint for the built-in opaque forward shaders.
use super::{
    GeometryPool, GpuScene, Renderer, ScenePipelineSpec, scene_pipeline_streams, wgpu as w,
};
use crate::{
    geometry::{Data, Geometry},
    shader::create_checked_shader_module,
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

/// Indexed by base vertex, including the global indices of flat clusters.
pub struct ColorStream {
    pub buffer: w::Buffer,
    pub vertices: w::Buffer,
    pub vertex_moves: Option<u64>,
    pub owners: HashMap<usize, (Weak<Data>, u32)>,
}

impl ColorStream {
    pub fn new(device: &w::Device, pool: &GeometryPool) -> Self {
        Self {
            buffer: GeometryPool::make_buffer(
                device,
                "vela sRGB8 + A8",
                pool.vertex_capacity * 4,
                w::BufferUsages::VERTEX | w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
            ),
            vertices: pool.vertices.clone(),
            vertex_moves: None,
            owners: HashMap::with_capacity(pool.slots.len()),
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
                queue.write_buffer_with(&self.buffer, u64::from(slot.base_vertex) * 4, size)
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
}

/// The built-in variants share the ordinary frame and texture groups, including
/// group replacements made when the instance or map ID buffer grows.
pub struct ColorPass {
    pub shader: w::ShaderModule,
    pub layout: w::PipelineLayout,
    pub pipeline: Option<w::RenderPipeline>,
    #[cfg(feature = "instance-uv-phase")]
    pub phase: Option<w::RenderPipeline>,
    pub stream: ColorStream,
}

impl ColorPass {
    pub fn new(renderer: &Renderer, pool: &GeometryPool) -> Self {
        let device = &renderer.device;
        let textured = renderer.textures.is_some();
        let source = if textured { TEXTURED_SHADER } else { SHADER };
        let frame = renderer.main.get_bind_group_layout(0);
        let maps = textured.then(|| renderer.main.get_bind_group_layout(1));
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela vertex colors"),
            bind_group_layouts: &[Some(&frame), maps.as_ref()][..1 + usize::from(textured)],
            immediate_size: 0,
        });
        Self {
            shader: create_checked_shader_module(device, Some("vela vertex colors"), source),
            layout,
            pipeline: None,
            #[cfg(feature = "instance-uv-phase")]
            phase: None,
            stream: ColorStream::new(device, pool),
        }
    }
}

impl Renderer {
    pub fn with_builtin_colors(mut self) -> Self {
        self.builtin_colors = true;
        self
    }

    pub fn prepare_colors(&mut self, queue: &w::Queue, gpu: &GpuScene) {
        if !self.color.has_vertex_colors {
            return;
        }
        if self.vertex_colors.is_none() {
            self.vertex_colors = Some(Box::new(ColorPass::new(self, &gpu.pool)));
        }
        let Some(pass) = &mut self.vertex_colors else {
            return;
        };
        let spec = ScenePipelineSpec::opaque(Some(self.surface_format), self.textures.is_some())
            .with_layout(&pass.layout);
        let pipeline = &mut pass.pipeline;
        #[cfg(feature = "instance-uv-phase")]
        let (pipeline, spec) = if self.textures.as_ref().is_some_and(|t| t.has_uv_phases) {
            (
                &mut pass.phase,
                ScenePipelineSpec {
                    vertex_options: super::textures::TEXTURED_UV_PHASE_VERTEX_OPTIONS,
                    ..spec
                },
            )
        } else {
            (pipeline, spec)
        };
        pipeline.get_or_insert_with(|| {
            self.color_pipeline_builds += 1;
            scene_pipeline_streams::<true>(&self.device, &pass.shader, spec)
        });
        if pass.stream.vertices != gpu.pool.vertices {
            pass.stream = ColorStream::new(&self.device, &gpu.pool);
        }
        pass.stream.sync(queue, &gpu.pool);
    }

    /// Bind the matching variant and tint stream for an opaque draw.
    pub fn bind_colors(&self, pass: &mut w::RenderPass<'_>) -> bool {
        if !self.color.has_vertex_colors || !self.builtin_colors {
            return false;
        }
        let Some(colors) = &self.vertex_colors else {
            return false;
        };
        let pipeline = &colors.pipeline;
        #[cfg(feature = "instance-uv-phase")]
        let pipeline = if self.textures.as_ref().is_some_and(|t| t.has_uv_phases) {
            &colors.phase
        } else {
            pipeline
        };
        let Some(pipeline) = pipeline else {
            return false;
        };
        pass.set_pipeline(pipeline);
        pass.set_vertex_buffer(
            2 + u32::from(self.textures.is_some()),
            colors.stream.buffer.slice(..),
        );
        true
    }
}

#[cfg(any(feature = "csm", feature = "hdr"))]
impl crate::lighting::LightingPipeline {
    pub fn sync_vertex_colors(&mut self, queue: &w::Queue, pool: &GeometryPool) {
        if !self.color.has_vertex_colors {
            self.renderer.set_vertex_colors(None);
            return;
        }
        if self
            .color_stream
            .as_ref()
            .is_none_or(|s| s.vertices != pool.vertices)
        {
            self.color_stream = Some(Box::new(ColorStream::new(&self.renderer.device, pool)));
        }
        if let Some(stream) = &mut self.color_stream {
            stream.sync(queue, pool);
            self.renderer.set_vertex_colors(Some(&stream.buffer));
        }
    }
}
