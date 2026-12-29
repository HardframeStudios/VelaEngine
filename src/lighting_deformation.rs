//! Replay only newly deformed indexed draws against the opaque visibility pass.
//! A per-view dispatch watermark prevents stale motion on animation LOD holds.
use crate::{
    gpu::{SharedGpuScene, Stream, lock_scene, skinning::NEXT_DISPATCH},
    lighting::gpu::LitRenderer,
    shader::gpu_bridge::{LazyPipeline, LazyRender},
};
use std::sync::{OnceLock, atomic::Ordering};
use wgpu as w;

pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/deformation.wgsl"));

/// The pass that draws the motion of deformed meshes, and the layout of its inputs.
#[derive(Clone)]
pub struct DeformationPipeline {
    pub layout: w::BindGroupLayout,
    pub pipeline: LazyRender,
}

#[derive(Default)]
pub struct DeformationHistory {
    pub next: u64,
    pub pipeline: OnceLock<DeformationPipeline>,
    pub resources: Option<Resources>,
}
pub struct Resources {
    pub screen_generation: u64,
    pub instances: w::Buffer,
    pub group: w::BindGroup,
    pub target: w::TextureView,
}
impl DeformationPipeline {
    pub fn new(device: &w::Device) -> Self {
        let label = Some("deformation reprojection");
        let layout = crate::shader_contracts::deformation_contract()
            .create_bind_group_layout(device, 0, label);
        let pass = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = LazyPipeline::new(device, move |device| {
            let module = device.create_shader_module(w::ShaderModuleDescriptor {
                label,
                source: w::ShaderSource::Wgsl(SHADER.into()),
            });
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label,
                layout: Some(&pass),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some("deformation_vs"),
                    compilation_options: Default::default(),
                    buffers: &[
                        Some(w::VertexBufferLayout {
                            array_stride: 24,
                            step_mode: w::VertexStepMode::Vertex,
                            attributes: &w::vertex_attr_array![0=>Float32x3],
                        }),
                        Some(w::VertexBufferLayout {
                            array_stride: 16,
                            step_mode: w::VertexStepMode::Vertex,
                            attributes: &w::vertex_attr_array![1=>Float32x4],
                        }),
                        Some(w::VertexBufferLayout {
                            array_stride: 4,
                            step_mode: w::VertexStepMode::Instance,
                            attributes: &crate::gpu::ROW_ATTRIBUTES,
                        }),
                    ],
                },
                primitive: Default::default(),
                multisample: Default::default(),
                depth_stencil: Some(w::DepthStencilState {
                    format: crate::gpu::DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(w::CompareFunction::Equal),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some("deformation_fs"),
                    compilation_options: Default::default(),
                    targets: &[Some(w::TextureFormat::Rgba16Float.into())],
                }),
                multiview_mask: None,
                cache: vela_shader::pipeline_cache!(device),
            })
        });
        Self { layout, pipeline }
    }
}

impl DeformationHistory {
    pub fn pipeline(&self, device: &w::Device) -> &DeformationPipeline {
        self.pipeline
            .get_or_init(|| DeformationPipeline::new(device))
    }

    pub fn encode(
        &mut self,
        renderer: &LitRenderer,
        encoder: &mut w::CommandEncoder,
        shared: &SharedGpuScene,
        stream: &Stream,
        active: bool,
    ) -> Option<&w::TextureView> {
        self.encode_with_instances(renderer, encoder, shared, stream, None, active)
    }

    pub fn encode_with_instances(
        &mut self,
        renderer: &LitRenderer,
        encoder: &mut w::CommandEncoder,
        shared: &SharedGpuScene,
        stream: &Stream,
        pinned_instances: Option<&w::Buffer>,
        active: bool,
    ) -> Option<&w::TextureView> {
        let next = NEXT_DISPATCH.load(Ordering::Relaxed);
        let first = std::mem::replace(&mut self.next, next);
        if !active || next == first {
            return None;
        }
        let rows = stream.buffer.as_ref()?;
        let gpu = lock_scene(shared);
        let pool = &gpu.pool;
        let mut draws = stream
            .draws
            .iter()
            .filter_map(|draw| {
                let slot = pool.slot(draw.key)?;
                let positions = slot.deformation.get()?;
                (positions.revision.load(Ordering::Relaxed) >= first).then_some((
                    draw,
                    slot,
                    &positions.buffer,
                    positions.offset,
                ))
            })
            .peekable();
        draws.peek()?;
        let device = &renderer.device;
        let screen = &renderer.screen;
        let reprojection = self
            .pipeline
            .get_or_init(|| DeformationPipeline::new(device));
        let instances = pinned_instances.unwrap_or(&gpu.instances.buffer);
        if self
            .resources
            .as_ref()
            .is_some_and(|r| r.screen_generation != screen.generation || r.instances != *instances)
        {
            self.resources = None;
        }
        let resources = self.resources.get_or_insert_with(|| Resources {
            screen_generation: screen.generation,
            instances: instances.clone(),
            group: device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("deformation inputs"),
                layout: &reprojection.layout,
                entries: &[
                    w::BindGroupEntry {
                        binding: 0,
                        resource: renderer.prepass_uniform.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 1,
                        resource: instances.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 2,
                        resource: w::BindingResource::TextureView(&screen.vis_view),
                    },
                ],
            }),
            target: crate::post::graph::image(
                device,
                "deformation delta",
                [screen.width, screen.height],
                false,
            ),
        });
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("deformation reprojection"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &resources.target,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Clear(w::Color::TRANSPARENT),
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: renderer.depth_view(),
                depth_ops: None,
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&reprojection.pipeline);
        pass.set_bind_group(0, &resources.group, &[]);
        pass.set_vertex_buffer(2, rows.slice(..));
        pass.set_index_buffer(pool.indices.slice(..), w::IndexFormat::Uint32);
        for (draw, slot, previous, previous_offset) in draws {
            // Only the current stream is pooled; both use mesh-local indices.
            pass.set_vertex_buffer(0, pool.vertices.slice(u64::from(slot.base_vertex) * 24..));
            pass.set_vertex_buffer(1, previous.slice(previous_offset..));
            pass.draw_indexed(
                slot.first_index..slot.first_index + slot.index_count,
                0,
                draw.instances.clone(),
            );
        }
        Some(&resources.target)
    }
}
