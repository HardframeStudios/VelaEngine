//! Fixed-capacity GPU emitters. Compute updates the instance stream in place;
//! one uniform upload per emitter and no readback, sorting or CPU simulation.
use wgpu as w;
pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/particles.wgsl"));
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ParticleBlendMode {
    /// Additive Gaussian glow billboards (`One + One`).
    #[default]
    Additive,
    /// Alpha-blended lit opaque/wet droplets (`SrcAlpha / OneMinusSrcAlpha`, `ColorWrites::COLOR`
    /// to preserve `hdr_view` alpha for `mip-blur`).
    AlphaLit,
}

pub struct Pipeline {
    pub compute: w::ComputePipeline,
    pub draw: w::RenderPipeline,
}
impl Pipeline {
    /// Additive billboards, optionally depth-tested against reverse-Z opaque geometry.
    pub fn new(
        device: &w::Device,
        format: w::TextureFormat,
        depth: Option<w::TextureFormat>,
    ) -> Self {
        Self::new_with_mode(device, format, depth, ParticleBlendMode::Additive)
    }

    /// Billboards with selectable [`ParticleBlendMode`] (`Additive` glow or `AlphaLit` wet droplets).
    pub fn new_with_mode(
        device: &w::Device,
        format: w::TextureFormat,
        depth: Option<w::TextureFormat>,
        mode: ParticleBlendMode,
    ) -> Self {
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("particles"),
            source: w::ShaderSource::Wgsl(SHADER.into()),
        });
        let compute = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: Some("particle simulation"),
            layout: None,
            module: &module,
            entry_point: Some("simulate"),
            compilation_options: Default::default(),
            cache: vela_shader::pipeline_cache!(device),
        });
        let (blend, entry_point, write_mask) = match mode {
            ParticleBlendMode::Additive => (
                w::BlendState {
                    color: w::BlendComponent {
                        src_factor: w::BlendFactor::One,
                        dst_factor: w::BlendFactor::One,
                        operation: w::BlendOperation::Add,
                    },
                    alpha: w::BlendComponent {
                        src_factor: w::BlendFactor::Zero,
                        dst_factor: w::BlendFactor::One,
                        operation: w::BlendOperation::Add,
                    },
                },
                "spark",
                w::ColorWrites::ALL,
            ),
            ParticleBlendMode::AlphaLit => (
                w::BlendState::ALPHA_BLENDING,
                "alpha_lit",
                w::ColorWrites::COLOR,
            ),
        };
        let draw = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("particle billboards"),
            layout: None,
            vertex: w::VertexState {
                module: &module,
                entry_point: Some("billboard"),
                compilation_options: Default::default(),
                buffers: &[Some(w::VertexBufferLayout {
                    array_stride: 32,
                    step_mode: w::VertexStepMode::Instance,
                    attributes: &w::vertex_attr_array![0=>Float32x4],
                })],
            },
            fragment: Some(w::FragmentState {
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                targets: &[Some(w::ColorTargetState {
                    format,
                    blend: Some(blend),
                    write_mask,
                })],
            }),
            primitive: w::PrimitiveState {
                topology: w::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            multisample: Default::default(),
            depth_stencil: depth.map(|format| w::DepthStencilState {
                format,
                depth_write_enabled: Some(false),
                depth_compare: Some(w::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            cache: vela_shader::pipeline_cache!(device),
            multiview_mask: None,
        });
        Self { compute, draw }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Emitter {
    pub origin: [f32; 3],
    pub half_extent: [f32; 3],
    pub velocity: [f32; 3],
    pub spread: f32,
    pub gravity: f32,
    pub lifetime: f32,
    pub color: [f32; 3],
    pub radius: f32,
    pub emitting: bool,
}
pub struct Particles {
    pub count: u32,
    pub states: w::Buffer,
    pub frame: w::Buffer,
    pub update_group: w::BindGroup,
    pub draw_group: w::BindGroup,
    pub emitter: Emitter,
}
impl Particles {
    pub fn new(
        device: &w::Device,
        pipeline: &Pipeline,
        count: u32,
        emitter: Emitter,
    ) -> Option<Self> {
        if count == 0
            || count > 1 << 24
            || count.div_ceil(64) > device.limits().max_compute_workgroups_per_dimension
            || u64::from(count) * 32 > device.limits().max_storage_buffer_binding_size
        {
            return None;
        }
        let buffer = |size, usage| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some("particles"),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let frame = buffer(144, w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST);
        let states = buffer(
            u64::from(count) * 32,
            w::BufferUsages::STORAGE
                | w::BufferUsages::VERTEX
                | w::BufferUsages::COPY_DST
                | w::BufferUsages::COPY_SRC,
        );
        let entries = [
            w::BindGroupEntry {
                binding: 0,
                resource: frame.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: states.as_entire_binding(),
            },
        ];
        let group = |layout, n| {
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("particles"),
                layout: &layout,
                entries: &entries[..n],
            })
        };
        let update_group = group(pipeline.compute.get_bind_group_layout(0), 2);
        let draw_group = group(pipeline.draw.get_bind_group_layout(0), 1);
        Some(Self {
            count,
            states,
            frame,
            update_group,
            draw_group,
            emitter,
        })
    }
    /// Discard old world-space particles on a cut or floating-origin reset.
    pub fn reset(&self, encoder: &mut w::CommandEncoder) {
        encoder.clear_buffer(&self.states, 0, None);
    }
    /// Submit before updating the same emitter again. `clip` is column-major.
    pub fn simulate(
        &self,
        pipeline: &Pipeline,
        queue: &w::Queue,
        pass: &mut w::ComputePass<'_>,
        clip: [[f32; 4]; 4],
        aspect: f32,
        dt: f32,
    ) {
        let e = self.emitter;
        let v = |[x, y, z]: [f32; 3], w| [x, y, z, w];
        let frame = [
            clip[0],
            clip[1],
            clip[2],
            clip[3],
            v(e.origin, dt.max(0.)),
            v(e.half_extent, e.lifetime.max(1e-4)),
            v(e.velocity, e.spread),
            v(e.color, e.radius),
            [
                e.gravity,
                aspect.max(1e-4),
                self.count as f32,
                u8::from(e.emitting) as f32,
            ],
        ];
        queue.write_buffer(&self.frame, 0, bytemuck::cast_slice(&frame));
        pass.set_pipeline(&pipeline.compute);
        pass.set_bind_group(0, &self.update_group, &[]);
        pass.dispatch_workgroups(self.count.div_ceil(64), 1, 1);
    }
    pub fn draw(&self, pipeline: &Pipeline, pass: &mut w::RenderPass<'_>) {
        pass.set_pipeline(&pipeline.draw);
        pass.set_bind_group(0, &self.draw_group, &[]);
        pass.set_vertex_buffer(0, self.states.slice(..));
        pass.draw(0..4, 0..self.count);
    }
}
