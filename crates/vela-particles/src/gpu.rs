//! Fixed-capacity GPU emitters. Compute updates the instance stream in place;
//! one uniform upload per emitter and no readback, sorting or CPU simulation.
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use vela_shader::{LazyCompute, LazyPipeline, LazyRender, PipelineSet};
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
    /// [`Self::AlphaLit`], and multiplies the alpha of the target by the light that gets through:
    /// for a scene color in linear HDR that TAA resolves. Set `PostProcessor::transparent` for
    /// each frame that draws any.
    AlphaLitMask,
}

pub struct Pipeline {
    pub compute: LazyCompute,
    pub draw: LazyRender,
    pub compute_layout: w::BindGroupLayout,
    pub draw_layout: w::BindGroupLayout,
}
impl Pipeline {
    pub fn pipelines(&self) -> PipelineSet {
        let mut set = PipelineSet::with_capacity(2);
        set.add(&self.compute).add(&self.draw);
        set
    }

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
        // Drawing reads the particles as vertices and binds the frame alone.
        let bindings = crate::contract::particles().bind_group_layout_entries(0);
        let layouts = |entries| {
            let group = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
                label: Some("particles"),
                entries,
            });
            let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("particles"),
                bind_group_layouts: &[Some(&group)],
                immediate_size: 0,
            });
            (group, layout)
        };
        let (compute_layout, compute_pass) = layouts(&bindings);
        let (draw_layout, draw_pass) = layouts(&bindings[..1]);
        let simulation = module.clone();
        let compute = LazyPipeline::new(device, move |device| {
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some("particle simulation"),
                layout: Some(&compute_pass),
                module: &simulation,
                entry_point: Some("simulate"),
                compilation_options: Default::default(),
                cache: vela_shader::pipeline_cache!(device),
            })
        })
        .ahead();
        let (blend, vertex, fragment, write_mask) = match mode {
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
                "billboard",
                "spark",
                w::ColorWrites::ALL,
            ),
            ParticleBlendMode::AlphaLit => (
                w::BlendState::ALPHA_BLENDING,
                "billboard_lit",
                "alpha_lit",
                w::ColorWrites::COLOR,
            ),
            ParticleBlendMode::AlphaLitMask => (
                w::BlendState {
                    color: w::BlendState::ALPHA_BLENDING.color,
                    alpha: w::BlendComponent {
                        src_factor: w::BlendFactor::Zero,
                        dst_factor: w::BlendFactor::OneMinusSrcAlpha,
                        operation: w::BlendOperation::Add,
                    },
                },
                "alpha_lit",
                w::ColorWrites::ALL,
            ),
        };
        let draw = LazyPipeline::new(device, move |device| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("particle billboards"),
                layout: Some(&draw_pass),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some(vertex),
                    compilation_options: Default::default(),
                    buffers: &[Some(w::VertexBufferLayout {
                        array_stride: 32,
                        step_mode: w::VertexStepMode::Instance,
                        attributes: &w::vertex_attr_array![0=>Float32x4],
                    })],
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some(fragment),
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
            })
        })
        .ahead();
        Self {
            compute,
            draw,
            compute_layout,
            draw_layout,
        }
    }
}
/// Seconds. The shortest [`Emitter::lifetime`] in use; a smaller one counts as this.
pub const MIN_LIFETIME: f32 = 1e-4;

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
    /// Seconds simulated since the emitter last ran with `emitting`, as the bits of an `f32`.
    /// Infinite while no particle lives: at first, after a reset, and once a pass has put the last
    /// one to rest. After writing `states` yourself store 0.
    pub idle: AtomicU32,
}
impl Particles {
    pub fn new(
        device: &w::Device,
        pipeline: &Pipeline,
        count: u32,
        emitter: Emitter,
    ) -> Option<Self> {
        let limits = device.limits();
        let max_bytes = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        if count == 0 || count > 1 << 24 || u64::from(count) * 32 > max_bytes {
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
        let group = |layout: &w::BindGroupLayout, n| {
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("particles"),
                layout,
                entries: &entries[..n],
            })
        };
        let update_group = group(&pipeline.compute_layout, 2);
        let draw_group = group(&pipeline.draw_layout, 1);
        Some(Self {
            count,
            states,
            frame,
            update_group,
            draw_group,
            emitter,
            idle: AtomicU32::new(f32::INFINITY.to_bits()),
        })
    }
    /// Whether no particle is left, or none was born since the start or a reset:
    /// [`Self::simulate`], until it is on again, and [`Self::draw`] then record nothing.
    pub fn all_dead(&self) -> bool {
        f32::from_bits(self.idle.load(Relaxed)) == f32::INFINITY
    }
    /// Discard old world-space particles on a cut or floating-origin reset.
    pub fn reset(&self, encoder: &mut w::CommandEncoder) {
        encoder.clear_buffer(&self.states, 0, None);
        self.idle.store(f32::INFINITY.to_bits(), Relaxed);
    }
    /// Submit before updating the same emitter again. `clip` is column-major.
    /// The call itself counts the time an emitter is off, not the frame that reaches the GPU:
    /// after dropping `pass` with its encoder store 0 in [`Self::idle`].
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
        if self.all_dead() && !e.emitting {
            return;
        }
        let (mut dt, lifetime) = (dt.max(0.), e.lifetime.max(MIN_LIFETIME));
        let mut idle = if e.emitting {
            0.
        } else {
            f32::from_bits(self.idle.load(Relaxed)) + dt
        };
        if idle >= lifetime {
            // The last pass. A whole lifetime ends every particle, however the GPU rounds its age.
            dt = dt.max(lifetime);
            idle = f32::INFINITY;
        }
        self.idle.store(idle.to_bits(), Relaxed);
        let v = |[x, y, z]: [f32; 3], w| [x, y, z, w];
        let frame = [
            clip[0],
            clip[1],
            clip[2],
            clip[3],
            v(e.origin, dt),
            v(e.half_extent, lifetime),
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
        vela_shader::dispatch::dispatch_threads(pass, self.count);
    }
    pub fn draw(&self, pipeline: &Pipeline, pass: &mut w::RenderPass<'_>) {
        if self.all_dead() {
            return;
        }
        pass.set_pipeline(&pipeline.draw);
        pass.set_bind_group(0, &self.draw_group, &[]);
        pass.set_vertex_buffer(0, self.states.slice(..));
        pass.draw(0..4, 0..self.count);
    }
}
