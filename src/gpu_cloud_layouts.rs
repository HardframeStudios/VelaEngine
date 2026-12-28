//! Buffer, bind-group-layout, and pipeline factories for QAVR v3 [`crate::gpu::cloud::CloudRenderer`].

use crate::{
    cloud::{CloudInstance, Sphere},
    gpu::{DEPTH_FORMAT, wgpu as w},
    shader::{
        FAST_PIPELINE_OPTIONS, create_trusted_shader_module,
        gpu_bridge::{LazyCompute, LazyPipeline, LazyRender, PipelineSet},
    },
};

/// [`FAST_PIPELINE_OPTIONS`] for the splats that also write which instance a pixel belongs to.
pub const OWNER_PIPELINE_OPTIONS: w::PipelineCompilationOptions<'static> =
    w::PipelineCompilationOptions {
        constants: &[("103", 1.)],
        zero_initialize_workgroup_memory: false,
    };

#[derive(Clone)]
pub struct CloudPipelines {
    pub comp_bgl: w::BindGroupLayout,
    pub rend_bgl: w::BindGroupLayout,
    pub reset_pipe: LazyCompute,
    pub reset_batch_pipe: LazyCompute,
    pub classify_pipe: LazyCompute,
    pub prepare_pipe: LazyCompute,
    pub expand_pipe: LazyCompute,
    /// `expand_pipe` for [`crate::gpu::CloudRenderer::micro_owners`], with a visibility attachment.
    pub owners_pipe: Option<LazyCompute>,
    pub macro_pipe: LazyRender,
    pub micro_pipe: LazyRender,
    pub orbital_pipe: LazyRender,
}

impl CloudPipelines {
    pub fn all(&self) -> PipelineSet {
        self.frame(true)
    }

    /// What a frame draws with; `owners` if it has several clouds and a pass that needs motion.
    pub fn frame(&self, owners: bool) -> PipelineSet {
        let mut set = PipelineSet::with_capacity(9);
        set.add(&self.reset_pipe)
            .add(&self.reset_batch_pipe)
            .add(&self.classify_pipe)
            .add(&self.prepare_pipe)
            .add(&self.expand_pipe)
            .add(&self.macro_pipe)
            .add(&self.micro_pipe)
            .add(&self.orbital_pipe);
        if let Some(pipe) = self.owners_pipe.as_ref().filter(|_| owners) {
            set.add(pipe);
        }
        set
    }
}

pub fn create_cloud_pipelines(
    device: &w::Device,
    format: w::TextureFormat,
    comp_src: &str,
    rend_src: &str,
) -> CloudPipelines {
    cloud_pipelines(device, format, comp_src, rend_src, false)
}

pub fn cloud_pipelines(
    device: &w::Device,
    format: w::TextureFormat,
    comp_src: &str,
    rend_src: &str,
    motion: bool,
) -> CloudPipelines {
    let motion = cfg!(feature = "post") && motion;
    let visibility = motion.then(|| w::ColorTargetState::from(w::TextureFormat::Rg32Uint));
    let count = 1 + usize::from(motion);
    let opaque = [Some(format.into()), visibility];
    // SAFETY: Build-time Naga-validated `cloud_compute.glsl` and `cloud_render.glsl` matching their contracts.
    let comp_mod =
        unsafe { create_trusted_shader_module(device, Some("vela cloud compute"), comp_src) };
    let rend_mod =
        unsafe { create_trusted_shader_module(device, Some("vela cloud render"), rend_src) };

    let comp_bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("vela cloud comp bgl"),
        entries: &[
            buf_entry_dyn(
                0,
                w::ShaderStages::COMPUTE,
                w::BufferBindingType::Uniform,
                true,
            ),
            buf_entry(
                1,
                w::ShaderStages::COMPUTE,
                w::BufferBindingType::Storage { read_only: true },
            ),
            buf_entry(
                2,
                w::ShaderStages::COMPUTE,
                w::BufferBindingType::Storage { read_only: true },
            ),
            buf_entry(
                3,
                w::ShaderStages::COMPUTE,
                w::BufferBindingType::Storage { read_only: false },
            ),
            buf_entry(
                4,
                w::ShaderStages::COMPUTE,
                w::BufferBindingType::Storage { read_only: false },
            ),
            buf_entry(
                5,
                w::ShaderStages::COMPUTE,
                w::BufferBindingType::Storage { read_only: false },
            ),
            buf_entry(
                6,
                w::ShaderStages::COMPUTE,
                w::BufferBindingType::Storage { read_only: false },
            ),
            buf_entry(
                7,
                w::ShaderStages::COMPUTE,
                w::BufferBindingType::Storage { read_only: false },
            ),
        ],
    });
    let comp_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
        label: Some("vela cloud comp pl"),
        bind_group_layouts: &[Some(&comp_bgl)],
        immediate_size: 0,
    });
    let mk_comp = |label: &'static str, entry: &'static str, owners: bool| {
        let (layout, module) = (comp_pl.clone(), comp_mod.clone());
        LazyPipeline::new(device, move |device| {
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: if owners {
                    OWNER_PIPELINE_OPTIONS
                } else {
                    FAST_PIPELINE_OPTIONS
                },
                cache: vela_shader::pipeline_cache!(device),
            })
        })
    };
    let reset_pipe = mk_comp("vela cloud reset", "reset_frame", false);
    let reset_batch_pipe = mk_comp("vela cloud reset batch", "reset_batch_tiles", false);
    let classify_pipe = mk_comp("vela cloud classify", "classify_instances", false);
    let prepare_pipe = mk_comp("vela cloud prepare", "prepare_work_dispatch", false);
    let expand_pipe = mk_comp("vela cloud expand", "expand_cull_and_splat", false);
    let owners_pipe =
        motion.then(|| mk_comp("vela cloud expand owners", "expand_cull_and_splat", true));

    let rend_bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("vela cloud rend bgl"),
        entries: &[
            buf_entry(
                0,
                w::ShaderStages::VERTEX_FRAGMENT,
                w::BufferBindingType::Uniform,
            ),
            buf_entry(
                1,
                w::ShaderStages::VERTEX_FRAGMENT,
                w::BufferBindingType::Storage { read_only: true },
            ),
            buf_entry(
                2,
                w::ShaderStages::FRAGMENT,
                w::BufferBindingType::Storage { read_only: true },
            ),
            buf_entry(
                3,
                w::ShaderStages::VERTEX_FRAGMENT,
                w::BufferBindingType::Storage { read_only: true },
            ),
        ],
    });
    let rend_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
        label: Some("vela cloud rend pl"),
        bind_group_layouts: &[Some(&rend_bgl)],
        immediate_size: 0,
    });

    let macro_pipe = {
        let (layout, module, opaque) = (rend_pl.clone(), rend_mod.clone(), opaque.clone());
        LazyPipeline::new(device, move |device| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("vela cloud macro"),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some("macro_vs"),
                    compilation_options: FAST_PIPELINE_OPTIONS,
                    buffers: &[],
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some(if motion {
                        "macro_motion_fs"
                    } else {
                        "macro_fs"
                    }),
                    compilation_options: FAST_PIPELINE_OPTIONS,
                    targets: &opaque[..count],
                }),
                primitive: w::PrimitiveState {
                    topology: w::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: Some(w::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(w::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: vela_shader::pipeline_cache!(device),
            })
        })
    };

    let micro_pipe = {
        let (layout, module, opaque) = (rend_pl.clone(), rend_mod.clone(), opaque.clone());
        LazyPipeline::new(device, move |device| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("vela cloud micro"),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some("micro_vs"),
                    compilation_options: FAST_PIPELINE_OPTIONS,
                    buffers: &[],
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some(if motion {
                        "micro_motion_fs"
                    } else {
                        "micro_fs"
                    }),
                    compilation_options: FAST_PIPELINE_OPTIONS,
                    targets: &opaque[..count],
                }),
                primitive: Default::default(),
                depth_stencil: Some(w::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(w::CompareFunction::Greater),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: vela_shader::pipeline_cache!(device),
            })
        })
    };

    let orbital_pipe = {
        let (layout, module) = (rend_pl.clone(), rend_mod.clone());
        LazyPipeline::new(device, move |device| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("vela cloud orbital"),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some("orbital_vs"),
                    compilation_options: FAST_PIPELINE_OPTIONS,
                    buffers: &[],
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some("orbital_fs"),
                    compilation_options: FAST_PIPELINE_OPTIONS,
                    targets: &[
                        Some(w::ColorTargetState {
                            format,
                            blend: Some(w::BlendState {
                                color: w::BlendComponent {
                                    src_factor: w::BlendFactor::One,
                                    dst_factor: w::BlendFactor::One,
                                    operation: w::BlendOperation::Add,
                                },
                                alpha: w::BlendComponent::OVER,
                            }),
                            write_mask: w::ColorWrites::ALL,
                        }), // Orbital glows do not write depth. Keep the underlying motion.
                        motion.then_some(w::ColorTargetState {
                            format: w::TextureFormat::Rg32Uint,
                            blend: None,
                            write_mask: w::ColorWrites::empty(),
                        }),
                    ][..count],
                }),
                primitive: w::PrimitiveState {
                    topology: w::PrimitiveTopology::TriangleStrip,
                    ..Default::default()
                },
                depth_stencil: Some(w::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(w::CompareFunction::GreaterEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview_mask: None,
                cache: vela_shader::pipeline_cache!(device),
            })
        })
    };

    CloudPipelines {
        comp_bgl,
        rend_bgl,
        reset_pipe,
        reset_batch_pipe,
        classify_pipe,
        prepare_pipe,
        expand_pipe,
        owners_pipe,
        macro_pipe,
        micro_pipe,
        orbital_pipe,
    }
}

pub fn buf_entry(
    binding: u32,
    visibility: w::ShaderStages,
    ty: w::BufferBindingType,
) -> w::BindGroupLayoutEntry {
    buf_entry_dyn(binding, visibility, ty, false)
}

pub fn buf_entry_dyn(
    binding: u32,
    visibility: w::ShaderStages,
    ty: w::BufferBindingType,
    has_dynamic_offset: bool,
) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size: None,
        },
        count: None,
    }
}

pub fn create_uniform_buffer(device: &w::Device, stride: u32, capacity: u32) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some("vela cloud uniform"),
        size: u64::from(stride) * u64::from(capacity),
        usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub fn create_instance_buffer(device: &w::Device, capacity: u32) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some("vela cloud instances"),
        size: u64::from(capacity) * size_of::<CloudInstance>() as u64,
        usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub fn create_work_tiles(device: &w::Device, max_tiles: u32) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some("vela cloud work tiles"),
        size: u64::from(max_tiles.max(1)) * 16,
        usage: w::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

pub fn create_macro_spheres(device: &w::Device, max_macro: u32) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some("vela cloud macro spheres"),
        size: u64::from(max_macro.max(1)) * size_of::<Sphere>() as u64,
        usage: w::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

pub fn create_orbital_spheres(device: &w::Device, max_orbital: u32) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some("vela cloud orbital spheres"),
        size: u64::from(max_orbital.max(1)) * size_of::<Sphere>() as u64,
        usage: w::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

pub fn create_micro_vis(device: &w::Device, width: u32, height: u32) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some("vela cloud micro vis"),
        size: u64::from(width) * u64::from(height) * 4,
        usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}
