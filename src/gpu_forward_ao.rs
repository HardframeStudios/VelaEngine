//! Opt-in depth-only forward ambient occlusion & directional contact-shadow pass
//! (`feature = "forward-ao"`). Reconstructs edge-preserving view-space normals from the
//! retained forward depth target without a G-buffer and composites via multiplicative blend.

use crate::{
    gpu::wgpu as w,
    shader::{FAST_PIPELINE_OPTIONS, create_trusted_shader_module},
};
use bytemuck::{Pod, Zeroable};
use glam::{Affine3A, Mat4, Vec3};

pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/forward_ao.wgsl"));

/// Configurable parameters for [`ForwardAoPass`] and [`crate::gpu::Renderer::set_forward_ao`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForwardAoOptions {
    /// World-space hemisphere AO sampling radius.
    pub radius: f32,
    /// Ambient occlusion darkening strength (`0.0` disables AO).
    pub strength: f32,
    /// Cosine horizon bias to prevent self-occlusion on flat/low-poly facets.
    pub bias: f32,
    /// Number of rotated hemisphere depth taps (`4..=16`).
    pub ao_samples: u32,
    /// World-space directional contact-shadow march length (`0.0` disables contact shadows).
    pub contact_length: f32,
    /// Directional contact-shadow darkening strength (`0.0..=1.0`).
    pub contact_strength: f32,
    /// Raymarch steps for directional contact shadows (`0..=16`).
    pub contact_steps: u32,
}

impl Default for ForwardAoOptions {
    fn default() -> Self {
        Self {
            radius: 0.35,
            strength: 0.85,
            bias: 0.12,
            ao_samples: 8,
            contact_length: 0.25,
            contact_strength: 0.65,
            contact_steps: 8,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ForwardAoUniform {
    pub proj: [[f32; 4]; 4],
    pub inv_proj: [[f32; 4]; 4],
    pub sun_dir_view: [f32; 4],
    pub params: [f32; 4],
    pub viewport: [f32; 4],
    pub counts: [u32; 4],
}

/// Reusable multiplicative screen-space AO + contact-shadow pass over the retained forward depth.
pub struct ForwardAoPass {
    pub pipeline: w::RenderPipeline,
    pub layout: w::BindGroupLayout,
    pub uniform: w::Buffer,
    pub format: w::TextureFormat,
}

impl ForwardAoPass {
    pub fn new(device: &w::Device, format: w::TextureFormat) -> Self {
        let layout = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela forward ao layout"),
            entries: &[
                w::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: w::BufferSize::new(size_of::<ForwardAoUniform>() as u64),
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Texture {
                        sample_type: w::TextureSampleType::Float { filterable: false },
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela forward ao pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        // SAFETY: Build-time Naga-validated `forward_ao.glsl` matching `forward_ao_contract()`.
        let module =
            unsafe { create_trusted_shader_module(device, Some("vela forward ao"), SHADER) };
        let pipeline = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("vela forward ao"),
            layout: Some(&pipeline_layout),
            vertex: w::VertexState {
                module: &module,
                entry_point: Some("vertex"),
                compilation_options: FAST_PIPELINE_OPTIONS,
                buffers: &[],
            },
            fragment: Some(w::FragmentState {
                module: &module,
                entry_point: Some("fragment"),
                compilation_options: FAST_PIPELINE_OPTIONS,
                targets: &[Some(w::ColorTargetState {
                    format,
                    // Hardware multiplicative blend: `dst_rgb *= factor`, zero color copy needed.
                    blend: Some(w::BlendState {
                        color: w::BlendComponent {
                            src_factor: w::BlendFactor::Zero,
                            dst_factor: w::BlendFactor::Src,
                            operation: w::BlendOperation::Add,
                        },
                        alpha: w::BlendComponent {
                            src_factor: w::BlendFactor::Zero,
                            dst_factor: w::BlendFactor::One,
                            operation: w::BlendOperation::Add,
                        },
                    }),
                    write_mask: w::ColorWrites::COLOR,
                })],
            }),
            primitive: w::PrimitiveState::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: vela_shader::pipeline_cache!(device),
        });
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela forward ao uniform"),
            size: size_of::<ForwardAoUniform>() as u64,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            layout,
            uniform,
            format,
        }
    }

    /// Encode multiplicative AO & directional contact shadows directly onto `target` reading `depth`.
    pub fn encode(&self, ctx: ForwardAoDraw<'_>) {
        let [w, h] = ctx.size;
        if w == 0 || h == 0 {
            return;
        }
        let inv_proj = ctx.projection.inverse();
        let sun_v = ctx
            .view
            .transform_vector3(ctx.sun_dir)
            .normalize_or(Vec3::Z);
        let is_ortho = ctx.projection.col(3).w.abs() > 0.5;
        let opts = ctx.options;
        let u = ForwardAoUniform {
            proj: ctx.projection.to_cols_array_2d(),
            inv_proj: inv_proj.to_cols_array_2d(),
            sun_dir_view: [
                sun_v.x,
                sun_v.y,
                sun_v.z,
                if opts.contact_length.is_finite() {
                    opts.contact_length.max(0.0)
                } else {
                    0.0
                },
            ],
            params: [
                if opts.radius.is_finite() {
                    opts.radius.max(1e-4)
                } else {
                    0.35
                },
                if opts.strength.is_finite() {
                    opts.strength.max(0.0)
                } else {
                    0.0
                },
                if opts.bias.is_finite() {
                    opts.bias.clamp(0.0, 0.9)
                } else {
                    0.12
                },
                if opts.contact_strength.is_finite() {
                    opts.contact_strength.clamp(0.0, 1.0)
                } else {
                    0.0
                },
            ],
            viewport: [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32],
            counts: [
                opts.ao_samples.clamp(4, 16),
                opts.contact_steps.min(16),
                u32::from(is_ortho),
                0,
            ],
        };
        ctx.queue
            .write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        let group = ctx.device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela forward ao group"),
            layout: &self.layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::TextureView(ctx.depth),
                },
            ],
        });
        let mut pass = ctx.encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela forward ao"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: ctx.target,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Load,
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Parameters bundle for [`ForwardAoPass::encode`] (keeps argument count <= 7 per workspace clippy lint).
pub struct ForwardAoDraw<'a> {
    pub device: &'a w::Device,
    pub queue: &'a w::Queue,
    pub encoder: &'a mut w::CommandEncoder,
    pub target: &'a w::TextureView,
    pub depth: &'a w::TextureView,
    pub size: [u32; 2],
    pub view: Affine3A,
    pub projection: Mat4,
    pub sun_dir: Vec3,
    pub options: ForwardAoOptions,
}
