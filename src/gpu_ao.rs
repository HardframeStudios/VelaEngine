//! Opt-in screen-space orthographic/perspective contact-shadow and ambient occlusion pass
//! operating directly on the retained forward reverse-Z depth buffer.
//!
//! Reconstructs view-space normals from the two nearest depth neighbors (no G-buffer) and
//! multiplies linearly into the already-rendered opaque color target (no color copy).
//! Zero runtime cost when `Renderer::forward_ao` is `None`.

use super::wgpu as w;
use crate::{
    shader::{bind_group_layout_from_contract, create_checked_shader_module, forward_ao_contract},
    view::RenderList,
};
use glam::Mat4;

pub const FORWARD_AO_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/forward_ao.wgsl"));

/// Typed configuration for [`ForwardAoPass`] and [`super::Renderer::forward_ao`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ForwardAoOptions {
    /// World-space sampling radius around each surface point.
    pub radius: f32,
    /// Occlusion darkening intensity (`0.0` = off, `1.0` = full).
    pub strength: f32,
    /// World-space bias along the reconstructed normal to prevent self-shadowing on flat planes.
    pub bias: f32,
    /// World-space falloff distance for contact occlusion.
    pub contact_distance: f32,
    /// Azimuthal sample directions per pixel (`2..=12`).
    pub directions: u32,
    /// Radial march steps per direction (`1..=4`).
    pub steps: u32,
}

impl Default for ForwardAoOptions {
    fn default() -> Self {
        Self {
            radius: 0.35,
            strength: 0.65,
            bias: 0.015,
            contact_distance: 0.5,
            directions: 6,
            steps: 2,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ForwardAoUniform {
    pub inv_proj: [[f32; 4]; 4],
    pub proj_info: [f32; 4],
    pub params: [f32; 4],
    pub counts: [u32; 4],
}

const _: () = assert!(size_of::<ForwardAoUniform>() == 112);

/// Inputs to [`ForwardAoPass::encode`].
pub struct ForwardAoEncode<'a> {
    pub target: &'a w::TextureView,
    pub depth: &'a w::TextureView,
    pub list: &'a RenderList,
    pub options: ForwardAoOptions,
}

/// Fullscreen multiplicative contact-shadow/AO pass from retained forward reverse-Z depth.
pub struct ForwardAoPass {
    pub uniform: w::Buffer,
    pub bind_layout: w::BindGroupLayout,
    pub pipeline: w::RenderPipeline,
}

impl ForwardAoPass {
    pub fn new(device: &w::Device, target_format: w::TextureFormat) -> Self {
        let shader =
            create_checked_shader_module(device, Some("vela forward AO"), FORWARD_AO_SHADER);
        let contract = forward_ao_contract();
        let bind_layout =
            bind_group_layout_from_contract(device, &contract, 0, Some("vela forward AO"));
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela forward AO"),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela forward AO uniform"),
            size: size_of::<ForwardAoUniform>() as u64,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Multiplicative blend into linear/sRGB color target; destination alpha preserved untouched.
        let blend = w::BlendState {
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
        };
        let pipeline = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("vela forward AO"),
            layout: Some(&layout),
            vertex: w::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(w::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(w::ColorTargetState {
                    format: target_format,
                    blend: Some(blend),
                    write_mask: w::ColorWrites::COLOR,
                })],
            }),
            multiview_mask: None,
            cache: vela_shader::pipeline_cache!(device),
        });
        Self {
            uniform,
            bind_layout,
            pipeline,
        }
    }

    pub fn build_uniform(
        projection: Mat4,
        extent: [u32; 2],
        options: ForwardAoOptions,
    ) -> ForwardAoUniform {
        let w = extent[0].max(1);
        let h = extent[1].max(1);
        let is_ortho = (projection.w_axis.w - 1.0).abs() < 1e-4 && projection.z_axis.w.abs() < 1e-4;
        let inv_proj = projection.inverse();
        let px_scale = 0.5 * (h as f32) * projection.y_axis.y.abs();
        ForwardAoUniform {
            inv_proj: inv_proj.to_cols_array_2d(),
            proj_info: [
                1.0 / (w as f32),
                1.0 / (h as f32),
                px_scale.max(1e-4),
                if is_ortho { 1.0 } else { 0.0 },
            ],
            params: [
                options.radius.max(0.0),
                options.strength.clamp(0.0, 2.0),
                options.bias.max(0.0),
                options.contact_distance.max(1e-4),
            ],
            counts: [
                w,
                h,
                options.directions.clamp(2, 12),
                options.steps.clamp(1, 4),
            ],
        }
    }

    /// Encode the multiplicative contact-shadow/AO pass into `encoder` using the retained
    /// forward reverse-Z `depth` view (must not be attached to a render pass while sampled).
    pub fn encode(
        &self,
        device: &w::Device,
        _queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        input: ForwardAoEncode<'_>,
    ) {
        let ForwardAoEncode {
            target,
            depth,
            list,
            options,
        } = input;
        // Retained depth is allocated at the color view's actual mip extent.
        let size = depth.texture().size();
        let data =
            Self::build_uniform(list.projection_matrix(), [size.width, size.height], options);
        // Queue writes all precede submission. Order each snapshot with its own draw.
        use w::util::DeviceExt;
        let params = device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("vela forward AO parameters"),
            contents: bytemuck::bytes_of(&data),
            usage: w::BufferUsages::COPY_SRC,
        });
        encoder.copy_buffer_to_buffer(
            &params,
            0,
            &self.uniform,
            0,
            size_of::<ForwardAoUniform>() as u64,
        );
        let group = device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela forward AO"),
            layout: &self.bind_layout,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::TextureView(depth),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela forward AO"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: target,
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
