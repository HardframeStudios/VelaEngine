//! GPU dirty-layer mipmap generation for renderable [`crate::texture::Texture`] arrays.
//!
//! Uses fullscreen-triangle render passes with `texelFetch` and specialization constants:
//! no `STORAGE_BINDING` (works on sRGB and UNORM render targets across WebGPU/Metal/Vulkan/DX12),
//! no CPU readback, and no `queue.write_buffer` races when encoding multiple layers or mips
//! into one `CommandEncoder`.

use super::wgpu as w;
use crate::{
    shader::{bind_group_layout_from_contract, create_checked_shader_module, mip_gen_contract},
    texture::{Texture, TextureError},
};

pub const MIP_GEN_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/mip_gen.wgsl"));

/// Filter rule applied when downsampling a dirty array layer on the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MipFilter {
    /// Base color in sRGB space: averages in linear light (uses hardware sRGB when the
    /// storage format is sRGB, or manual sRGB decode/encode for `Rgba8Unorm` renderable
    /// arrays sampled through an sRGB view). Alpha is averaged linearly.
    SrgbBase,
    /// Linear box average across all channels.
    Linear,
    /// Tangent-space normal map: decodes `[0, 1] -> [-1, 1]`, averages, renormalizes, and
    /// re-encodes. Automatically reconstructs `+Z` for 2-channel (`RG`) formats.
    Normal,
    /// Linear ORM (occlusion, roughness, metallic, optional height in alpha).
    /// When `energy` is `true`, roughness (`G`) averages `r^4` (GGX variance preserving)
    /// while AO, metallic, and alpha average linearly.
    Orm { energy: bool },
}

/// Reusable GPU mip generator for dirty layers of renderable texture arrays.
pub struct LayerMipGenerator {
    pub shader: w::ShaderModule,
    pub bind_layout: w::BindGroupLayout,
    pub pipeline_layout: w::PipelineLayout,
    pub pipelines: Vec<((w::TextureFormat, u32), w::RenderPipeline)>,
}

impl LayerMipGenerator {
    pub fn new(device: &w::Device) -> Self {
        let shader = create_checked_shader_module(device, Some("vela mip gen"), MIP_GEN_SHADER);
        let contract = mip_gen_contract();
        let bind_layout =
            bind_group_layout_from_contract(device, &contract, 0, Some("vela mip gen"));
        let pipeline_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela mip gen"),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });
        Self {
            shader,
            bind_layout,
            pipeline_layout,
            pipelines: Vec::with_capacity(6),
        }
    }

    pub fn mode_for(format: w::TextureFormat, filter: MipFilter) -> u32 {
        match filter {
            MipFilter::Linear => 0,
            MipFilter::SrgbBase => {
                if format.is_srgb() {
                    0
                } else {
                    1
                }
            }
            MipFilter::Normal => {
                if format.components() == 2 {
                    3
                } else {
                    2
                }
            }
            MipFilter::Orm { energy } => {
                if energy {
                    4
                } else {
                    0
                }
            }
        }
    }

    pub fn pipeline_for(
        &mut self,
        device: &w::Device,
        format: w::TextureFormat,
        mode: u32,
    ) -> &w::RenderPipeline {
        if let Some(pos) = self
            .pipelines
            .iter()
            .position(|&(key, _)| key == (format, mode))
        {
            return &self.pipelines[pos].1;
        }
        let mode_f64 = f64::from(mode);
        let constants = [("0", mode_f64)];
        let pipeline = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("vela mip gen"),
            layout: Some(&self.pipeline_layout),
            vertex: w::VertexState {
                module: &self.shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(w::FragmentState {
                module: &self.shader,
                entry_point: Some("fs"),
                compilation_options: w::PipelineCompilationOptions {
                    constants: &constants,
                    zero_initialize_workgroup_memory: false,
                },
                targets: &[Some(w::ColorTargetState {
                    format,
                    blend: None,
                    write_mask: w::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: vela_shader::pipeline_cache!(device),
        });
        self.pipelines.push(((format, mode), pipeline));
        &self.pipelines[self.pipelines.len() - 1].1
    }

    /// Generate mips `1..mip_count` for a single dirty `layer` of `texture` into `encoder`.
    /// Sibling layers are never touched. Returns the number of mip levels generated.
    pub fn generate_layer(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        texture: &Texture,
        layer: u32,
        filter: MipFilter,
    ) -> Result<u32, TextureError> {
        let raw = &texture.texture;
        if layer >= raw.depth_or_array_layers() {
            return Err(TextureError::InvalidSize);
        }
        let mips = raw.mip_level_count();
        if mips <= 1 {
            return Ok(0);
        }
        let format = raw.format();
        if !raw.usage().contains(w::TextureUsages::RENDER_ATTACHMENT) {
            return Err(TextureError::UnsupportedFormat(format));
        }
        let mode = Self::mode_for(format, filter);
        let _ = self.pipeline_for(device, format, mode);
        let Some(pos) = self
            .pipelines
            .iter()
            .position(|&(key, _)| key == (format, mode))
        else {
            return Ok(0);
        };
        let pipeline = &self.pipelines[pos].1;

        for mip in 1..mips {
            let src_view = texture.layer_view(layer, mip - 1)?;
            let dst_view = texture.layer_view(layer, mip)?;
            let group = device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela mip gen"),
                layout: &self.bind_layout,
                entries: &[w::BindGroupEntry {
                    binding: 0,
                    resource: w::BindingResource::TextureView(&src_view),
                }],
            });
            let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
                label: Some("vela mip gen"),
                color_attachments: &[Some(w::RenderPassColorAttachment {
                    view: &dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations {
                        load: w::LoadOp::Clear(w::Color::TRANSPARENT),
                        store: w::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        Ok(mips - 1)
    }

    /// Generate full mip chains for multiple dirty layers of the same texture in one encoder.
    pub fn generate_layers(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        texture: &Texture,
        layers: &[u32],
        filter: MipFilter,
    ) -> Result<u32, TextureError> {
        let mut generated = 0u32;
        for &layer in layers {
            generated += self.generate_layer(device, encoder, texture, layer, filter)?;
        }
        Ok(generated)
    }
}
