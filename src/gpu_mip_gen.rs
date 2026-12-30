//! Opt-in GPU dirty-layer mipmap generator (`texture-mip-gen`).
//!
//! Generates mips `1..mip_count` for individual dirty layers of a renderable [`Texture`] array
//! via fullscreen-triangle render passes over [`Texture::layer_view`] — no CPU readback, no
//! `STORAGE_BINDING`, and zero uniform buffer synchronization across multiple dirty layers in
//! a single [`w::CommandEncoder`].

use super::wgpu as w;
use crate::{
    shader::{bind_group_layout_from_contract, create_trusted_shader_module, mip_gen_contract},
    texture::{Texture, TextureError},
};

pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/mip_gen.wgsl"));

/// Downsampling filter semantics for a dirty texture array layer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MipFilter {
    /// Base-color sRGB layer: linearizes before box/polyphase averaging and re-encodes sRGB.
    /// Uses hardware sRGB views automatically when the underlying texture format is sRGB, or
    /// IEC 61966-2-1 software transfer on linear `Rgba8Unorm` renderable arrays.
    #[default]
    SrgbBase,
    /// Tangent-space normal map: decodes `n * 2 - 1`, averages, renormalizes safely, and re-encodes.
    Normal,
    /// Linear ORM(H) layer: averages AO/metallic/height linearly, and optionally averages roughness
    /// in `r^4` NDF-variance space to preserve specular energy at oblique angles.
    LinearOrm { preserve_roughness: bool },
}

/// Reusable GPU mipmap generator caching per-`(format, mode)` fullscreen render pipelines.
pub struct MipGenerator {
    pub shader: w::ShaderModule,
    pub bind_layout: w::BindGroupLayout,
    pub pipe_layout: w::PipelineLayout,
    pub pipelines: Vec<((w::TextureFormat, u32), w::RenderPipeline)>,
}

impl MipGenerator {
    pub fn new(device: &w::Device) -> Self {
        // SAFETY: Build-time Naga-validated `mip_gen.glsl` matching `mip_gen_contract()`.
        let shader = unsafe { create_trusted_shader_module(device, Some("vela mip gen"), SHADER) };
        let contract = mip_gen_contract();
        let bind_layout =
            bind_group_layout_from_contract(device, &contract, 0, Some("vela mip gen bind"));
        let pipe_layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela mip gen"),
            bind_group_layouts: &[Some(&bind_layout)],
            immediate_size: 0,
        });
        Self {
            shader,
            bind_layout,
            pipe_layout,
            pipelines: Vec::with_capacity(6),
        }
    }

    pub fn mode_for(format: w::TextureFormat, filter: MipFilter) -> u32 {
        match filter {
            MipFilter::SrgbBase => {
                if format.is_srgb() {
                    0
                } else {
                    1
                }
            }
            MipFilter::Normal => 2,
            MipFilter::LinearOrm {
                preserve_roughness: false,
            } => 3,
            MipFilter::LinearOrm {
                preserve_roughness: true,
            } => 4,
        }
    }

    pub fn pipeline_for(
        &mut self,
        device: &w::Device,
        format: w::TextureFormat,
        mode: u32,
    ) -> &w::RenderPipeline {
        let key = (format, mode);
        if let Some(idx) = self.pipelines.iter().position(|(k, _)| *k == key) {
            return &self.pipelines[idx].1;
        }
        let mode_f64 = f64::from(mode);
        let constants = [("0", mode_f64)];
        let pipe = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("vela mip gen"),
            layout: Some(&self.pipe_layout),
            vertex: w::VertexState {
                module: &self.shader,
                entry_point: Some("vertex"),
                compilation_options: w::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            fragment: Some(w::FragmentState {
                module: &self.shader,
                entry_point: Some("fragment"),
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
            primitive: w::PrimitiveState::default(),
            depth_stencil: None,
            multisample: w::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        self.pipelines.push((key, pipe));
        &self.pipelines[self.pipelines.len() - 1].1
    }

    /// Encode mipmap generation passes (`1..mip_count`) for one dirty array `layer` into `encoder`.
    /// No-op when `mip_count <= 1`. Requires `RENDER_ATTACHMENT | TEXTURE_BINDING` on `texture`.
    pub fn generate_layer(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        texture: &Texture,
        layer: u32,
        filter: MipFilter,
    ) -> Result<(), TextureError> {
        let raw = &texture.texture;
        if layer >= raw.depth_or_array_layers() {
            return Err(TextureError::InvalidSize);
        }
        let mip_count = raw.mip_level_count();
        if mip_count <= 1 {
            return Ok(());
        }
        let usage = raw.usage();
        if !usage.contains(w::TextureUsages::RENDER_ATTACHMENT)
            || !usage.contains(w::TextureUsages::TEXTURE_BINDING)
        {
            return Err(TextureError::UnsupportedFormat(raw.format()));
        }
        let format = raw.format();
        let mode = Self::mode_for(format, filter);
        let pipe = self.pipeline_for(device, format, mode).clone();

        for mip in 1..mip_count {
            let src_view = texture.layer_view(layer, mip - 1)?;
            let dst_view = texture.layer_view(layer, mip)?;
            let group = device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela mip gen src"),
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
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        Ok(())
    }

    /// Encode mipmap generation for every layer in `layers` into `encoder`.
    pub fn generate_layers(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        texture: &Texture,
        layers: &[u32],
        filter: MipFilter,
    ) -> Result<(), TextureError> {
        for &layer in layers {
            self.generate_layer(device, encoder, texture, layer, filter)?;
        }
        Ok(())
    }
}
