//! `LightingPipeline`-integrated indoor/outdoor linear HDR water pass (`feature = "hdr-water"`).
//!
//! Snapshots `ScreenTargets::hdr_texture`, reads reverse-Z `ScreenTargets::depth_view`,
//! evaluates configurable Beer-Lambert depth absorption/scatter, depth-safe screen-space
//! refraction, screen-space reflections, optional `R32Float` ripple heightfields, and
//! full clustered Point/Spot/`RectAreaLight` + local shadow lighting via Group 0 (`lit_bg`).

use crate::gpu_targets::{DEPTH_FORMAT, HDR_FORMAT, ScreenTargets};
use bytemuck::{Pod, Zeroable};
use wgpu as w;

pub const WATER_HDR_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/water_hdr.wgsl"));

/// Tunable parameters for [`HdrWaterPass`]. Defaults suit a dimly lit indoor flooded basement
/// without glowing sky/cyan rim artifacts when scene lighting is off.
#[derive(Clone, Copy, Debug)]
pub struct HdrWaterConfig {
    /// World-space `[min_x, min_z]` corner of the water plane.
    pub origin: [f32; 2],
    /// World-space `[size_x, size_z]` extent of the water plane.
    pub size: [f32; 2],
    /// World-space surface elevation (`Y`).
    pub water_y: f32,
    /// Animation time in seconds for subtle capillary micro-waves.
    pub time: f32,
    /// Capillary micro-wave amplitude (0 disables analytic waves).
    pub wave_amp: f32,
    /// Capillary micro-wave spatial frequency.
    pub wave_freq: f32,
    /// Beer-Lambert extinction coefficients `(sigma_r, sigma_g, sigma_b)` per meter.
    pub absorption: [f32; 3],
    /// Water surface roughness (`0.0..1.0`).
    pub roughness: f32,
    /// Deep volume in-scatter albedo (modulated by actual scene light; stays dark at zero light).
    pub scatter: [f32; 3],
    /// Screen-space refraction UV offset scale.
    pub refraction_strength: f32,
    /// Screen-space reflection blend strength (`0` disables SSR).
    pub ssr_strength: f32,
    /// Maximum world distance for SSR ray march.
    pub ssr_distance: f32,
    /// Depth slab thickness tolerance for SSR hits.
    pub ssr_thickness: f32,
    /// Maximum DDA steps for SSR (`1..=64`).
    pub ssr_steps: u32,
    /// Multiplier applied to uploaded `R32Float` ripple heights.
    pub ripple_scale: f32,
    /// Normal slope strength for `R32Float` ripples.
    pub ripple_normal_strength: f32,
    /// Index of refraction (water ≈ `1.333`).
    pub ior: f32,
    /// Specular reflectance multiplier.
    pub specular_boost: f32,
    /// Camera depth parameters `[near, far, is_ortho_flag]` for SSR & depth linearization.
    pub near_far_ortho: [f32; 3],
}

impl Default for HdrWaterConfig {
    fn default() -> Self {
        Self {
            origin: [-4., -4.],
            size: [8., 8.],
            water_y: 0.,
            time: 0.,
            wave_amp: 0.008,
            wave_freq: 2.6,
            absorption: [0.42, 0.28, 0.22],
            roughness: 0.04,
            scatter: [0.05, 0.07, 0.06],
            refraction_strength: 0.035,
            ssr_strength: 0.85,
            ssr_distance: 24.,
            ssr_thickness: 0.25,
            ssr_steps: 24,
            ripple_scale: 1.,
            ripple_normal_strength: 1.6,
            ior: 1.333,
            specular_boost: 1.,
            near_far_ortho: [0.05, 100., 0.],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct WaterHdrUniform {
    pub origin_size: [f32; 4],
    pub height_params: [f32; 4],
    pub absorption: [f32; 4],
    pub scatter: [f32; 4],
    pub reflection: [f32; 4],
    pub ripple_params: [f32; 4],
    pub depth_params: [f32; 4],
}

const _: () = assert!(size_of::<WaterHdrUniform>() == 112);

/// Reusable linear-HDR indoor/outdoor water pass for `LightingPipeline` `effects` hooks.
pub struct HdrWaterPass {
    pub bgl: w::BindGroupLayout,
    pub pipeline: w::RenderPipeline,
    pub uniform: w::Buffer,
    pub sampler: w::Sampler,
    pub hdr_copy: w::Texture,
    pub hdr_copy_view: w::TextureView,
    pub ripples_tex: w::Texture,
    pub ripples_view: w::TextureView,
    pub has_ripples: bool,
    pub ripples_gen: u64,
    pub cached_bg: Option<w::BindGroup>,
    pub cached_key: (u64, u64, u64),
}

impl HdrWaterPass {
    pub fn new(device: &w::Device, lit_bgl: &w::BindGroupLayout) -> Self {
        let bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela-lighting water_hdr bgl"),
            entries: &[
                w::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: w::ShaderStages::VERTEX_FRAGMENT,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: w::BufferSize::new(size_of::<WaterHdrUniform>() as u64),
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Texture {
                        sample_type: w::TextureSampleType::Float { filterable: true },
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Texture {
                        sample_type: w::TextureSampleType::Float { filterable: false },
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Texture {
                        sample_type: w::TextureSampleType::Float { filterable: false },
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Sampler(w::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let module = vela_shader::create_checked_shader_module(
            device,
            Some("vela-lighting water_hdr"),
            WATER_HDR_SHADER,
        );
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting water_hdr layout"),
            bind_group_layouts: &[Some(lit_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("vela-lighting water_hdr pipeline"),
            layout: Some(&layout),
            vertex: w::VertexState {
                module: &module,
                entry_point: Some("water_hdr_vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(w::FragmentState {
                module: &module,
                entry_point: Some("water_hdr_fs"),
                targets: &[Some(w::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: w::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: w::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(w::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(w::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting water_hdr uniform"),
            size: size_of::<WaterHdrUniform>() as u64,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&w::SamplerDescriptor {
            label: Some("vela-lighting water_hdr sampler"),
            mag_filter: w::FilterMode::Linear,
            min_filter: w::FilterMode::Linear,
            address_mode_u: w::AddressMode::ClampToEdge,
            address_mode_v: w::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let hdr_copy = Self::create_hdr_copy(device, 1, 1);
        let hdr_copy_view = hdr_copy.create_view(&Default::default());
        let ripples_tex = Self::create_ripples_tex(device, 1, 1);
        let ripples_view = ripples_tex.create_view(&Default::default());

        Self {
            bgl,
            pipeline,
            uniform,
            sampler,
            hdr_copy,
            hdr_copy_view,
            ripples_tex,
            ripples_view,
            has_ripples: false,
            ripples_gen: 1,
            cached_bg: None,
            cached_key: (0, 0, 0),
        }
    }

    pub fn create_hdr_copy(device: &w::Device, width: u32, height: u32) -> w::Texture {
        device.create_texture(&w::TextureDescriptor {
            label: Some("vela-lighting water_hdr snapshot"),
            size: w::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: w::TextureUsages::COPY_DST | w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    }

    pub fn create_ripples_tex(device: &w::Device, width: u32, height: u32) -> w::Texture {
        device.create_texture(&w::TextureDescriptor {
            label: Some("vela-lighting water_hdr ripples"),
            size: w::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::R32Float,
            usage: w::TextureUsages::COPY_DST | w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    }

    /// Upload a packed flat `width * height` `f32` ripple elevation slice (e.g. from
    /// `vela::water::Ripples::pack_interior`) into the `R32Float` ripples texture.
    pub fn upload_ripples(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        width: u32,
        height: u32,
        heights: &[f32],
    ) -> bool {
        let expected = (width as usize).saturating_mul(height as usize);
        if width == 0 || height == 0 || heights.len() < expected {
            return false;
        }
        if self.ripples_tex.width() != width || self.ripples_tex.height() != height {
            self.ripples_tex = Self::create_ripples_tex(device, width, height);
            self.ripples_view = self.ripples_tex.create_view(&Default::default());
            self.ripples_gen = self.ripples_gen.wrapping_add(1);
            self.cached_bg = None;
        }
        queue.write_texture(
            self.ripples_tex.as_image_copy(),
            bytemuck::cast_slice(&heights[..expected]),
            w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            w::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.has_ripples = true;
        true
    }

    /// Snapshot `screen.hdr_texture` and draw the linear-HDR indoor/outdoor water plane.
    pub fn encode(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        lit_bg: &w::BindGroup,
        screen: &ScreenTargets,
        config: HdrWaterConfig,
    ) {
        let camera_depth = config.near_far_ortho;
        let w_hdr = screen.hdr_texture.width();
        let h_hdr = screen.hdr_texture.height();
        if w_hdr != screen.width || h_hdr != screen.height {
            return;
        }
        if self.hdr_copy.width() != w_hdr || self.hdr_copy.height() != h_hdr {
            self.hdr_copy = Self::create_hdr_copy(device, w_hdr, h_hdr);
            self.hdr_copy_view = self.hdr_copy.create_view(&Default::default());
            self.cached_bg = None;
        }
        encoder.copy_texture_to_texture(
            screen.hdr_texture.as_image_copy(),
            self.hdr_copy.as_image_copy(),
            w::Extent3d {
                width: w_hdr,
                height: h_hdr,
                depth_or_array_layers: 1,
            },
        );
        let u = WaterHdrUniform {
            origin_size: [
                config.origin[0],
                config.origin[1],
                config.size[0],
                config.size[1],
            ],
            height_params: [
                config.water_y,
                config.time,
                config.wave_amp,
                config.wave_freq,
            ],
            absorption: [
                config.absorption[0],
                config.absorption[1],
                config.absorption[2],
                config.roughness,
            ],
            scatter: [
                config.scatter[0],
                config.scatter[1],
                config.scatter[2],
                config.refraction_strength,
            ],
            reflection: [
                config.ssr_strength,
                config.ssr_distance,
                config.ssr_thickness,
                config.ssr_steps.clamp(1, 64) as f32,
            ],
            ripple_params: [
                config.ripple_scale,
                config.ripple_normal_strength,
                if self.has_ripples { 1.0 } else { 0.0 },
                config.ior,
            ],
            depth_params: [
                camera_depth[0].max(1e-4),
                camera_depth[1].max(camera_depth[0] + 1e-3),
                camera_depth[2],
                config.specular_boost,
            ],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));

        let key = (screen.generation, screen.hdr_generation, self.ripples_gen);
        if self.cached_bg.is_none() || self.cached_key != key {
            self.cached_bg = Some(device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela-lighting water_hdr bg"),
                layout: &self.bgl,
                entries: &[
                    w::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 1,
                        resource: w::BindingResource::TextureView(&self.hdr_copy_view),
                    },
                    w::BindGroupEntry {
                        binding: 2,
                        resource: w::BindingResource::TextureView(&screen.depth_view),
                    },
                    w::BindGroupEntry {
                        binding: 3,
                        resource: w::BindingResource::TextureView(&self.ripples_view),
                    },
                    w::BindGroupEntry {
                        binding: 4,
                        resource: w::BindingResource::Sampler(&self.sampler),
                    },
                ],
            }));
            self.cached_key = key;
        }
        let Some(bg) = &self.cached_bg else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting water hdr"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &screen.hdr_view,
                depth_slice: None,
                resolve_target: None,
                ops: w::Operations {
                    load: w::LoadOp::Load,
                    store: w::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &screen.depth_view,
                depth_ops: None,
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, lit_bg, &[]);
        pass.set_bind_group(1, bg, &[]);
        pass.draw(0..6, 0..1);
    }
}
