//! Indoor linear-HDR screen-space liquid resolve pass binding Group 0 (`lit_bg`) for
//! sun + CSM, clustered point/spot/rect-area lights + local shadows + cookies, IBL, and height fog.
use crate::HdrExtraSpot;
use crate::gpu_targets::{HDR_FORMAT, ScreenTargets};
use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use std::mem::size_of;
use vela_shader::{LazyPipeline, LazyRender};
use wgpu as w;

pub const LIQUID_HDR_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/liquid_hdr.wgsl"));

/// Material & optical settings for [`HdrLiquidResolve`]. Defaults model dark crimson wet fluid
/// lit purely by scene lights (stays pitch black when all lights are off).
#[derive(Clone, Copy, Debug)]
pub struct HdrLiquidConfig {
    /// Beer-Lambert extinction coefficients `(sigma_r, sigma_g, sigma_b)` per meter.
    pub absorption: [f32; 3],
    /// Subsurface in-scatter albedo modulated by actual Group 0 lights.
    pub scatter: [f32; 3],
    /// Index of refraction (`1.333` for water/blood).
    pub ior: f32,
    /// Surface microfacet roughness (`0.0..=1.0`). The highlights of lights use at least `0.08`.
    pub roughness: f32,
    /// Specular highlight multiplier.
    pub specular_boost: f32,
    /// Screen-space refraction bend multiplier (`0.0` disables refraction).
    pub refraction_strength: f32,
    /// Optical density factor controlling how quickly `scatter` saturates with thickness.
    pub scatter_density: f32,
    /// Scale on indirect IBL / hemisphere Fresnel reflections.
    pub env_reflect_scale: f32,
    /// Optional extra spotlight for custom deferred flashlight projectors.
    pub extra_spot: HdrExtraSpot,
}

impl Default for HdrLiquidConfig {
    fn default() -> Self {
        Self {
            absorption: [0.35, 5.5, 6.5],
            scatter: [0.28, 0.015, 0.015],
            ior: 1.333,
            roughness: 0.10,
            specular_boost: 1.2,
            refraction_strength: 1.0,
            scatter_density: 3.6,
            env_reflect_scale: 1.0,
            extra_spot: HdrExtraSpot::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LiquidHdrUniform {
    pub inv_view: [[f32; 4]; 4],
    pub proj_xy_spacing_ior: [f32; 4],
    pub absorption_rough: [f32; 4],
    pub scatter_refract: [f32; 4],
    pub optical_params: [f32; 4],
    pub extra_spot_pos: [f32; 4],
    pub extra_spot_dir: [f32; 4],
    pub extra_spot_col: [f32; 4],
}

pub struct LiquidCameraSlot {
    pub width: u32,
    pub height: u32,
    pub key: (u64, u64, u64),
    pub hdr_copy: w::Texture,
    pub hdr_copy_view: w::TextureView,
    pub bg: w::BindGroup,
}

pub struct HdrLiquidResolve {
    pub bgl: w::BindGroupLayout,
    pub pipeline: LazyRender,
    pub uniform: w::Buffer,
    pub slots: [Option<LiquidCameraSlot>; 2],
    pub next_slot: usize,
}

impl HdrLiquidResolve {
    pub fn new(device: &w::Device, lit_bgl: &w::BindGroupLayout) -> Self {
        let bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela-lighting liquid_hdr bgl"),
            entries: &[
                w::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: w::BufferSize::new(size_of::<LiquidHdrUniform>() as u64),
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
            ],
        });
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting liquid_hdr layout"),
            bind_group_layouts: &[Some(lit_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        // SAFETY: build-time validated GLSL 450 against `liquid_hdr_contract`.
        let module = unsafe {
            crate::gpu_layouts::create_trusted_shader_module(
                device,
                Some("vela-lighting liquid_hdr"),
                LIQUID_HDR_SHADER,
            )
        };
        let pipeline = LazyPipeline::slow(device, move |device| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("vela-lighting liquid_hdr pipeline"),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some("liquid_hdr_vs"),
                    buffers: &[],
                    compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some("liquid_hdr_fs"),
                    targets: &[Some(w::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        // Preserve `hdr_view` alpha intact for `mip-blur`!
                        write_mask: w::ColorWrites::COLOR,
                    })],
                    compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: vela_shader::pipeline_cache!(device),
            })
        })
        .ahead();
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting liquid_hdr uniform"),
            size: size_of::<LiquidHdrUniform>() as u64,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            bgl,
            pipeline,
            uniform,
            slots: [None, None],
            next_slot: 0,
        }
    }

    pub fn create_hdr_copy(device: &w::Device, width: u32, height: u32) -> w::Texture {
        device.create_texture(&w::TextureDescriptor {
            label: Some("vela-lighting liquid_hdr scene copy"),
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

    pub fn build_bind_group(
        &self,
        device: &w::Device,
        hdr_copy_view: &w::TextureView,
        front_view: &w::TextureView,
        column_view: &w::TextureView,
    ) -> w::BindGroup {
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting liquid_hdr bg"),
            layout: &self.bgl,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: w::BindingResource::TextureView(hdr_copy_view),
                },
                w::BindGroupEntry {
                    binding: 2,
                    resource: w::BindingResource::TextureView(front_view),
                },
                w::BindGroupEntry {
                    binding: 3,
                    resource: w::BindingResource::TextureView(column_view),
                },
            ],
        })
    }

    /// Snapshot `screen.hdr_texture` into a cached per-camera slot and resolve accumulated
    /// `front` + `column` liquid buffers directly into `screen.hdr_view` with full Group 0 lighting.
    pub fn encode(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        encoder: &mut w::CommandEncoder,
        lit_bg: &w::BindGroup,
        screen: &ScreenTargets,
        inputs: HdrLiquidInputs<'_>,
    ) {
        let w = screen.hdr_texture.width().max(1);
        let h = screen.hdr_texture.height().max(1);
        let key = (screen.generation, screen.hdr_generation, inputs.layers_gen);

        let slot_idx = if let Some(idx) = self.slots.iter().position(|s| {
            s.as_ref()
                .is_some_and(|slot| slot.key == key && slot.width == w && slot.height == h)
        }) {
            idx
        } else if let Some(idx) = self.slots.iter().position(|s| {
            s.as_ref()
                .is_some_and(|slot| slot.width == w && slot.height == h)
        }) {
            if let Some(mut slot) = self.slots[idx].take() {
                slot.bg =
                    self.build_bind_group(device, &slot.hdr_copy_view, inputs.front, inputs.column);
                slot.key = key;
                self.slots[idx] = Some(slot);
            }
            idx
        } else {
            let idx = self
                .slots
                .iter()
                .position(Option::is_none)
                .unwrap_or_else(|| {
                    let cur = self.next_slot;
                    self.next_slot = (self.next_slot + 1) & 1;
                    cur
                });
            if let Some(old) = &self.slots[idx] {
                screen.retired.retire_after_next(&old.hdr_copy);
            }
            let hdr_copy = Self::create_hdr_copy(device, w, h);
            let hdr_copy_view = hdr_copy.create_view(&Default::default());
            let bg = self.build_bind_group(device, &hdr_copy_view, inputs.front, inputs.column);
            self.slots[idx] = Some(LiquidCameraSlot {
                width: w,
                height: h,
                key,
                hdr_copy,
                hdr_copy_view,
                bg,
            });
            idx
        };

        let Some(slot) = self.slots[slot_idx].as_ref() else {
            return;
        };

        let cfg = inputs.config;
        let [spot_pos, spot_dir, spot_col] = cfg.extra_spot.pack();
        let u = LiquidHdrUniform {
            inv_view: inputs.inv_view.to_cols_array_2d(),
            proj_xy_spacing_ior: [
                inputs.proj_xy[0],
                inputs.proj_xy[1],
                inputs.spacing,
                cfg.ior,
            ],
            absorption_rough: [
                cfg.absorption[0],
                cfg.absorption[1],
                cfg.absorption[2],
                cfg.roughness,
            ],
            scatter_refract: [
                cfg.scatter[0],
                cfg.scatter[1],
                cfg.scatter[2],
                cfg.refraction_strength,
            ],
            optical_params: [
                cfg.specular_boost,
                cfg.scatter_density,
                cfg.env_reflect_scale,
                0.0,
            ],
            extra_spot_pos: spot_pos,
            extra_spot_dir: spot_dir,
            extra_spot_col: spot_col,
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));

        encoder.copy_texture_to_texture(
            w::TexelCopyTextureInfo {
                texture: &screen.hdr_texture,
                mip_level: 0,
                origin: w::Origin3d::ZERO,
                aspect: w::TextureAspect::All,
            },
            w::TexelCopyTextureInfo {
                texture: &slot.hdr_copy,
                mip_level: 0,
                origin: w::Origin3d::ZERO,
                aspect: w::TextureAspect::All,
            },
            w::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );

        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting liquid_hdr"),
            color_attachments: &[Some(w::RenderPassColorAttachment {
                view: &screen.hdr_view,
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
        pass.set_bind_group(0, lit_bg, &[]);
        pass.set_bind_group(1, &slot.bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Bundled per-draw inputs for [`HdrLiquidResolve::encode`] (keeps argument count <= 7).
pub struct HdrLiquidInputs<'a> {
    pub front: &'a w::TextureView,
    pub column: &'a w::TextureView,
    pub layers_gen: u64,
    pub inv_view: Mat4,
    pub proj_xy: [f32; 2],
    pub spacing: f32,
    pub config: HdrLiquidConfig,
}
