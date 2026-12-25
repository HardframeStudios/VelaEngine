//! Opt-in deferred projected OBB decals (`decals` feature) sharing [`crate::LitRenderer`]'s
//! Group 0 lighting (`lit_bg`), reverse-Z `depth_view`, and `vis_view` oct-encoded world normals.
//!
//! Draws back faces of unit-cube OBBs (`CompareFunction::LessEqual` in reverse-Z) so camera-inside-OBB
//! never clips, caches bind groups in a 2-slot ring for zero-thrash dual-camera rendering, and writes
//! via `ColorWrites::COLOR` so `hdr_view` alpha remains untouched for `mip-blur`.

use crate::{
    HdrExtraSpot,
    gpu_targets::{DEPTH_FORMAT, HDR_FORMAT, ScreenTargets},
};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use vela_shader::{LazyPipeline, LazyRender};
use wgpu as w;

pub const DECALS_HDR_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/decals_hdr.wgsl"));

/// Per-decal projected oriented bounding box instance (`192` bytes, 16-byte aligned).
/// Local `+Z` is the surface projection normal axis; unit cube `[-0.5, 0.5]^3` maps to world OBB.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DecalInstance {
    pub model: [[f32; 4]; 4],
    pub inv_model: [[f32; 4]; 4],
    /// Linear RGB albedo and opacity alpha.
    pub color_alpha: [f32; 4],
    /// Texture sub-rect `[u0, v0, u_scale, v_scale]` (default `[0, 0, 1, 1]`).
    pub uv_rect: [f32; 4],
    /// `[roughness, wet_spec_boost, min_normal_cos, depth_edge_fade]`.
    pub material: [f32; 4],
    /// Procedural parameters `[age, stable_seed, drip_rate, kind]`
    /// (`kind`: `0.0` splatter/drip, `1.0` spall, `2.0` scorch).
    pub params: [f32; 4],
}

const _: () = assert!(size_of::<DecalInstance>() == 192);

impl DecalInstance {
    /// Construct a surface-aligned decal OBB centered at `position` with projection axis `normal`,
    /// in-plane orientation `tangent` (orthogonalized automatically), full box extents
    /// `[width, height, projection_depth]`, and linear RGBA `color_alpha`.
    pub fn from_surface(
        position: Vec3,
        normal: Vec3,
        tangent: Vec3,
        full_extents: Vec3,
        color_alpha: [f32; 4],
    ) -> Self {
        let z = normal.normalize_or(Vec3::Y);
        let fallback = if z.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
        let x = (tangent - z * tangent.dot(z))
            .try_normalize()
            .unwrap_or_else(|| z.cross(fallback).normalize_or(Vec3::X));
        let y = z.cross(x).normalize_or(Vec3::Z);
        let ext = full_extents.max(Vec3::splat(1e-3));
        let model = Mat4::from_cols(
            (x * ext.x).extend(0.0),
            (y * ext.y).extend(0.0),
            (z * ext.z).extend(0.0),
            position.extend(1.0),
        );
        let inv_model = model.inverse();
        Self {
            model: model.to_cols_array_2d(),
            inv_model: inv_model.to_cols_array_2d(),
            color_alpha,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            material: [0.14, 1.0, 0.25, 0.15],
            params: [0.0, 0.0, 0.0, 0.0],
        }
    }

    pub const fn with_material(
        mut self,
        roughness: f32,
        wet_spec_boost: f32,
        min_normal_cos: f32,
        depth_edge_fade: f32,
    ) -> Self {
        self.material = [roughness, wet_spec_boost, min_normal_cos, depth_edge_fade];
        self
    }

    pub const fn with_uv_rect(mut self, uv_rect: [f32; 4]) -> Self {
        self.uv_rect = uv_rect;
        self
    }

    /// Set procedural decal parameters `[age, seed, drip_rate, kind]`.
    pub const fn with_params(mut self, age: f32, seed: f32, drip_rate: f32, kind: f32) -> Self {
        self.params = [age, seed, drip_rate, kind];
        self
    }

    /// Set a ring-buffer-stable procedural seed (independent of `gl_InstanceIndex`).
    pub const fn with_seed(mut self, seed: f32) -> Self {
        self.params[1] = seed;
        self
    }

    /// Set elapsed decal age in seconds (drives gravity drips and gradual drying).
    pub const fn with_age(mut self, age: f32) -> Self {
        self.params[0] = age;
        self
    }

    /// Set wall gravity drip speed in local UV units per second (`0.0` disables drips).
    pub const fn with_drip_rate(mut self, drip_rate: f32) -> Self {
        self.params[2] = drip_rate;
        self
    }

    /// Set procedural decal kind (`0.0` = wet splatter/drip, `1.0` = spall, `2.0` = scorch).
    pub const fn with_kind(mut self, kind: f32) -> Self {
        self.params[3] = kind;
        self
    }
}

/// Global pass configuration for [`HdrDecalsPass`].
#[derive(Clone, Copy, Debug)]
pub struct HdrDecalsConfig {
    /// Global wet specular multiplier across all decals (`1.0` default).
    pub global_wet_spec: f32,
    /// Smoothstep width in `dot(surface_normal, proj_axis)` above each decal's `min_normal_cos`.
    pub angle_fade_width: f32,
    /// Optional extra spotlight for custom deferred flashlight projectors.
    pub extra_spot: HdrExtraSpot,
}

impl Default for HdrDecalsConfig {
    fn default() -> Self {
        Self {
            global_wet_spec: 1.0,
            angle_fade_width: 0.25,
            extra_spot: HdrExtraSpot::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct DecalsHdrUniform {
    pub params: [f32; 4],
    pub extra_spot_pos: [f32; 4],
    pub extra_spot_dir: [f32; 4],
    pub extra_spot_col: [f32; 4],
}

const _: () = assert!(size_of::<DecalsHdrUniform>() == 64);

pub struct DecalsCameraSlot {
    pub key: (u64, u64, u64),
    pub bg: w::BindGroup,
}

/// Reusable linear-HDR deferred projected OBB decal pass for `LightingPipeline` `effects` hooks.
pub struct HdrDecalsPass {
    pub bgl: w::BindGroupLayout,
    pub pipeline: LazyRender,
    pub uniform: w::Buffer,
    pub instances: w::Buffer,
    pub capacity: usize,
    pub buf_gen: u64,
    pub sampler: w::Sampler,
    pub fallback_albedo_tex: w::Texture,
    pub albedo_view: w::TextureView,
    pub has_albedo_tex: bool,
    pub albedo_gen: u64,
    pub slots: [Option<DecalsCameraSlot>; 2],
    pub next_slot: usize,
}

impl HdrDecalsPass {
    pub fn new(device: &w::Device, lit_bgl: &w::BindGroupLayout, capacity: usize) -> Self {
        let capacity = capacity.max(16);
        let bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela-lighting decals_hdr bgl"),
            entries: &[
                w::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: w::BufferSize::new(size_of::<DecalsHdrUniform>() as u64),
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: w::ShaderStages::VERTEX_FRAGMENT,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: w::BufferSize::new(size_of::<DecalInstance>() as u64),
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
                        sample_type: w::TextureSampleType::Uint,
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Texture {
                        sample_type: w::TextureSampleType::Float { filterable: true },
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: w::ShaderStages::FRAGMENT,
                    ty: w::BindingType::Sampler(w::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting decals_hdr layout"),
            bind_group_layouts: &[Some(lit_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        // SAFETY: build-time validated GLSL 450 against `decals_hdr_contract`.
        let module = unsafe {
            crate::gpu_layouts::create_trusted_shader_module(
                device,
                Some("vela-lighting decals_hdr"),
                DECALS_HDR_SHADER,
            )
        };
        let pipeline = LazyPipeline::slow(device, move |device| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("vela-lighting decals_hdr pipeline"),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some("decals_hdr_vs"),
                    buffers: &[],
                    compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
                },
                fragment: Some(w::FragmentState {
                    module: &module,
                    entry_point: Some("decals_hdr_fs"),
                    targets: &[Some(w::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: Some(w::BlendState::ALPHA_BLENDING),
                        // Preserve `hdr_view` alpha intact for `mip-blur`!
                        write_mask: w::ColorWrites::COLOR,
                    })],
                    compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
                }),
                primitive: w::PrimitiveState {
                    topology: w::PrimitiveTopology::TriangleList,
                    // Render back faces with reverse-Z `LessEqual` so camera-inside-OBB never clips.
                    cull_mode: Some(w::Face::Front),
                    ..Default::default()
                },
                depth_stencil: Some(w::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(w::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: w::MultisampleState::default(),
                multiview_mask: None,
                cache: vela_shader::pipeline_cache!(device),
            })
        })
        .ahead();
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting decals_hdr uniform"),
            size: size_of::<DecalsHdrUniform>() as u64,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instances = Self::create_instance_buffer(device, capacity);
        let sampler = device.create_sampler(&w::SamplerDescriptor {
            label: Some("vela-lighting decals_hdr sampler"),
            mag_filter: w::FilterMode::Linear,
            min_filter: w::FilterMode::Linear,
            mipmap_filter: w::MipmapFilterMode::Linear,
            address_mode_u: w::AddressMode::ClampToEdge,
            address_mode_v: w::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let fallback_albedo_tex = device.create_texture(&w::TextureDescriptor {
            label: Some("vela-lighting decals_hdr fallback"),
            size: w::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::Rgba8UnormSrgb,
            usage: w::TextureUsages::TEXTURE_BINDING | w::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let albedo_view = fallback_albedo_tex.create_view(&Default::default());
        Self {
            bgl,
            pipeline,
            uniform,
            instances,
            capacity,
            buf_gen: 1,
            sampler,
            fallback_albedo_tex,
            albedo_view,
            has_albedo_tex: false,
            albedo_gen: 1,
            slots: [None, None],
            next_slot: 0,
        }
    }

    pub fn create_instance_buffer(device: &w::Device, capacity: usize) -> w::Buffer {
        device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting decals_hdr instances"),
            size: (capacity.max(1) * size_of::<DecalInstance>()) as u64,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Bind an optional RGBA decal atlas/texture (`None` reverts to procedural splatter masks).
    pub fn set_albedo_texture(&mut self, view: Option<w::TextureView>) {
        match view {
            Some(v) => {
                self.albedo_view = v;
                self.has_albedo_tex = true;
            }
            None => {
                self.albedo_view = self.fallback_albedo_tex.create_view(&Default::default());
                self.has_albedo_tex = false;
            }
        }
        self.albedo_gen = self.albedo_gen.wrapping_add(1);
    }

    /// Upload decal instances and pass configuration.
    pub fn prepare(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        decals: &[DecalInstance],
        config: HdrDecalsConfig,
    ) {
        if decals.len() > self.capacity {
            let cap = decals.len().next_power_of_two().max(16);
            self.instances = Self::create_instance_buffer(device, cap);
            self.capacity = cap;
            self.buf_gen = self.buf_gen.wrapping_add(1);
        }
        if !decals.is_empty() {
            queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(decals));
        }
        let [spot_pos, spot_dir, spot_col] = config.extra_spot.pack();
        let u = DecalsHdrUniform {
            params: [
                if self.has_albedo_tex { 1.0 } else { 0.0 },
                config.global_wet_spec,
                config.angle_fade_width,
                0.0,
            ],
            extra_spot_pos: spot_pos,
            extra_spot_dir: spot_dir,
            extra_spot_col: spot_col,
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
    }

    /// Encode deferred OBB decals into `screen.hdr_view` against `screen.depth_view` and `screen.vis_view`.
    /// Attaches `screen.depth_view` as a read-only depth attachment (`depth_ops: None`, reverse-Z
    /// `CompareFunction::LessEqual` on cube back faces) for early-Z OBB culling while simultaneously
    /// sampling `scene_depth` in the fragment shader for exact world-position reconstruction.
    pub fn encode(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        lit_bg: &w::BindGroup,
        screen: &ScreenTargets,
        count: u32,
    ) {
        if count == 0 {
            return;
        }
        let key = (screen.generation, self.albedo_gen, self.buf_gen);
        let slot_idx = if let Some(idx) = self
            .slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|slot| slot.key == key))
        {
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
            let bg = device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela-lighting decals_hdr bg"),
                layout: &self.bgl,
                entries: &[
                    w::BindGroupEntry {
                        binding: 0,
                        resource: self.uniform.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 1,
                        resource: self.instances.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 2,
                        resource: w::BindingResource::TextureView(&screen.depth_view),
                    },
                    w::BindGroupEntry {
                        binding: 3,
                        resource: w::BindingResource::TextureView(&screen.vis_view),
                    },
                    w::BindGroupEntry {
                        binding: 4,
                        resource: w::BindingResource::TextureView(&self.albedo_view),
                    },
                    w::BindGroupEntry {
                        binding: 5,
                        resource: w::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            self.slots[idx] = Some(DecalsCameraSlot { key, bg });
            idx
        };
        let Some(slot) = self.slots[slot_idx].as_ref() else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting decals_hdr"),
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
        pass.set_bind_group(1, &slot.bg, &[]);
        pass.draw(0..36, 0..count);
    }
}
