//! `LightingPipeline`-integrated linear HDR crawler pass (`feature = "crawlers"`).
//!
//! Shares Group 0 (`LitRenderer::lit_bg`) for TAA-jittered clip projection, clustered
//! Point/Spot/`RectAreaLight` evaluation, local shadows, spot cookies, CSM directional
//! lighting, IBL, and distance fog. Writes linear HDR to `ScreenTargets::hdr_view`,
//! tests/writes reverse-Z `ScreenTargets::depth_view`, and clears `ScreenTargets::vis_view`
//! pixels under moving worms so TAA does not reproject stale background motion vectors.

use crate::gpu_targets::{DEPTH_FORMAT, HDR_FORMAT, ScreenTargets, VIS_FORMAT};
use bytemuck::{Pod, Zeroable};
use wgpu as w;
use wgpu::util::DeviceExt;

pub const CRAWLERS_HDR_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/crawlers_hdr.wgsl"));

/// Number of radial segments around each worm ring (matches `crawlers_hdr.glsl`).
pub const CRAWLER_SIDES: u16 = 8;

/// Tunable visual parameters for [`CrawlerHdrPass`].
#[derive(Clone, Copy, Debug)]
pub struct CrawlerHdrConfig {
    pub link: f32,
    pub radius: f32,
    pub roughness: f32,
    pub metallic: f32,
    pub color_a: [f32; 3],
    pub color_b: [f32; 3],
    pub annuli_strength: f32,
    pub specular_boost: f32,
    pub bead_count: u32,
}

impl Default for CrawlerHdrConfig {
    fn default() -> Self {
        Self {
            link: 0.111,
            radius: 0.047,
            roughness: 0.24,
            metallic: 0.0,
            color_a: [0.155, 0.008, 0.028],
            color_b: [0.66, 0.106, 0.155],
            annuli_strength: 0.28,
            specular_boost: 1.0,
            bead_count: 14,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct CrawlerHdrUniform {
    pub params: [f32; 4],
    pub color_a: [f32; 4],
    pub color_b: [f32; 4],
    pub extra: [f32; 4],
}

const _: () = assert!(size_of::<CrawlerHdrUniform>() == 64);

/// Build the triangle index list for an 8-sided capsule-capped worm tube with `beads` spine nodes.
pub fn build_tube_indices(beads: u32) -> Vec<u16> {
    let beads = beads.max(2);
    let rings = 2 * (beads - 1) + 4;
    let mut indices = Vec::with_capacity(6 * CRAWLER_SIDES as usize * rings as usize);
    for ring in 0..rings as u16 {
        let a = ring * CRAWLER_SIDES;
        let b = a + CRAWLER_SIDES;
        for s in 0..CRAWLER_SIDES {
            let n = (s + 1) % CRAWLER_SIDES;
            indices.extend_from_slice(&[a + s, a + n, b + s, a + n, b + n, b + s]);
        }
    }
    indices
}

/// Reusable linear-HDR crawler render pass for `LightingPipeline` `effects` hooks.
pub struct CrawlerHdrPass {
    pub bgl: w::BindGroupLayout,
    pub pipeline: w::RenderPipeline,
    pub uniform: w::Buffer,
    pub spines: w::Buffer,
    pub indices: w::Buffer,
    pub group: w::BindGroup,
    pub capacity_beads: usize,
    pub index_count: u32,
    pub bead_count: u32,
}

impl CrawlerHdrPass {
    pub fn new(device: &w::Device, lit_bgl: &w::BindGroupLayout, capacity_beads: usize) -> Self {
        let capacity_beads = capacity_beads.max(14);
        let bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela-lighting crawlers_hdr bgl"),
            entries: &[
                w::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: w::ShaderStages::VERTEX_FRAGMENT,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: w::BufferSize::new(size_of::<CrawlerHdrUniform>() as u64),
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: w::ShaderStages::VERTEX,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: w::BufferSize::new(48),
                    },
                    count: None,
                },
            ],
        });
        let module = vela_shader::create_checked_shader_module(
            device,
            Some("vela-lighting crawlers_hdr"),
            CRAWLERS_HDR_SHADER,
        );
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting crawlers_hdr layout"),
            bind_group_layouts: &[Some(lit_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&w::RenderPipelineDescriptor {
            label: Some("vela-lighting crawlers_hdr pipeline"),
            layout: Some(&layout),
            vertex: w::VertexState {
                module: &module,
                entry_point: Some("skin_hdr_vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(w::FragmentState {
                module: &module,
                entry_point: Some("skin_hdr_fs"),
                targets: &[
                    Some(w::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: None,
                        write_mask: w::ColorWrites::ALL,
                    }),
                    Some(w::ColorTargetState {
                        format: VIS_FORMAT,
                        blend: None,
                        write_mask: w::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            primitive: w::PrimitiveState {
                cull_mode: Some(w::Face::Back),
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
            cache: None,
        });

        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting crawlers_hdr uniform"),
            size: size_of::<CrawlerHdrUniform>() as u64,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let spines = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting crawlers_hdr spines"),
            size: (capacity_beads * 48) as u64,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bead_count = 14;
        let idx_data = build_tube_indices(bead_count);
        let index_count = idx_data.len() as u32;
        let indices = device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("vela-lighting crawlers_hdr indices"),
            contents: bytemuck::cast_slice(&idx_data),
            usage: w::BufferUsages::INDEX,
        });
        let group = Self::create_bind_group(device, &bgl, &uniform, &spines);
        Self {
            bgl,
            pipeline,
            uniform,
            spines,
            indices,
            group,
            capacity_beads,
            index_count,
            bead_count,
        }
    }

    pub fn create_bind_group(
        device: &w::Device,
        bgl: &w::BindGroupLayout,
        uniform: &w::Buffer,
        spines: &w::Buffer,
    ) -> w::BindGroup {
        device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting crawlers_hdr bg"),
            layout: bgl,
            entries: &[
                w::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                w::BindGroupEntry {
                    binding: 1,
                    resource: spines.as_entire_binding(),
                },
            ],
        })
    }

    /// Upload uniform parameters and packed `Spine` beads (`[[f32; 4]; 3]` each).
    /// Zero allocations once `capacity_beads >= spines.len()` and `bead_count` is unchanged.
    pub fn prepare(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        spines: &[[[f32; 4]; 3]],
        config: CrawlerHdrConfig,
    ) {
        let beads = config.bead_count.max(2);
        if beads != self.bead_count {
            let idx_data = build_tube_indices(beads);
            self.index_count = idx_data.len() as u32;
            self.indices = device.create_buffer_init(&w::util::BufferInitDescriptor {
                label: Some("vela-lighting crawlers_hdr indices"),
                contents: bytemuck::cast_slice(&idx_data),
                usage: w::BufferUsages::INDEX,
            });
            self.bead_count = beads;
        }
        if spines.len() > self.capacity_beads {
            let new_cap = spines.len().next_power_of_two().max(beads as usize);
            self.spines = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela-lighting crawlers_hdr spines"),
                size: (new_cap * 48) as u64,
                usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.group = Self::create_bind_group(device, &self.bgl, &self.uniform, &self.spines);
            self.capacity_beads = new_cap;
        }
        let u = CrawlerHdrUniform {
            params: [
                config.link,
                config.radius,
                config.roughness,
                config.metallic,
            ],
            color_a: [
                config.color_a[0],
                config.color_a[1],
                config.color_a[2],
                config.annuli_strength,
            ],
            color_b: [
                config.color_b[0],
                config.color_b[1],
                config.color_b[2],
                config.specular_boost,
            ],
            extra: [beads as f32, 0., 0., 0.],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
        if !spines.is_empty() {
            queue.write_buffer(&self.spines, 0, bytemuck::cast_slice(spines));
        }
    }

    /// Encode the linear HDR crawler pass into `screen.hdr_view` + `screen.vis_view` with reverse-Z depth.
    pub fn encode(
        &self,
        encoder: &mut w::CommandEncoder,
        lit_bg: &w::BindGroup,
        screen: &ScreenTargets,
        worm_count: u32,
    ) {
        if worm_count == 0 {
            return;
        }
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting crawlers hdr"),
            color_attachments: &[
                Some(w::RenderPassColorAttachment {
                    view: &screen.hdr_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations {
                        load: w::LoadOp::Load,
                        store: w::StoreOp::Store,
                    },
                }),
                Some(w::RenderPassColorAttachment {
                    view: &screen.vis_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: w::Operations {
                        load: w::LoadOp::Load,
                        store: w::StoreOp::Store,
                    },
                }),
            ],
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &screen.depth_view,
                depth_ops: Some(w::Operations {
                    load: w::LoadOp::Load,
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, lit_bg, &[]);
        pass.set_bind_group(1, &self.group, &[]);
        pass.set_index_buffer(self.indices.slice(..), w::IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, 0..worm_count);
    }
}
