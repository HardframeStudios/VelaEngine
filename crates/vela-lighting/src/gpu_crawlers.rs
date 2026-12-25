//! Reusable linear-HDR procedural segmented-tube crawler renderer sharing [`crate::LitRenderer`]'s
//! Group 0 lighting (`lit_bg`: CSM static+movable shadows, clustered Point/Spot/RectArea lights,
//! local shadows, IBL, `STAGE_HEIGHT_FOG`) and supporting both intact worms and variable-length
//! severed/wounded worm chunks via optional per-instance [`CrawlerChunkMeta`].

use crate::{
    HdrExtraSpot,
    gpu_targets::{DEPTH_FORMAT, HDR_FORMAT, ScreenTargets, VIS_FORMAT},
};
use bytemuck::{Pod, Zeroable};
use vela_shader::{LazyPipeline, LazyRender};
use wgpu as w;

pub const CRAWLERS_HDR_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/crawlers_hdr.wgsl"));
pub const SIDES: u32 = 8;

/// Per-instance variable-length chunk descriptor for torn/severed/wounded segmented creatures.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CrawlerChunkMeta {
    /// Starting index inside the uploaded `spines` storage buffer.
    pub bead_offset: u32,
    /// Number of beads in this chunk (`>= 2`).
    pub bead_count: u32,
    /// Bit 0: head end is torn/severed; Bit 1: tail end is torn/severed.
    pub cap_flags: u32,
    /// Global bead coordinate `u` of `bead_offset` (preserves clitellum & tail taper on rear halves).
    pub u_start: f32,
    /// Global `u` coordinate of localized wound (`< 0.0` disables wound shading).
    pub wound_u: f32,
    /// Wound severity in `[0.0, 1.0]`.
    pub wound_severity: f32,
    /// Per-instance surface wetness in `[0.0, 1.0]` (interpolates roughness toward `wetness_roughness`).
    pub wetness: f32,
    /// Original intact creature bead count (e.g. `14.0`) for consistent tail taper across halves.
    pub total_beads: f32,
    /// Azimuth angle (radians around the spine) for directional side-carved bullet gashes.
    pub wound_angle: f32,
    pub _pad: [f32; 3],
}

impl Default for CrawlerChunkMeta {
    fn default() -> Self {
        Self {
            bead_offset: 0,
            bead_count: 14,
            cap_flags: 0,
            u_start: 0.0,
            wound_u: -100.0,
            wound_severity: 0.0,
            wetness: 0.0,
            total_beads: 14.0,
            wound_angle: 0.0,
            _pad: [0.0; 3],
        }
    }
}

const _: () = assert!(size_of::<CrawlerChunkMeta>() == 48);

/// Tunable material & geometry parameters for [`CrawlerHdrPass`].
#[derive(Clone, Copy, Debug)]
pub struct CrawlerHdrConfig {
    /// Rest link length between consecutive beads (`Settings::link`).
    pub link: f32,
    /// Base tube radius (`Settings::radius`).
    pub radius: f32,
    /// Surface roughness (`0.05..=0.95`).
    pub roughness: f32,
    /// Surface metallic factor (`0.0..=1.0`).
    pub metallic: f32,
    /// Dark/shadow skin albedo (linear RGB).
    pub color_a: [f32; 3],
    /// Bright/tinted skin albedo (linear RGB).
    pub color_b: [f32; 3],
    /// Clitellum saddle albedo (linear RGB).
    pub saddle_color: [f32; 3],
    /// Clitellum saddle blend factor (`0.0..=1.0`).
    pub saddle_mix: f32,
    /// Clitellum smoothstep range `[in0, in1, out0, out1]` in bead coordinates `u`.
    pub clitellum_range: [f32; 4],
    /// Strength of procedural annuli normal perturbation (`0.0..=0.6`).
    pub annuli_strength: f32,
    /// Spatial frequency of procedural annuli rings (`14.5` default).
    pub annuli_freq: f32,
    /// Specular lobe intensity multiplier (scales direct & environment specular; `1.0` = neutral).
    pub specular_boost: f32,
    /// Wrap-around subsurface scattering contribution (`0.0` disables).
    pub wrap_sss: f32,
    /// Minimum wet roughness target for moist/wounded surfaces (`0.04..=roughness`).
    pub wetness_roughness: f32,
    /// Head-tip darkening factor (`0.0..=1.0`).
    pub head_darken: f32,
    /// Dorsal/ventral body striping strength (`0.0..=1.0`).
    pub stripe_strength: f32,
    /// Exposed wet internal liquid core albedo (linear RGB) for torn ends and wounds.
    pub internal_core_color: [f32; 3],
    /// Optional extra spotlight for custom deferred flashlight projectors.
    pub extra_spot: HdrExtraSpot,
    /// Default number of beads per worm in whole-worm mode (usually `14`).
    pub bead_count: u32,
    /// Baseline surface wetness in `[0.0, 1.0]` used in non-chunk whole-worm mode.
    pub wetness: f32,
    /// Animation time in seconds (drives exposed internal core pulsing when `core_bulge > 0`).
    pub time: f32,
    /// Outward radial flare at torn cross-section collars (`0.0` disables).
    pub tear_flare: f32,
    /// Jagged radial displacement amplitude at torn cross-sections (`0.0` disables).
    pub tear_jaggedness: f32,
    /// Pulsing exposed liquid-core outward bulge at torn caps (`0.0` disables).
    pub core_bulge: f32,
    /// Directional side-carved gash indentation depth at `wound_u` / `wound_angle` (`0.0` disables).
    pub wound_gash_depth: f32,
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
            saddle_color: [0.45, 0.06, 0.08],
            saddle_mix: 0.65,
            clitellum_range: [2.6, 3.05, 3.65, 4.05],
            annuli_strength: 0.28,
            annuli_freq: 14.5,
            specular_boost: 1.0,
            wrap_sss: 0.35,
            wetness_roughness: 0.10,
            head_darken: 0.28,
            stripe_strength: 0.16,
            internal_core_color: [0.14, 0.006, 0.005],
            extra_spot: HdrExtraSpot::default(),
            bead_count: 14,
            wetness: 0.0,
            time: 0.0,
            tear_flare: 0.0,
            tear_jaggedness: 0.0,
            core_bulge: 0.0,
            wound_gash_depth: 0.0,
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
    pub saddle_params: [f32; 4],
    pub style_params: [f32; 4],
    pub clitellum: [f32; 4],
    pub core_color: [f32; 4],
    pub extra_spot_pos: [f32; 4],
    pub extra_spot_dir: [f32; 4],
    pub extra_spot_col: [f32; 4],
    pub gore_params: [f32; 4],
}

const _: () = assert!(size_of::<CrawlerHdrUniform>() == 192);

/// Build the index buffer for a segmented tube of `bead_count` beads (matching `crawlers_hdr.glsl`).
pub fn crawler_tube_indices(bead_count: u32) -> Vec<u16> {
    let beads = bead_count.clamp(2, (u16::MAX as u32 / SIDES - 5) / 2 + 1);
    let rings = (beads - 1) * 2 + 5;
    let mut indices = Vec::with_capacity(((rings - 1) * SIDES * 6) as usize);
    for ring in 0..rings - 1 {
        let base = (ring * SIDES) as u16;
        let next = ((ring + 1) * SIDES) as u16;
        for side in 0..SIDES as u16 {
            let s1 = (side + 1) % SIDES as u16;
            indices.extend_from_slice(&[
                base + side,
                next + side,
                next + s1,
                base + side,
                next + s1,
                base + s1,
            ]);
        }
    }
    indices
}

/// Reusable linear-HDR crawler render pass for `LightingPipeline` `effects` hooks.
pub struct CrawlerHdrPass {
    pub bgl: w::BindGroupLayout,
    pub pipeline: LazyRender,
    pub uniform: w::Buffer,
    pub spines: w::Buffer,
    pub chunks: w::Buffer,
    pub spine_capacity: usize,
    pub chunk_capacity: usize,
    pub bg: w::BindGroup,
    pub indices: w::Buffer,
    pub index_count: u32,
    pub bead_count: u32,
}

impl CrawlerHdrPass {
    /// Allocate a crawler HDR pass with default `bead_count = 14`.
    pub fn new(device: &w::Device, lit_bgl: &w::BindGroupLayout, capacity_beads: usize) -> Self {
        Self::with_bead_count(device, lit_bgl, capacity_beads, 14)
    }

    /// Allocate a crawler HDR pass with an explicit initial `bead_count`.
    pub fn with_bead_count(
        device: &w::Device,
        lit_bgl: &w::BindGroupLayout,
        capacity_beads: usize,
        bead_count: u32,
    ) -> Self {
        let bead_count = bead_count.max(2);
        let spine_capacity = capacity_beads.max(bead_count as usize);
        let chunk_capacity = (spine_capacity / bead_count as usize).max(16);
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
                w::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: w::ShaderStages::VERTEX,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: w::BufferSize::new(size_of::<CrawlerChunkMeta>() as u64),
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting crawlers_hdr layout"),
            bind_group_layouts: &[Some(lit_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        // SAFETY: build-time validated GLSL 450 against `crawlers_hdr_contract`.
        let module = unsafe {
            crate::gpu_layouts::create_trusted_shader_module(
                device,
                Some("vela-lighting crawlers_hdr"),
                CRAWLERS_HDR_SHADER,
            )
        };
        let pipeline = LazyPipeline::slow(device, move |device| {
            device.create_render_pipeline(&w::RenderPipelineDescriptor {
                label: Some("vela-lighting crawlers_hdr pipeline"),
                layout: Some(&layout),
                vertex: w::VertexState {
                    module: &module,
                    entry_point: Some("skin_hdr_vs"),
                    buffers: &[],
                    compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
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
                    compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
                }),
                primitive: w::PrimitiveState {
                    topology: w::PrimitiveTopology::TriangleList,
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
                multisample: w::MultisampleState::default(),
                multiview_mask: None,
                cache: vela_shader::pipeline_cache!(device),
            })
        })
        .ahead();
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting crawlers_hdr uniform"),
            size: size_of::<CrawlerHdrUniform>() as u64,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let spines = Self::create_spine_buffer(device, spine_capacity);
        let chunks = Self::create_chunk_buffer(device, chunk_capacity);
        let bg = Self::build_bg(device, &bgl, &uniform, &spines, &chunks);
        let (indices, index_count) = Self::create_index_buffer(device, bead_count);
        Self {
            bgl,
            pipeline,
            uniform,
            spines,
            chunks,
            spine_capacity,
            chunk_capacity,
            bg,
            indices,
            index_count,
            bead_count,
        }
    }

    pub fn create_spine_buffer(device: &w::Device, capacity_beads: usize) -> w::Buffer {
        device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting crawlers_hdr spines"),
            size: (capacity_beads.max(2) * 48) as u64,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn create_chunk_buffer(device: &w::Device, capacity_chunks: usize) -> w::Buffer {
        device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting crawlers_hdr chunks"),
            size: (capacity_chunks.max(1) * size_of::<CrawlerChunkMeta>()) as u64,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn build_bg(
        device: &w::Device,
        bgl: &w::BindGroupLayout,
        uniform: &w::Buffer,
        spines: &w::Buffer,
        chunks: &w::Buffer,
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
                w::BindGroupEntry {
                    binding: 2,
                    resource: chunks.as_entire_binding(),
                },
            ],
        })
    }

    pub fn create_index_buffer(device: &w::Device, bead_count: u32) -> (w::Buffer, u32) {
        use w::util::DeviceExt;
        let ids = crawler_tube_indices(bead_count);
        let buf = device.create_buffer_init(&w::util::BufferInitDescriptor {
            label: Some("vela-lighting crawlers_hdr indices"),
            contents: bytemuck::cast_slice(&ids),
            usage: w::BufferUsages::INDEX,
        });
        (buf, ids.len() as u32)
    }

    pub fn build_uniform(config: CrawlerHdrConfig, use_chunks: bool) -> CrawlerHdrUniform {
        let [spot_pos, spot_dir, spot_col] = config.extra_spot.pack();
        CrawlerHdrUniform {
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
            extra: [
                config.bead_count.max(2) as f32,
                if use_chunks { 1.0 } else { 0.0 },
                config.wrap_sss,
                config.wetness_roughness,
            ],
            saddle_params: [
                config.saddle_color[0],
                config.saddle_color[1],
                config.saddle_color[2],
                config.saddle_mix,
            ],
            style_params: [
                config.head_darken,
                config.stripe_strength,
                config.annuli_freq,
                config.wetness.clamp(0.0, 1.0),
            ],
            clitellum: config.clitellum_range,
            core_color: [
                config.internal_core_color[0],
                config.internal_core_color[1],
                config.internal_core_color[2],
                config.time,
            ],
            extra_spot_pos: spot_pos,
            extra_spot_dir: spot_dir,
            extra_spot_col: spot_col,
            gore_params: [
                config.tear_flare.max(0.0),
                config.tear_jaggedness.max(0.0),
                config.core_bulge.max(0.0),
                config.wound_gash_depth.clamp(0.0, 0.9),
            ],
        }
    }

    /// Upload packed `Spine` (`[[f32; 4]; 3]`) records and uniform config for uniform-length intact worms.
    pub fn prepare(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        spines: &[[[f32; 4]; 3]],
        config: CrawlerHdrConfig,
    ) {
        let beads = config.bead_count.max(2);
        if beads != self.bead_count {
            let (indices, index_count) = Self::create_index_buffer(device, beads);
            self.indices = indices;
            self.index_count = index_count;
            self.bead_count = beads;
        }
        if spines.len() > self.spine_capacity {
            let cap = spines.len().next_power_of_two().max(beads as usize);
            self.spines = Self::create_spine_buffer(device, cap);
            self.spine_capacity = cap;
            self.bg = Self::build_bg(device, &self.bgl, &self.uniform, &self.spines, &self.chunks);
        }
        if !spines.is_empty() {
            queue.write_buffer(&self.spines, 0, bytemuck::cast_slice(spines));
        }
        let u = Self::build_uniform(config, false);
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
    }

    /// Upload packed `Spine` records AND per-instance [`CrawlerChunkMeta`] descriptors for
    /// mixed intact + torn/severed variable-length creature chunks rendered in one draw call.
    /// Pass `chunks.len() as u32` as `instance_count` to [`Self::encode`] / `draw_crawlers_hdr`.
    pub fn prepare_chunks(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        spines: &[[[f32; 4]; 3]],
        chunks: &[CrawlerChunkMeta],
        config: CrawlerHdrConfig,
    ) {
        let max_beads = chunks
            .iter()
            .map(|c| c.bead_count)
            .max()
            .unwrap_or(config.bead_count)
            .max(2);
        if max_beads > self.bead_count {
            let (indices, index_count) = Self::create_index_buffer(device, max_beads);
            self.indices = indices;
            self.index_count = index_count;
            self.bead_count = max_beads;
        }
        let mut rebind = false;
        if spines.len() > self.spine_capacity {
            let cap = spines.len().next_power_of_two().max(max_beads as usize);
            self.spines = Self::create_spine_buffer(device, cap);
            self.spine_capacity = cap;
            rebind = true;
        }
        if chunks.len() > self.chunk_capacity {
            let cap = chunks.len().next_power_of_two().max(16);
            self.chunks = Self::create_chunk_buffer(device, cap);
            self.chunk_capacity = cap;
            rebind = true;
        }
        if rebind {
            self.bg = Self::build_bg(device, &self.bgl, &self.uniform, &self.spines, &self.chunks);
        }
        if !spines.is_empty() {
            queue.write_buffer(&self.spines, 0, bytemuck::cast_slice(spines));
        }
        if !chunks.is_empty() {
            queue.write_buffer(&self.chunks, 0, bytemuck::cast_slice(chunks));
        }
        let u = Self::build_uniform(config, true);
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&u));
    }

    /// Encode the linear-HDR crawler draw into `screen.hdr_view` + `screen.vis_view` with reverse-Z depth.
    pub fn encode(
        &self,
        encoder: &mut w::CommandEncoder,
        lit_bg: &w::BindGroup,
        screen: &ScreenTargets,
        worm_count: u32,
    ) {
        if worm_count == 0 || self.index_count == 0 {
            return;
        }
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela-lighting crawlers_hdr"),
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
        pass.set_bind_group(1, &self.bg, &[]);
        pass.set_index_buffer(self.indices.slice(..), w::IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, 0..worm_count);
    }
}
