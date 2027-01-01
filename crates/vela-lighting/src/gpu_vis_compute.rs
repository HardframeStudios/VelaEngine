//! 8x8 tile-classified split compute visibility shading with indirect dispatch
//! (Sky-Only / Fast Low-Register Opaque / Full PBR queues).

use crate::{
    gpu::{LitRenderer, MeshStreamRef},
    gpu_layouts::{create_trusted_shader_module, uniform_buffer},
    gpu_prewarm::lazy_compute,
    gpu_timers::SLOT_LIGHTING,
    vis_compute_contracts::{vis_classify_contract, vis_compute_shade_contract},
};
use glam::Vec3;
use vela_shader::LazyCompute;
use wgpu as w;
use wgpu::util::DeviceExt;

pub const VIS_CLASSIFY_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/vis_classify.wgsl"));
pub const VIS_COMPUTE_SHADE_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/vis_compute_shade.wgsl"));

/// Initial per-queue tile capacity (covers up to 2560x1440 without reallocation).
pub const INITIAL_TILE_CAPACITY: u32 = 65_536;
/// Byte offset of sky indirect dispatch arguments inside `dispatch_args`.
pub const DISPATCH_SKY_OFFSET: u64 = 0;
/// Byte offset of fast-opaque indirect dispatch arguments inside `dispatch_args`.
pub const DISPATCH_FAST_OFFSET: u64 = 16;
/// Byte offset of full-PBR indirect dispatch arguments inside `dispatch_args`.
pub const DISPATCH_FULL_OFFSET: u64 = 32;

/// Uniform payload matching `ClassifyUniform` in `vis_classify.glsl` (`48 B`).
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VisClassifyUniform {
    /// `rgb` = linear clear color, `w` = `ssr_roughness_cutoff`.
    pub clear_color: [f32; 4],
    /// `[width, height, tile_stride, split_fast_opaque]`.
    pub dims: [u32; 4],
    /// `[distance_blur_clear_alpha_zero, 0, 0, 0]`.
    pub opts: [u32; 4],
}

/// Uniform payload matching `ShadeUniform` in `vis_compute_shade.glsl` (`32 B`).
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VisShadeUniform {
    /// `rgb` = linear clear color, `w` = clear alpha (`0.0` if distance blur else `1.0`).
    pub clear_color: [f32; 4],
    /// `[tile_stride, 0, 0, 0]`.
    pub opts: [u32; 4],
}

const _: () = assert!(size_of::<VisClassifyUniform>() == 48);
const _: () = assert!(size_of::<VisShadeUniform>() == 32);

/// Copy uniform payload into `dst` only when raw bytes changed since the previous upload.
pub fn upload_uniform_bytes<const N: usize>(
    device: &w::Device,
    encoder: &mut w::CommandEncoder,
    dst: &w::Buffer,
    last: &mut Option<[u8; N]>,
    bytes: &[u8],
) {
    if bytes.len() != N {
        return;
    }
    let mut next = [0u8; N];
    next.copy_from_slice(bytes);
    if *last == Some(next) {
        return;
    }
    let staging = device.create_buffer_init(&w::util::BufferInitDescriptor {
        label: Some("vela-lighting vis compute uniform staging"),
        contents: &next,
        usage: w::BufferUsages::COPY_SRC,
    });
    encoder.copy_buffer_to_buffer(&staging, 0, dst, 0, N as u64);
    *last = Some(next);
}

/// Shared bind-group layouts and lazy compute pipelines for exact compute visibility shading (`render-hybrid`).
#[derive(Clone)]
pub struct VisComputePipelines {
    pub classify_bgl: w::BindGroupLayout,
    pub shade_bgl: w::BindGroupLayout,
    pub reset_pipeline: LazyCompute,
    pub classify_pipeline: LazyCompute,
    pub prepare_pipeline: LazyCompute,
    pub sky_pipeline: LazyCompute,
    pub fast_pipeline: LazyCompute,
    pub full_pipeline: LazyCompute,
}

impl VisComputePipelines {
    pub fn new(
        device: &w::Device,
        lit_compute_bgl: &w::BindGroupLayout,
        instances_bgl: &w::BindGroupLayout,
    ) -> Self {
        let classify_bgl = vis_classify_contract().create_bind_group_layout(
            device,
            0,
            Some("vela-lighting vis classify bgl"),
        );
        let shade_bgl = vis_compute_shade_contract().create_bind_group_layout(
            device,
            2,
            Some("vela-lighting vis compute shade bgl"),
        );
        let classify_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting vis classify pl"),
            bind_group_layouts: &[Some(&classify_bgl), Some(instances_bgl)],
            immediate_size: 0,
        });
        let shade_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting vis compute shade pl"),
            bind_group_layouts: &[Some(lit_compute_bgl), Some(instances_bgl), Some(&shade_bgl)],
            immediate_size: 0,
        });
        // SAFETY: Build-time Naga-validated GLSL matching vis_classify_contract().
        let classify_mod = unsafe {
            create_trusted_shader_module(
                device,
                Some("vela-lighting vis_classify"),
                VIS_CLASSIFY_SHADER,
            )
        };
        // SAFETY: Build-time Naga-validated GLSL matching vis_compute_shade_contract().
        let shade_mod = unsafe {
            create_trusted_shader_module(
                device,
                Some("vela-lighting vis_compute_shade"),
                VIS_COMPUTE_SHADE_SHADER,
            )
        };
        let reset_pipeline = lazy_compute(
            device,
            "vela-lighting vis_reset_cs",
            &classify_pl,
            &classify_mod,
            "vis_reset_cs",
        );
        let classify_pipeline = lazy_compute(
            device,
            "vela-lighting vis_classify_cs",
            &classify_pl,
            &classify_mod,
            "vis_classify_cs",
        );
        let prepare_pipeline = lazy_compute(
            device,
            "vela-lighting vis_prepare_cs",
            &classify_pl,
            &classify_mod,
            "vis_prepare_cs",
        );
        let sky_pipeline = lazy_compute(
            device,
            "vela-lighting vis_shade_sky_cs",
            &shade_pl,
            &shade_mod,
            "vis_shade_sky_cs",
        );
        let fast_pipeline = lazy_compute(
            device,
            "vela-lighting vis_shade_fast_cs",
            &shade_pl,
            &shade_mod,
            "vis_shade_fast_cs",
        );
        let full_pipeline = lazy_compute(
            device,
            "vela-lighting vis_shade_full_cs",
            &shade_pl,
            &shade_mod,
            "vis_shade_full_cs",
        );
        Self {
            classify_bgl,
            shade_bgl,
            reset_pipeline,
            classify_pipeline,
            prepare_pipeline,
            sky_pipeline,
            fast_pipeline,
            full_pipeline,
        }
    }

    /// Add all 6 tile-classify and split compute shading pipelines to `set`.
    pub fn add_to(&self, set: &mut vela_shader::PipelineSet) {
        set.add(&self.reset_pipeline)
            .add(&self.classify_pipeline)
            .add(&self.prepare_pipeline)
            .add(&self.sky_pipeline)
            .add(&self.fast_pipeline)
            .add(&self.full_pipeline);
    }

    /// Whether all 6 compute visibility shading pipelines are already compiled.
    pub fn all_built(&self) -> bool {
        self.reset_pipeline.is_built()
            && self.classify_pipeline.is_built()
            && self.prepare_pipeline.is_built()
            && self.sky_pipeline.is_built()
            && self.fast_pipeline.is_built()
            && self.full_pipeline.is_built()
    }
}

/// Persistent GPU tile queues and cached bind groups for exact compute visibility shading (`render-hybrid`).
pub struct VisComputeState {
    pub classify_uniform: w::Buffer,
    pub shade_uniform: w::Buffer,
    pub tile_ctrl: w::Buffer,
    pub tile_lists: w::Buffer,
    pub dispatch_args: w::Buffer,
    pub tile_capacity: u32,
    pub tile_lists_gen: u64,
    pub last_classify_bytes: Option<[u8; size_of::<VisClassifyUniform>()]>,
    pub last_shade_bytes: Option<[u8; size_of::<VisShadeUniform>()]>,
    pub classify_bg: Option<w::BindGroup>,
    pub classify_bg_key: (u64, u64, u64, u32),
    pub shade_bg: Option<w::BindGroup>,
    pub shade_bg_key: (u64, u64, u64),
}

impl VisComputeState {
    pub fn create_tile_lists_buffer(device: &w::Device, tile_capacity: u32) -> w::Buffer {
        let words = 4u64 + 3u64 * u64::from(tile_capacity.max(1));
        device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting vis compute tile lists"),
            size: words * 4,
            usage: w::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }

    pub fn new(device: &w::Device) -> Self {
        let classify_uniform = uniform_buffer(
            device,
            "vela-lighting vis classify uniform",
            size_of::<VisClassifyUniform>() as u64,
        );
        let shade_uniform = uniform_buffer(
            device,
            "vela-lighting vis shade uniform",
            size_of::<VisShadeUniform>() as u64,
        );
        let tile_ctrl = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting vis tile ctrl"),
            size: 16,
            usage: w::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dispatch_args = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting vis dispatch args"),
            size: 48,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let tile_capacity = INITIAL_TILE_CAPACITY;
        let tile_lists = Self::create_tile_lists_buffer(device, tile_capacity);

        Self {
            classify_uniform,
            shade_uniform,
            tile_ctrl,
            tile_lists,
            dispatch_args,
            tile_capacity,
            tile_lists_gen: 1,
            last_classify_bytes: None,
            last_shade_bytes: None,
            classify_bg: None,
            classify_bg_key: (0, 0, 0, 0),
            shade_bg: None,
            shade_bg_key: (0, 0, 0),
        }
    }

    /// Grow the single packed 3-queue `tile_lists` buffer when screen dimensions exceed capacity.
    pub fn ensure_tile_capacity(&mut self, device: &w::Device, max_tiles: u32) {
        if max_tiles <= self.tile_capacity {
            return;
        }
        let limits = device.limits();
        let max_bytes = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let max_fit = ((max_bytes.saturating_sub(16) / 12) as u32).max(1);
        let next_cap = max_tiles
            .checked_next_power_of_two()
            .unwrap_or(max_fit)
            .min(max_fit)
            .max(1);
        if next_cap <= self.tile_capacity {
            return;
        }
        self.tile_capacity = next_cap;
        self.tile_lists = Self::create_tile_lists_buffer(device, next_cap);
        self.tile_lists_gen = self.tile_lists_gen.wrapping_add(1);
        self.classify_bg = None;
        self.shade_bg = None;
    }

    /// Build or reuse the Group 0 bind group for `vis_classify.glsl`.
    pub fn ensure_classify_bg(
        &mut self,
        renderer: &LitRenderer,
        pipelines: &VisComputePipelines,
        cell_cap: u32,
    ) {
        let key = (
            renderer.screen.generation,
            renderer.screen.hdr_generation,
            self.tile_lists_gen,
            cell_cap,
        );
        if self.classify_bg.is_some() && self.classify_bg_key == key {
            return;
        }
        let entries = [
            w::BindGroupEntry {
                binding: 0,
                resource: renderer.lit_uniform.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: self.classify_uniform.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 2,
                resource: self.tile_ctrl.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 3,
                resource: self.tile_lists.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 4,
                resource: self.dispatch_args.as_entire_binding(),
            },
            #[cfg(feature = "clustered-lights")]
            w::BindGroupEntry {
                binding: 5,
                resource: renderer.cell_headers.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 6,
                resource: w::BindingResource::TextureView(&renderer.screen.vis_view),
            },
            w::BindGroupEntry {
                binding: 7,
                resource: w::BindingResource::TextureView(&renderer.screen.depth_view),
            },
            #[cfg(feature = "materials")]
            w::BindGroupEntry {
                binding: 8,
                resource: w::BindingResource::TextureView(&renderer.screen.surface_view),
            },
            w::BindGroupEntry {
                binding: 9,
                resource: w::BindingResource::TextureView(&renderer.screen.hdr_view),
            },
            w::BindGroupEntry {
                binding: 10,
                resource: renderer.volumetric.fog_ubo.as_entire_binding(),
            },
        ];
        let bg = renderer.device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting vis classify bg"),
            layout: &pipelines.classify_bgl,
            entries: &entries,
        });
        self.classify_bg_key = key;
        self.classify_bg = Some(bg);
    }

    /// Build or reuse the Group 2 bind group for `vis_compute_shade.glsl`.
    pub fn ensure_shade_bg(&mut self, renderer: &LitRenderer, pipelines: &VisComputePipelines) {
        let key = (
            renderer.screen.generation,
            renderer.screen.hdr_generation,
            self.tile_lists_gen,
        );
        if self.shade_bg.is_some() && self.shade_bg_key == key {
            return;
        }
        let entries = [
            w::BindGroupEntry {
                binding: 0,
                resource: self.shade_uniform.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 1,
                resource: self.tile_lists.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 10,
                resource: w::BindingResource::TextureView(&renderer.screen.vis_view),
            },
            w::BindGroupEntry {
                binding: 11,
                resource: w::BindingResource::TextureView(&renderer.screen.depth_view),
            },
            #[cfg(feature = "materials")]
            w::BindGroupEntry {
                binding: 12,
                resource: w::BindingResource::TextureView(&renderer.screen.surface_view),
            },
            w::BindGroupEntry {
                binding: 13,
                resource: w::BindingResource::TextureView(&renderer.screen.hdr_view),
            },
        ];
        let bg = renderer.device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting vis compute shade bg"),
            layout: &pipelines.shade_bgl,
            entries: &entries,
        });
        self.shade_bg_key = key;
        self.shade_bg = Some(bg);
    }
}

impl LitRenderer {
    /// Encode exact 8x8 tile-classified split compute visibility shading for [`crate::RenderMethod::Hybrid`].
    ///
    /// Falls back automatically to [`Self::encode_vis_resolve_into`] when baked lighting or a custom
    /// surface shader is active. Returns `true` when tile-classified compute shading executed.
    pub fn encode_vis_compute_exact(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
        main_stream: &MeshStreamRef<'_>,
        clear: Vec3,
        ssr_roughness_cutoff: f32,
    ) -> bool {
        #[cfg(feature = "mip-blur")]
        let distance_blur = self.vis_resolve.mips.is_some() && !self.vis_resolve.linear_output;
        #[cfg(not(feature = "mip-blur"))]
        let distance_blur = false;

        #[cfg(feature = "baked-light")]
        let has_baked = self.baked.get().and_then(|b| b.resolve()).is_some();
        #[cfg(not(feature = "baked-light"))]
        let has_baked = false;
        #[cfg(feature = "surface-shader")]
        let has_surface = self.surface.is_some();
        #[cfg(not(feature = "surface-shader"))]
        let has_surface = false;
        if has_baked || has_surface {
            let raw_hdr_needs_tonemap =
                !self.vis_resolve.linear_output && !self.vis_resolve.edge_aa && !distance_blur;
            if raw_hdr_needs_tonemap && let Some(target_view) = target {
                if (self.screen.hdr_texture.width() != self.screen.width
                    || self.screen.hdr_texture.height() != self.screen.height)
                    && self.screen.set_hdr_scratch(&self.device, true)
                {
                    self.rebuild_bind_groups();
                }
                self.vis_resolve.linear_output = true;
                self.encode_vis_resolve_into(encoder, None, main_stream, clear);
                self.vis_resolve.linear_output = false;
                self.encode_tonemap(encoder, target_view);
            } else {
                self.encode_vis_resolve_into(encoder, target, main_stream, clear);
            }
            return false;
        }

        if (self.screen.hdr_texture.width() != self.screen.width
            || self.screen.hdr_texture.height() != self.screen.height)
            && self.screen.set_hdr_scratch(&self.device, true)
        {
            self.rebuild_bind_groups();
        }

        let width = self.screen.width.max(1);
        let height = self.screen.height.max(1);
        let tiles_x = width.div_ceil(8);
        let tiles_y = height.div_ceil(8);
        let max_tiles = tiles_x.saturating_mul(tiles_y).max(1);

        let pipelines = self.vis_compute_pipelines().clone();
        let mut state = self
            .vis_compute
            .take()
            .unwrap_or_else(|| VisComputeState::new(&self.device));
        state.ensure_tile_capacity(&self.device, max_tiles);
        let tile_stride = state.tile_capacity;

        let classify_u = VisClassifyUniform {
            clear_color: [
                clear.x,
                clear.y,
                clear.z,
                ssr_roughness_cutoff.clamp(0.0, 1.0),
            ],
            dims: [width, height, tile_stride, 1],
            opts: [u32::from(distance_blur), 0, 0, 0],
        };
        let shade_u = VisShadeUniform {
            clear_color: [
                clear.x,
                clear.y,
                clear.z,
                if distance_blur { 0.0 } else { 1.0 },
            ],
            opts: [tile_stride, 0, 0, 0],
        };
        upload_uniform_bytes(
            &self.device,
            encoder,
            &state.classify_uniform,
            &mut state.last_classify_bytes,
            bytemuck::bytes_of(&classify_u),
        );
        upload_uniform_bytes(
            &self.device,
            encoder,
            &state.shade_uniform,
            &mut state.last_shade_bytes,
            bytemuck::bytes_of(&shade_u),
        );

        #[cfg(feature = "clustered-lights")]
        let cell_cap = self.cell_capacity;
        #[cfg(not(feature = "clustered-lights"))]
        let cell_cap = 0u32;
        state.ensure_classify_bg(self, &pipelines, cell_cap);
        state.ensure_shade_bg(self, &pipelines);

        let inst_bg = main_stream
            .buffers
            .map_or(&self.vis_resolve.dummy_instances_bg, |b| {
                #[cfg(feature = "materials")]
                {
                    b.resolve_instances
                }
                #[cfg(not(feature = "materials"))]
                {
                    b.instances
                }
            });

        if let (Some(classify_bg), Some(shade_bg)) =
            (state.classify_bg.as_ref(), state.shade_bg.as_ref())
        {
            // Pass 1: reset counters -> 8x8 classify (+ pure-sky immediate clear) -> prepare indirect args.
            let ts_classify = self
                .timers
                .as_mut()
                .and_then(|t| t.compute_writes(SLOT_LIGHTING));
            {
                let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                    label: Some("vela-lighting vis classify"),
                    timestamp_writes: ts_classify,
                });
                pass.set_bind_group(0, classify_bg, &[]);
                pass.set_bind_group(1, inst_bg, &[]);
                pass.set_pipeline(&pipelines.reset_pipeline);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&pipelines.classify_pipeline);
                pass.dispatch_workgroups(tiles_x, tiles_y, 1);
                pass.set_pipeline(&pipelines.prepare_pipeline);
                pass.dispatch_workgroups(1, 1, 1);
            }

            // Pass 2: specialized indirect compute shading (sky -> fast opaque -> full PBR).
            let ts_shade = self
                .timers
                .as_mut()
                .and_then(|t| t.compute_writes(SLOT_LIGHTING));
            {
                let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                    label: Some("vela-lighting vis compute shade"),
                    timestamp_writes: ts_shade,
                });
                pass.set_bind_group(0, &self.lit_compute_bg, &[]);
                pass.set_bind_group(1, inst_bg, &[]);
                pass.set_bind_group(2, shade_bg, &[]);
                pass.set_pipeline(&pipelines.sky_pipeline);
                pass.dispatch_workgroups_indirect(&state.dispatch_args, DISPATCH_SKY_OFFSET);
                pass.set_pipeline(&pipelines.fast_pipeline);
                pass.dispatch_workgroups_indirect(&state.dispatch_args, DISPATCH_FAST_OFFSET);
                pass.set_pipeline(&pipelines.full_pipeline);
                pass.dispatch_workgroups_indirect(&state.dispatch_args, DISPATCH_FULL_OFFSET);
            }
        }

        self.vis_compute = Some(state);
        self.render_stats.used_hdr_scratch = true;
        self.render_stats.used_tile_compute = true;

        #[cfg(feature = "mip-blur")]
        {
            self.vis_resolve.mips_encoded.set(false);
            if !self.vis_resolve.defer_mips
                && !self.vis_resolve.manual_mips
                && let Some(mips) = &self.vis_resolve.mips
            {
                let ts = self
                    .timers
                    .as_mut()
                    .and_then(|t| t.compute_writes(crate::gpu_timers::SLOT_MIP_BLUR));
                mips.encode_mode(encoder, &self.screen, ts, self.vis_resolve.linear_mips);
                self.vis_resolve.mips_encoded.set(true);
            }
        }
        if !self.vis_resolve.linear_output
            && let Some(target) = target
        {
            self.encode_tonemap(encoder, target);
        }
        true
    }
}
