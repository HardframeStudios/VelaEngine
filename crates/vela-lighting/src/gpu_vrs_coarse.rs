//! Adaptive edge-aware software Variable Rate / Coarse Shading with shared-memory
//! workgroup pixel compaction and edge-preserving bilateral reconstruction.

use crate::{
    CoarseVrsConfig,
    gpu::{LitRenderer, MeshStreamRef},
    gpu_layouts::{create_trusted_shader_module, uniform_buffer},
    gpu_prewarm::lazy_compute,
    gpu_timers::SLOT_LIGHTING,
    vrs_coarse_contracts::vrs_coarse_contract,
};
use glam::Vec3;
use vela_shader::LazyCompute;
use wgpu as w;
use wgpu::util::DeviceExt;

pub const VRS_COARSE_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/vrs_coarse.wgsl"));

/// Uniform payload matching `VrsUniform` in `vrs_coarse.glsl` (`48 B`).
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct VrsCoarseUniform {
    /// `rgb` = linear clear color, `w` = clear alpha (`0.0` if distance blur else `1.0`).
    pub clear_color: [f32; 4],
    /// `[normal_dot_threshold, depth_rel_threshold, roughness_min, 0.0]`.
    pub params: [f32; 4],
    /// `[sky_coarse, checkerboard_temporal, 0, 0]`.
    pub flags: [u32; 4],
}

const _: () = assert!(size_of::<VrsCoarseUniform>() == 48);

/// Copy uniform payload into `dst` only when raw bytes changed since the previous upload.
pub fn upload_vrs_uniform_bytes<const N: usize>(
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
        label: Some("vela-lighting vrs coarse uniform staging"),
        contents: &next,
        usage: w::BufferUsages::COPY_SRC,
    });
    encoder.copy_buffer_to_buffer(&staging, 0, dst, 0, N as u64);
    *last = Some(next);
}

/// Persistent GPU compute pipeline and cached Group 2 bind group for `RenderMethod::CoarseVrs`.
pub struct VrsCoarseState {
    pub bgl: w::BindGroupLayout,
    pub pipeline: LazyCompute,
    pub uniform: w::Buffer,
    pub last_uniform_bytes: Option<[u8; size_of::<VrsCoarseUniform>()]>,
    pub bg: Option<w::BindGroup>,
    pub bg_key: (u64, u64),
}

impl VrsCoarseState {
    pub fn new(
        device: &w::Device,
        lit_compute_bgl: &w::BindGroupLayout,
        instances_bgl: &w::BindGroupLayout,
    ) -> Self {
        let bgl = vrs_coarse_contract().create_bind_group_layout(
            device,
            2,
            Some("vela-lighting vrs coarse bgl"),
        );
        let pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting vrs coarse pl"),
            bind_group_layouts: &[Some(lit_compute_bgl), Some(instances_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        // SAFETY: Build-time Naga-validated GLSL matching vrs_coarse_contract().
        let module = unsafe {
            create_trusted_shader_module(
                device,
                Some("vela-lighting vrs_coarse"),
                VRS_COARSE_SHADER,
            )
        };
        let pipeline = lazy_compute(
            device,
            "vela-lighting vrs_coarse_cs",
            &pl,
            &module,
            "vrs_coarse_cs",
        );
        let uniform = uniform_buffer(
            device,
            "vela-lighting vrs coarse uniform",
            size_of::<VrsCoarseUniform>() as u64,
        );
        Self {
            bgl,
            pipeline,
            uniform,
            last_uniform_bytes: None,
            bg: None,
            bg_key: (0, 0),
        }
    }

    /// Build or reuse the Group 2 bind group for `vrs_coarse.glsl`.
    pub fn ensure_bg(&mut self, renderer: &LitRenderer) {
        let key = (renderer.screen.generation, renderer.screen.hdr_generation);
        if self.bg.is_some() && self.bg_key == key {
            return;
        }
        let entries = [
            w::BindGroupEntry {
                binding: 0,
                resource: self.uniform.as_entire_binding(),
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
            label: Some("vela-lighting vrs coarse bg"),
            layout: &self.bgl,
            entries: &entries,
        });
        self.bg_key = key;
        self.bg = Some(bg);
    }
}

impl LitRenderer {
    /// Encode adaptive edge-aware software VRS shading using `self.render_config.coarse_vrs`.
    pub fn encode_vrs_coarse_into(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
        main_stream: &MeshStreamRef<'_>,
        clear: Vec3,
    ) {
        let cfg = self.render_config.coarse_vrs;
        self.encode_vrs_coarse_with_config(encoder, target, main_stream, clear, cfg);
    }

    /// Encode adaptive edge-aware software VRS shading with an explicit [`CoarseVrsConfig`].
    ///
    /// Reusable by higher-level hybrid renderers (`render-hybrid`). Falls back automatically to
    /// [`Self::encode_vis_resolve_into`] when baked lighting or a custom surface shader is active.
    pub fn encode_vrs_coarse_with_config(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
        main_stream: &MeshStreamRef<'_>,
        clear: Vec3,
        cfg: CoarseVrsConfig,
    ) {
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
            return;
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

        let mut state = self.vrs_coarse.take().unwrap_or_else(|| {
            VrsCoarseState::new(&self.device, &self.lit_compute_bgl, &self.instances_bgl)
        });

        let vrs_u = VrsCoarseUniform {
            clear_color: [
                clear.x,
                clear.y,
                clear.z,
                if distance_blur { 0.0 } else { 1.0 },
            ],
            params: [
                cfg.normal_dot_threshold.clamp(-1.0, 1.0),
                cfg.depth_rel_threshold.max(0.0),
                cfg.roughness_min.clamp(0.0, 1.0),
                0.0,
            ],
            flags: [
                u32::from(cfg.sky_coarse),
                u32::from(cfg.checkerboard_temporal),
                0,
                0,
            ],
        };
        upload_vrs_uniform_bytes(
            &self.device,
            encoder,
            &state.uniform,
            &mut state.last_uniform_bytes,
            bytemuck::bytes_of(&vrs_u),
        );
        state.ensure_bg(self);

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

        if let Some(vrs_bg) = state.bg.as_ref() {
            let ts = self
                .timers
                .as_mut()
                .and_then(|t| t.compute_writes(SLOT_LIGHTING));
            let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some("vela-lighting vrs coarse"),
                timestamp_writes: ts,
            });
            pass.set_bind_group(0, &self.lit_compute_bg, &[]);
            pass.set_bind_group(1, inst_bg, &[]);
            pass.set_bind_group(2, vrs_bg, &[]);
            pass.set_pipeline(&state.pipeline);
            pass.dispatch_workgroups(tiles_x, tiles_y, 1);
        }

        self.vrs_coarse = Some(state);
        self.render_stats.used_hdr_scratch = true;
        self.render_stats.used_coarse_vrs = true;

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
    }
}
