//! Single-pass 16x16 compute tiled deferred shading with Harada 2.5D LDS light culling.

use crate::{
    deferred_tiled_contracts::{TILED_DEFERRED_UNIFORM_BYTES, deferred_tiled_contract},
    gpu::{LitRenderer, MeshStreamRef},
    gpu_layouts::{FAST_PIPELINE_OPTIONS, create_trusted_shader_module, uniform_buffer},
    gpu_targets::ScreenTargets,
    gpu_timers::SLOT_LIGHTING,
};
use glam::{Mat4, Vec3};
use vela_shader::{LazyCompute, LazyPipeline};
use wgpu as w;

/// Build-time compiled WGSL for `src/shaders/deferred_tiled.glsl`.
pub const DEFERRED_TILED_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/deferred_tiled.wgsl"));

/// Per-frame camera, clear-color, and 2.5D tile-culling uniform (`176 B`, Group 2 binding 0).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TiledDeferredUniform {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub proj_params: [f32; 4],
    pub clear_color: [f32; 4],
    pub config: [u32; 4],
}

/// Bind group layout (`@group(2)`) for `deferred_tiled_cs`.
pub fn create_deferred_tiled_bgl(device: &w::Device) -> w::BindGroupLayout {
    deferred_tiled_contract().create_bind_group_layout(
        device,
        2,
        Some("vela-lighting deferred tiled bgl"),
    )
}

/// Build the `@group(2)` bind group for `deferred_tiled_cs`.
pub fn build_deferred_tiled_bg(
    device: &w::Device,
    layout: &w::BindGroupLayout,
    uniform_buf: &w::Buffer,
    screen: &ScreenTargets,
) -> w::BindGroup {
    device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela-lighting deferred tiled bg"),
        layout,
        entries: &[
            w::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            w::BindGroupEntry {
                binding: 10,
                resource: w::BindingResource::TextureView(&screen.vis_view),
            },
            w::BindGroupEntry {
                binding: 11,
                resource: w::BindingResource::TextureView(&screen.depth_view),
            },
            #[cfg(feature = "materials")]
            w::BindGroupEntry {
                binding: 12,
                resource: w::BindingResource::TextureView(&screen.surface_view),
            },
            w::BindGroupEntry {
                binding: 13,
                resource: w::BindingResource::TextureView(&screen.hdr_view),
            },
        ],
    })
}

/// GPU resources for single-pass 16x16 compute tiled deferred shading (`RenderMethod::DeferredTiled`).
pub struct DeferredTiledState {
    pub bgl: w::BindGroupLayout,
    pub bg: Option<w::BindGroup>,
    pub bg_key: (u64, u64),
    pub uniform_buf: w::Buffer,
    pub last_uniform_bytes: [u8; TILED_DEFERRED_UNIFORM_BYTES as usize],
    pub has_uploaded: bool,
    pub pipeline: LazyCompute,
}

impl DeferredTiledState {
    pub fn new(
        device: &w::Device,
        lit_compute_bgl: &w::BindGroupLayout,
        instances_bgl: &w::BindGroupLayout,
    ) -> Self {
        let bgl = create_deferred_tiled_bgl(device);
        let uniform_buf = uniform_buffer(
            device,
            "vela-lighting deferred tiled uniform",
            TILED_DEFERRED_UNIFORM_BYTES,
        );
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting deferred tiled pl"),
            bind_group_layouts: &[Some(lit_compute_bgl), Some(instances_bgl), Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = LazyPipeline::slow(device, move |device| {
            // SAFETY: Build-time Naga-validated GLSL shader matching
            // `crate::deferred_tiled_contracts::deferred_tiled_contract()`.
            let module = unsafe {
                create_trusted_shader_module(
                    device,
                    Some("vela-lighting deferred_tiled"),
                    DEFERRED_TILED_SHADER,
                )
            };
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some("vela-lighting deferred_tiled_cs"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("deferred_tiled_cs"),
                compilation_options: FAST_PIPELINE_OPTIONS,
                cache: vela_shader::pipeline_cache!(device),
            })
        });
        Self {
            bgl,
            bg: None,
            bg_key: (0, 0),
            uniform_buf,
            last_uniform_bytes: [0u8; TILED_DEFERRED_UNIFORM_BYTES as usize],
            has_uploaded: false,
            pipeline,
        }
    }

    /// Return the cached Group 2 bind group and pipeline, rebuilding only when screen/HDR
    /// generations change.
    pub fn bind_group_and_pipeline(
        &mut self,
        device: &w::Device,
        screen: &ScreenTargets,
    ) -> (&w::BindGroup, &LazyCompute) {
        let key = (screen.generation, screen.hdr_generation);
        if self.bg_key != key {
            self.bg = None;
            self.bg_key = key;
        }
        let bg = self.bg.get_or_insert_with(|| {
            build_deferred_tiled_bg(device, &self.bgl, &self.uniform_buf, screen)
        });
        (bg, &self.pipeline)
    }

    /// Upload `uniform` via encoder copy only when its bytes changed since the previous frame.
    pub fn upload_uniform(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        uniform: &TiledDeferredUniform,
    ) {
        let bytes = bytemuck::bytes_of(uniform);
        if self.has_uploaded && self.last_uniform_bytes.as_slice() == bytes {
            return;
        }
        let staging = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting deferred tiled ubo staging"),
            size: bytes.len() as u64,
            usage: w::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        let copied = if let Ok(mut mapped) = staging.slice(..).get_mapped_range_mut() {
            mapped.copy_from_slice(bytes);
            true
        } else {
            false
        };
        staging.unmap();
        if copied {
            encoder.copy_buffer_to_buffer(&staging, 0, &self.uniform_buf, 0, bytes.len() as u64);
            self.last_uniform_bytes.copy_from_slice(bytes);
            self.has_uploaded = true;
        }
    }
}

impl LitRenderer {
    /// Encode single-pass 16x16 compute tiled deferred shading with Harada 2.5D depth-bitmask
    /// LDS light culling into `screen.hdr_view`, followed by optional mip-blur & ACES tonemap.
    pub fn encode_deferred_tiled_into(
        &mut self,
        encoder: &mut w::CommandEncoder,
        target: Option<&w::TextureView>,
        main_stream: &MeshStreamRef<'_>,
        clear: Vec3,
    ) {
        #[cfg(feature = "mip-blur")]
        let blur = self.vis_resolve.mips.is_some();
        #[cfg(not(feature = "mip-blur"))]
        let blur = false;
        let distance_blur = blur && !self.vis_resolve.linear_output;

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
                self.encode_vis_resolve_into(encoder, None, main_stream, clear);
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

        let cfg = self.render_config.deferred_tiled;
        #[cfg(feature = "clustered-lights")]
        let light_count = if (self.active_stages & crate::STAGE_CLUSTERED_LIGHTS) != 0 {
            self.active_local_lights
        } else {
            0
        };
        #[cfg(not(feature = "clustered-lights"))]
        let light_count = 0u32;

        let cam = self.frame_cam;
        let has_frame_cam = cam.proj != Mat4::IDENTITY;
        let inv_fx = 1.0 / cam.proj.x_axis.x.abs().max(1e-6);
        let inv_fy = 1.0 / cam.proj.y_axis.y.abs().max(1e-6);
        let config_flags = u32::from(distance_blur) | (u32::from(!has_frame_cam) << 1);
        let uniform = TiledDeferredUniform {
            view: cam.view.to_cols_array_2d(),
            proj: cam.proj.to_cols_array_2d(),
            proj_params: [
                inv_fx,
                inv_fy,
                cam.near.max(1e-4),
                if cam.is_ortho { 1.0 } else { 0.0 },
            ],
            clear_color: [clear.x, clear.y, clear.z, self.vis_resolve.last_exposure],
            config: [
                light_count,
                u32::from(cfg.use_25d_mask),
                cfg.max_tile_lights.clamp(1, 1024),
                config_flags,
            ],
        };

        let device = &self.device;
        let lit_compute_bgl = &self.lit_compute_bgl;
        let instances_bgl = &self.instances_bgl;
        let state = self
            .deferred_tiled
            .get_or_insert_with(|| DeferredTiledState::new(device, lit_compute_bgl, instances_bgl));

        state.upload_uniform(device, encoder, &uniform);
        let (tiled_bg, pipeline) = state.bind_group_and_pipeline(device, &self.screen);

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

        let ts = self
            .timers
            .as_mut()
            .and_then(|t| t.compute_writes(SLOT_LIGHTING));
        let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
            label: Some("vela-lighting deferred tiled"),
            timestamp_writes: ts,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.lit_compute_bg, &[]);
        pass.set_bind_group(1, inst_bg, &[]);
        pass.set_bind_group(2, tiled_bg, &[]);
        pass.dispatch_workgroups(
            self.screen.width.div_ceil(16),
            self.screen.height.div_ceil(16),
            1,
        );
        drop(pass);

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

        if let Some(target_view) = target
            && !self.vis_resolve.linear_output
        {
            self.encode_tonemap(encoder, target_view);
        }

        self.render_stats.used_hdr_scratch = true;
        self.render_stats.used_25d_tiled_lights = true;
        self.render_stats.gbuffer_bytes_per_px = if cfg!(feature = "materials") { 28 } else { 12 };
    }
}
