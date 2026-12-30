//! Nanite-style hybrid compute software + hardware micro-polygon rasterizer (`render-sw-raster`).
//!
//! Splits visible virtual geometry clusters by exact screen-space bounding box:
//! - Micro-clusters (`<= max_cluster_pixels`, non-cutout, non-clipping) rasterize in compute
//!   via 2-pass exact race-free 32-bit Reverse-Z `atomicMax` (`sw_raster_depth_cs` ->
//!   fused `sw_prepare_cs` -> compact SW-only `sw_raster_vis_cs`) using watertight 24.8
//!   fixed-point incremental integer edge stepping and analytic face normals (zero 2x2 quad
//!   helper-lane waste, <= 6.2 KB workgroup shared memory).
//! - Large, near-clipping, cutout, and textured-DAG clusters compact in-place into
//!   `compacted_indices` for hardware rasterization (zero duplicate drawing).
//! - `sw_clear_cs` clears only the previous pass's dirty SW bounding box (`0` WGs if empty),
//!   and a tight-bbox indirect depth-tested merge (`sw_merge_vs`/`sw_merge_fs`,
//!   `CompareFunction::Greater`) merges SW pixels into `screen.depth_view` + `screen.vis_view`
//!   (+ `surface_view`) inside the same prepass render pass (`0` draws if empty).

use crate::{
    gpu::{LitRenderer, MeshStreamRef},
    gpu_cull::{ClusterSlotBuffers, GpuClusterCuller, buf_entry},
    gpu_layouts::{FAST_PIPELINE_OPTIONS, create_trusted_shader_module, uniform_buffer},
    gpu_passes::{FrameCullFlags, draw_mesh_stream, draw_whole_part},
    gpu_prewarm::lazy_compute,
    gpu_targets::{DEPTH_FORMAT, VIS_FORMAT, create_2d},
    gpu_timers::{SLOT_PREPASS, SLOT_PREPASS_LATE},
    sw_raster_contracts::{SW_PARAMS_BYTES, sw_raster_contract},
};
use vela_shader::{LazyCompute, LazyPipeline, LazyRender};
use wgpu as w;

/// Build-time Naga-validated WGSL compiled from `src/shaders/sw_raster.glsl`.
pub const SW_RASTER_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/sw_raster.wgsl"));

/// Exact byte size of `sw_indirect` buffer (`vis` dispatch + `merge` draw + `clear` dispatch).
pub const SW_INDIRECT_BYTES: u64 = 64;

/// Leading `u32` header words in `sw_depth` before the compact SW cluster list and depth plane.
pub const SW_HEADER_WORDS: u32 = 16;

/// Initial indirect arguments before any SW raster pass runs:
/// - `[0..3]`:  `sw_raster_vis_cs` dispatch `(0, 1, 1)`
/// - `[4..7]`:  `sw_merge` draw `(0, 0, 0, 0)`
/// - `[8..11]`: `sw_clear_cs` dispatch `(0, 1, 1)`
pub const INIT_SW_INDIRECT: [u32; 16] = [0, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0];

/// Uniform payload matching `SwParams` / `SwMergeParams` in `sw_raster.glsl` (`80 B`).
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SwParamsUniform {
    /// `[max_cluster_pixels, max_tri_area_px, width_f, height_f]`
    pub thresholds: [f32; 4],
    /// `[width, height, is_late, max_tri_pixels]`
    pub dims: [u32; 4],
    /// `[eye.x, eye.y, eye.z, 0.0]`
    pub eye: [f32; 4],
    /// Ortho view direction (`-forward`, `+1.0`) or `[0, 0, 0, -1.0]` for perspective.
    pub parallel: [f32; 4],
    /// `[list_off, list_cap, depth_off, 0]`
    pub buf_layout: [u32; 4],
}

const _: () = assert!(size_of::<SwParamsUniform>() == SW_PARAMS_BYTES as usize);
const _: () = assert!(size_of_val(&INIT_SW_INDIRECT) == SW_INDIRECT_BYTES as usize);

/// Compute/render pipelines and screen-sized scratch targets for hybrid SW+HW rasterization.
pub struct SwRasterState {
    pub width: u32,
    pub height: u32,
    pub list_cap: u32,
    pub sw_compute_bgl: w::BindGroupLayout,
    pub sw_prepare_bgl: w::BindGroupLayout,
    pub sw_merge_bgl: w::BindGroupLayout,
    pub clear_pipeline: LazyCompute,
    pub reset_hw_pipeline: LazyCompute,
    pub depth_pipeline: LazyCompute,
    pub prepare_pipeline: LazyCompute,
    pub vis_pipeline: LazyCompute,
    pub merge_pipeline: LazyRender,
    pub params_buf: w::Buffer,
    pub sw_depth: w::Buffer,
    pub sw_indirect: w::Buffer,
    pub sw_vis_tex: w::Texture,
    pub sw_vis_view: w::TextureView,
    pub compute_bg: Option<w::BindGroup>,
    pub prepare_bg_early: Option<w::BindGroup>,
    pub prepare_bg_late: Option<w::BindGroup>,
    pub merge_bg: Option<w::BindGroup>,
    pub uploaded_params: [u32; 20],
}

/// Upload bytes to a GPU buffer via a one-shot mapped staging copy (only on config/size change).
pub fn upload_via_staging(
    device: &w::Device,
    encoder: &mut w::CommandEncoder,
    dst: &w::Buffer,
    bytes: &[u8],
) {
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return;
    }
    let size = bytes.len() as u64;
    let staging = device.create_buffer(&w::BufferDescriptor {
        label: Some("vela-lighting sw staging"),
        size,
        usage: w::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    let copied = if let Ok(mut view) = staging.slice(..).get_mapped_range_mut() {
        view.copy_from_slice(bytes);
        true
    } else {
        false
    };
    staging.unmap();
    if copied {
        encoder.copy_buffer_to_buffer(&staging, 0, dst, 0, size);
    }
}

/// Build the Group 0 `sw_prepare_cs` bind group layout (`params`, `sw_indirect`, `ctrl`).
pub fn create_sw_prepare_bgl(device: &w::Device) -> w::BindGroupLayout {
    sw_raster_contract()
        .pass(
            "sw_prepare",
            |e| e == "sw_prepare_cs",
            |b| b.group == 0 && matches!(b.binding, 0 | 6 | 7),
        )
        .create_bind_group_layout(device, 0, Some("vela-lighting sw prepare bgl"))
}

/// Build the Group 0 Render merge bind group layout (bindings `8..=11`).
pub fn create_sw_merge_bgl(device: &w::Device) -> w::BindGroupLayout {
    sw_raster_contract()
        .pass(
            "sw_merge",
            |e| e.starts_with("sw_merge"),
            |b| b.group == 0 && (8..=11).contains(&b.binding),
        )
        .create_bind_group_layout(device, 0, Some("vela-lighting sw merge bgl"))
}

/// Create the tight-bbox depth-tested merge render pipeline (`CompareFunction::Greater`).
pub fn create_sw_merge_pipeline(
    device: &w::Device,
    layout: &w::PipelineLayout,
    shader: &w::ShaderModule,
) -> w::RenderPipeline {
    let targets = [
        Some(VIS_FORMAT.into()),
        #[cfg(feature = "materials")]
        Some(crate::gpu_targets::SURFACE_FORMAT.into()),
    ];
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some("vela-lighting sw merge"),
        layout: Some(layout),
        vertex: w::VertexState {
            module: shader,
            entry_point: Some("sw_merge_vs"),
            compilation_options: FAST_PIPELINE_OPTIONS,
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: Some(w::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(w::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(w::FragmentState {
            module: shader,
            entry_point: Some("sw_merge_fs"),
            compilation_options: FAST_PIPELINE_OPTIONS,
            targets: &targets,
        }),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}

/// Create the unified zero-initialized SW scratch buffer:
/// `[0..SW_HEADER_WORDS)` header + `[list_cap)` compact SW cluster list + `[width*height)` depth.
pub fn create_sw_depth_buf(
    device: &w::Device,
    width: u32,
    height: u32,
    list_cap: u32,
) -> w::Buffer {
    let words = u64::from(SW_HEADER_WORDS)
        .saturating_add(u64::from(list_cap.max(1)))
        .saturating_add(u64::from(width.max(1)).saturating_mul(u64::from(height.max(1))));
    let bytes = words.saturating_mul(4).max(64);
    device.create_buffer(&w::BufferDescriptor {
        label: Some("vela-lighting sw depth"),
        size: bytes,
        usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Create the 64-byte indirect dispatch/draw argument buffer initialized to empty/no-op args.
pub fn create_sw_indirect_buf(device: &w::Device) -> w::Buffer {
    let buf = device.create_buffer(&w::BufferDescriptor {
        label: Some("vela-lighting sw indirect"),
        size: SW_INDIRECT_BYTES,
        usage: w::BufferUsages::STORAGE | w::BufferUsages::INDIRECT,
        mapped_at_creation: true,
    });
    if let Ok(mut view) = buf.slice(..).get_mapped_range_mut() {
        view.copy_from_slice(bytemuck::bytes_of(&INIT_SW_INDIRECT));
    }
    buf.unmap();
    buf
}

pub fn create_sw_vis_tex(
    device: &w::Device,
    width: u32,
    height: u32,
) -> (w::Texture, w::TextureView) {
    let tex = create_2d(
        device,
        "vela-lighting sw vis",
        width.max(1),
        height.max(1),
        w::TextureFormat::Rgba32Uint,
        w::TextureUsages::STORAGE_BINDING | w::TextureUsages::TEXTURE_BINDING,
    );
    let view = tex.create_view(&Default::default());
    (tex, view)
}

impl SwRasterState {
    pub fn new(device: &w::Device) -> Self {
        let contract = sw_raster_contract();
        let compact_bgl = crate::contracts::cluster_compact_contract().create_bind_group_layout(
            device,
            0,
            Some("vela-lighting sw compact bgl"),
        );
        let sw_compute_bgl =
            contract.create_bind_group_layout(device, 1, Some("vela-lighting sw compute bgl"));
        let sw_prepare_bgl = create_sw_prepare_bgl(device);
        let sw_merge_bgl = create_sw_merge_bgl(device);

        // SAFETY: Build-time Naga-validated GLSL shader matching sw_raster_contract().
        let module = unsafe {
            create_trusted_shader_module(device, Some("vela-lighting sw_raster"), SW_RASTER_SHADER)
        };
        let compute_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting sw compute pl"),
            bind_group_layouts: &[Some(&compact_bgl), Some(&sw_compute_bgl)],
            immediate_size: 0,
        });
        let prepare_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting sw prepare pl"),
            bind_group_layouts: &[Some(&sw_prepare_bgl), Some(&sw_compute_bgl)],
            immediate_size: 0,
        });
        let merge_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting sw merge pl"),
            bind_group_layouts: &[Some(&sw_merge_bgl)],
            immediate_size: 0,
        });

        let clear_pipeline =
            lazy_compute(device, "sw_clear_cs", &compute_pl, &module, "sw_clear_cs");
        let reset_hw_pipeline = lazy_compute(
            device,
            "sw_reset_hw_cs",
            &compute_pl,
            &module,
            "sw_reset_hw_cs",
        );
        let depth_pipeline = lazy_compute(
            device,
            "sw_raster_depth_cs",
            &compute_pl,
            &module,
            "sw_raster_depth_cs",
        );
        let prepare_pipeline = lazy_compute(
            device,
            "sw_prepare_cs",
            &prepare_pl,
            &module,
            "sw_prepare_cs",
        );
        let vis_pipeline = lazy_compute(
            device,
            "sw_raster_vis_cs",
            &compute_pl,
            &module,
            "sw_raster_vis_cs",
        );
        let merge_pipeline = {
            let (layout, module) = (merge_pl, module);
            LazyPipeline::new(device, move |device| {
                create_sw_merge_pipeline(device, &layout, &module)
            })
        };

        let params_buf = uniform_buffer(device, "vela-lighting sw params", SW_PARAMS_BYTES);
        let sw_depth = create_sw_depth_buf(device, 1, 1, 64);
        let sw_indirect = create_sw_indirect_buf(device);
        let (sw_vis_tex, sw_vis_view) = create_sw_vis_tex(device, 1, 1);

        Self {
            width: 0,
            height: 0,
            list_cap: 0,
            sw_compute_bgl,
            sw_prepare_bgl,
            sw_merge_bgl,
            clear_pipeline,
            reset_hw_pipeline,
            depth_pipeline,
            prepare_pipeline,
            vis_pipeline,
            merge_pipeline,
            params_buf,
            sw_depth,
            sw_indirect,
            sw_vis_tex,
            sw_vis_view,
            compute_bg: None,
            prepare_bg_early: None,
            prepare_bg_late: None,
            merge_bg: None,
            uploaded_params: [u32::MAX; 20],
        }
    }

    /// Resize screen-dependent SW raster buffers and rebuild cached bind groups on mismatch.
    pub fn ensure_targets(
        &mut self,
        device: &w::Device,
        size: [u32; 2],
        min_list_cap: u32,
        prepass_uniform: &w::Buffer,
        slot: &ClusterSlotBuffers,
    ) {
        let w_clamped = size[0].max(1);
        let h_clamped = size[1].max(1);
        let req_cap = min_list_cap.max(4096);
        if self.width == w_clamped
            && self.height == h_clamped
            && self.list_cap >= req_cap
            && self.compute_bg.is_some()
        {
            return;
        }
        let new_cap = req_cap.next_power_of_two();
        self.width = w_clamped;
        self.height = h_clamped;
        self.list_cap = new_cap;
        self.sw_depth = create_sw_depth_buf(device, w_clamped, h_clamped, new_cap);
        self.sw_indirect = create_sw_indirect_buf(device);
        let (vis_tex, vis_view) = create_sw_vis_tex(device, w_clamped, h_clamped);
        self.sw_vis_tex = vis_tex;
        self.sw_vis_view = vis_view;

        let make_prepare_bg = |compact_params: &w::Buffer| {
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela-lighting sw prepare bg"),
                layout: &self.sw_prepare_bgl,
                entries: &[
                    buf_entry(0, compact_params),
                    buf_entry(6, &self.sw_indirect),
                    buf_entry(7, &slot.ctrl_buf),
                ],
            })
        };
        self.compute_bg = Some(device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting sw compute bg"),
            layout: &self.sw_compute_bgl,
            entries: &[
                buf_entry(0, &self.params_buf),
                buf_entry(1, &self.sw_depth),
                w::BindGroupEntry {
                    binding: 2,
                    resource: w::BindingResource::TextureView(&self.sw_vis_view),
                },
            ],
        }));
        self.prepare_bg_early = Some(make_prepare_bg(&slot.compact_params_early));
        self.prepare_bg_late = Some(make_prepare_bg(&slot.compact_params_late));
        self.merge_bg = Some(device.create_bind_group(&w::BindGroupDescriptor {
            label: Some("vela-lighting sw merge bg"),
            layout: &self.sw_merge_bgl,
            entries: &[
                buf_entry(8, &self.params_buf),
                buf_entry(9, &self.sw_depth),
                w::BindGroupEntry {
                    binding: 10,
                    resource: w::BindingResource::TextureView(&self.sw_vis_view),
                },
                buf_entry(11, prepass_uniform),
            ],
        }));
        self.uploaded_params = [u32::MAX; 20];
    }

    /// Update parameter uniform buffer only when camera, thresholds, or dimensions change.
    pub fn sync_params(
        &mut self,
        device: &w::Device,
        encoder: &mut w::CommandEncoder,
        params: SwParamsUniform,
    ) {
        let words: [u32; 20] = bytemuck::cast(params);
        if self.uploaded_params != words {
            upload_via_staging(
                device,
                encoder,
                &self.params_buf,
                bytemuck::bytes_of(&params),
            );
            self.uploaded_params = words;
        }
    }
}

impl LitRenderer {
    /// Returns true if compute SW+HW cluster splitting will handle cluster compaction and
    /// rasterization for this pass, allowing `encode_main_gpu_cull_into` to skip the redundant
    /// `encode_cluster_early_compact` / `encode_cluster_late_compact` pass.
    pub fn sw_raster_will_run(
        &self,
        stream: &MeshStreamRef<'_>,
        flags: FrameCullFlags,
        late: bool,
        max_cluster_px: f32,
    ) -> bool {
        let draw_virtual = if late {
            flags.has_cluster_occ
        } else {
            flags.has_gpu_clusters
        };
        #[cfg(feature = "baked-light")]
        let has_baked = self.baked.get().is_some_and(|b| b.prepass().is_some());
        #[cfg(not(feature = "baked-light"))]
        let has_baked = false;
        let limits = self.device.limits();
        let req_list_cap = self
            .culler
            .main_clusters
            .vis_cap
            .max(4096)
            .next_power_of_two();
        let depth_bytes = u64::from(SW_HEADER_WORDS)
            .saturating_add(u64::from(req_list_cap))
            .saturating_add(
                u64::from(self.screen.width.max(1))
                    .saturating_mul(u64::from(self.screen.height.max(1))),
            )
            .saturating_mul(4);
        let fits_storage = depth_bytes
            <= limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size);
        let has_compact_bg = if late {
            self.culler.main_clusters.compact_bg_late.is_some()
        } else {
            self.culler.main_clusters.compact_bg_early.is_some()
        };
        self.render_config.sw_raster.enable_sw_path
            && draw_virtual
            && max_cluster_px > 0.0
            && !has_baked
            && fits_storage
            && has_compact_bg
            && stream.buffers.is_some()
    }

    /// Encode hybrid SW+HW micro-polygon prepass using `self.render_config.sw_raster.max_cluster_pixels`.
    pub fn encode_sw_raster_prepass(
        &mut self,
        encoder: &mut w::CommandEncoder,
        stream: &MeshStreamRef<'_>,
        flags: FrameCullFlags,
        late: bool,
    ) {
        let max_px = self.render_config.sw_raster.max_cluster_pixels;
        self.encode_sw_raster_with_threshold(encoder, stream, flags, late, max_px);
    }

    /// Encode hybrid SW+HW micro-polygon prepass with an explicit screen-space cluster threshold
    /// (also callable by `RenderMethod::Hybrid`).
    pub fn encode_sw_raster_with_threshold(
        &mut self,
        encoder: &mut w::CommandEncoder,
        stream: &MeshStreamRef<'_>,
        flags: FrameCullFlags,
        late: bool,
        max_cluster_px: f32,
    ) {
        #[cfg(feature = "baked-light")]
        let has_baked = self.baked.get().and_then(|b| b.prepass()).is_some();
        #[cfg(not(feature = "baked-light"))]
        let has_baked = false;

        let draw_virtual = if late {
            flags.has_cluster_occ
        } else {
            flags.has_gpu_clusters
        };
        let limits = self.device.limits();
        let req_list_cap = self
            .culler
            .main_clusters
            .vis_cap
            .max(4096)
            .next_power_of_two();
        let depth_bytes = u64::from(SW_HEADER_WORDS)
            .saturating_add(u64::from(req_list_cap))
            .saturating_add(
                u64::from(self.screen.width.max(1))
                    .saturating_mul(u64::from(self.screen.height.max(1))),
            )
            .saturating_mul(4);
        let fits_storage = depth_bytes
            <= limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size);
        let has_compact_bg = if late {
            self.culler.main_clusters.compact_bg_late.is_some()
        } else {
            self.culler.main_clusters.compact_bg_early.is_some()
        };
        let run_sw = self.render_config.sw_raster.enable_sw_path
            && draw_virtual
            && max_cluster_px > 0.0
            && !has_baked
            && fits_storage
            && has_compact_bg
            && stream.buffers.is_some();

        if !run_sw {
            self.encode_prepass_gpu_cull(encoder, stream, flags, late);
            return;
        }

        let w_px = self.screen.width.max(1);
        let h_px = self.screen.height.max(1);
        let device = self.device.clone();
        let max_tri_area = self.render_config.sw_raster.max_tri_area_px.max(1.0);
        let max_tri_pixels = ((max_tri_area * 4.0).round() as u32).clamp(32, 128);
        let cam = self.frame_cam;
        let parallel = if cam.is_ortho {
            cam.view.row(2).truncate().extend(1.0).to_array()
        } else {
            [0.0, 0.0, 0.0, -1.0]
        };

        let state = self
            .sw_raster
            .get_or_insert_with(|| SwRasterState::new(&device));
        state.ensure_targets(
            &device,
            [w_px, h_px],
            req_list_cap,
            &self.prepass_uniform,
            &self.culler.main_clusters,
        );
        let list_cap = state.list_cap;
        let depth_off = SW_HEADER_WORDS.saturating_add(list_cap);
        let sw_params = SwParamsUniform {
            thresholds: [max_cluster_px, max_tri_area, w_px as f32, h_px as f32],
            dims: [w_px, h_px, 0, max_tri_pixels],
            eye: cam.eye.extend(0.0).to_array(),
            parallel,
            buf_layout: [SW_HEADER_WORDS, list_cap, depth_off, 0],
        };
        state.sync_params(&device, encoder, sw_params);

        // Compute pass: dirty-bbox clear -> reset -> SW/HW split & depth -> fused clamp+prepare -> SW-only vis.
        let dispatch_off = if late { 64 } else { 0 };
        let compact_bg = if late {
            self.culler.main_clusters.compact_bg_late.as_ref()
        } else {
            self.culler.main_clusters.compact_bg_early.as_ref()
        };
        let compute_bg = state.compute_bg.as_ref();
        let prepare_bg = if late {
            state.prepare_bg_late.as_ref()
        } else {
            state.prepare_bg_early.as_ref()
        };
        let timer_slot = if late {
            SLOT_PREPASS_LATE
        } else {
            SLOT_PREPASS
        };
        if let (Some(cbg), Some(sbg), Some(pbg)) = (compact_bg, compute_bg, prepare_bg) {
            // Rasterizing here is work of the prepass: without its time the method looks free.
            let ts = self
                .timers
                .as_mut()
                .and_then(|t| t.compute_writes(timer_slot));
            let mut cpass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some(if late {
                    "vela-lighting sw raster late"
                } else {
                    "vela-lighting sw raster"
                }),
                timestamp_writes: ts,
            });
            cpass.set_bind_group(0, cbg, &[]);
            cpass.set_bind_group(1, sbg, &[]);
            cpass.set_pipeline(&state.clear_pipeline);
            cpass.dispatch_workgroups_indirect(&state.sw_indirect, 32);
            cpass.set_pipeline(&state.reset_hw_pipeline);
            cpass.dispatch_workgroups(1, 1, 1);
            cpass.set_pipeline(&state.depth_pipeline);
            cpass.dispatch_workgroups_indirect(
                &self.culler.main_clusters.dispatch_buf,
                dispatch_off,
            );
            cpass.set_bind_group(0, pbg, &[]);
            cpass.set_bind_group(1, sbg, &[]);
            cpass.set_pipeline(&state.prepare_pipeline);
            cpass.dispatch_workgroups(1, 1, 1);
            cpass.set_bind_group(0, cbg, &[]);
            cpass.set_bind_group(1, sbg, &[]);
            cpass.set_pipeline(&state.vis_pipeline);
            cpass.dispatch_workgroups_indirect(&state.sw_indirect, 0);
        }

        // Single render pass: HW whole meshes + HW-routed clusters + tight-bbox indirect SW merge.
        let ts = self
            .timers
            .as_mut()
            .and_then(|t| t.render_writes(timer_slot));
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some(if late {
                "vela-lighting sw+hw prepass late"
            } else {
                "vela-lighting sw+hw prepass"
            }),
            timestamp_writes: ts,
            color_attachments: &self.screen.prepass_colors(
                if late {
                    w::LoadOp::Load
                } else {
                    w::LoadOp::Clear(w::Color::TRANSPARENT)
                },
                None,
            ),
            depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
                view: &self.screen.depth_view,
                depth_ops: Some(w::Operations {
                    load: if late {
                        w::LoadOp::Load
                    } else {
                        w::LoadOp::Clear(0.0)
                    },
                    store: w::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        let (whole, clusters) = self.begin_prepass(&mut pass);
        if flags.has_whole_occ {
            let batches = &self.culler.whole_insts;
            for cutout in [false, true] {
                if !batches.part(cutout).is_empty() {
                    pass.set_pipeline(whole.get(cutout));
                    draw_whole_part(&mut pass, stream, batches, late, cutout);
                }
            }
        } else if !late && !stream.is_empty() {
            pass.set_pipeline(whole.get(!stream.solid));
            draw_mesh_stream(&mut pass, stream);
        }
        if let Some(buffers) = stream.buffers {
            pass.set_bind_group(1, buffers.instances, &[]);
            let slot = &self.culler.main_clusters;
            for cutout in [false, true] {
                if slot.coverage.has(cutout) {
                    pass.set_pipeline(clusters.get(cutout));
                    GpuClusterCuller::draw_virtual_part(&mut pass, slot, late, cutout);
                }
            }
        }
        if let Some(state) = self.sw_raster.as_ref()
            && let Some(merge_bg) = state.merge_bg.as_ref()
        {
            pass.set_pipeline(&state.merge_pipeline);
            pass.set_bind_group(0, merge_bg, &[]);
            pass.draw_indirect(&state.sw_indirect, 16);
        }
        drop(pass);

        self.render_stats.used_sw_raster = true;
        self.render_stats.gbuffer_bytes_per_px = if cfg!(feature = "materials") { 28 } else { 12 };
    }
}
