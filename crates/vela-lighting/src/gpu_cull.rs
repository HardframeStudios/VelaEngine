//! Stage 2 GPU-driven cluster frustum culling, two-phase Mara-McGuire Hi-Z occlusion
//! with compact Pass-1 reject queues, indexed virtual-cluster compaction (`1` indirect draw
//! per pass on Metal/Vulkan/DX12/WebGPU), and whole-instance batched GPU occlusion.

#[path = "gpu_cull_buffers.rs"]
pub mod buffers;
pub use buffers::*;

#[cfg(feature = "hdr")]
use crate::gpu_targets::HDR_FORMAT;
use crate::{
    OcclusionStats,
    gpu_layouts::{FORWARD_LIT_SHADER, shader_module},
    gpu_pyramid::DepthPyramid,
};
use std::sync::mpsc::{self, Receiver, SyncSender};
use wgpu as w;

pub const CLUSTER_CULL_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/cluster_cull.wgsl"));
pub const CLUSTER_COMPACT_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/cluster_compact.wgsl"));
pub const INSTANCE_CULL_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/instance_cull.wgsl"));

/// GPU-driven cluster culler, triangle compactor, whole-instance batched occluder,
/// and virtual-pulling render pipelines owned by [`crate::gpu::LitRenderer`].
pub struct GpuClusterCuller {
    pub layouts: CullLayouts,
    pub reset_cull_pipeline: w::ComputePipeline,
    pub cull_early_pipeline: w::ComputePipeline,
    pub cull_late_pipeline: w::ComputePipeline,
    pub prepare_early_pipeline: w::ComputePipeline,
    pub prepare_late_pipeline: w::ComputePipeline,
    pub compact_pipeline: w::ComputePipeline,
    pub clamp_compact_pipeline: w::ComputePipeline,
    pub reset_inst_pipeline: w::ComputePipeline,
    pub cull_inst_early_pipeline: w::ComputePipeline,
    pub prepare_inst_late_pipeline: w::ComputePipeline,
    pub cull_inst_late_pipeline: w::ComputePipeline,
    pub lit_ldr_virtual: w::RenderPipeline,
    #[cfg(feature = "hdr")]
    pub lit_hdr_virtual: w::RenderPipeline,
    #[cfg(feature = "hdr")]
    pub prepass_virtual: w::RenderPipeline,
    #[cfg(feature = "csm")]
    pub shadow_virtual: w::RenderPipeline,
    pub fallback_pyramid: w::TextureView,
    pub main_clusters: ClusterSlotBuffers,
    #[cfg(feature = "csm")]
    pub shadow_static_clusters: [ClusterSlotBuffers; 4],
    #[cfg(feature = "csm")]
    pub shadow_movable_clusters: [ClusterSlotBuffers; 4],
    #[cfg(feature = "csm")]
    pub shadow_combined_clusters: [ClusterSlotBuffers; 4],
    pub whole_insts: WholeInstSlotBuffers,
    /// Shared GPU occlusion stats counters `[early_drawn, late_drawn, candidates, 0]`.
    pub stats_buf: w::Buffer,
    pub stats_staging: w::Buffer,
    pub stats_tx: SyncSender<bool>,
    pub stats_rx: Receiver<bool>,
    pub stats_pending: bool,
    pub frame_ran_clusters: bool,
    pub frame_ran_whole: bool,
    pub inflight_clusters: bool,
    pub inflight_whole: bool,
    pub last_encoded_any: bool,
    pub sample_seq: u64,
    pub latest_stats: OcclusionStats,
    pub main_occlusion_active: bool,
}

impl GpuClusterCuller {
    pub fn new(device: &w::Device, pl: VirtualPipelineLayouts<'_>) -> Self {
        let cs = w::ShaderStages::COMPUTE;
        let cull_bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela-lighting cluster cull bgl"),
            entries: &[
                compute_uniform(0),
                ro_storage(1, cs),
                ro_storage(2, cs),
                ro_storage(3, cs),
                rw_storage(4),
                rw_storage(5),
                rw_storage(6),
                rw_storage(7),
                w::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: cs,
                    ty: w::BindingType::Texture {
                        sample_type: w::TextureSampleType::Float { filterable: false },
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let compact_bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela-lighting cluster compact bgl"),
            entries: &[
                compute_uniform(0),
                ro_storage(1, cs),
                ro_storage(2, cs),
                ro_storage(3, cs),
                ro_storage(4, cs),
                ro_storage(5, cs),
                rw_storage(6),
                rw_storage(7),
            ],
        });
        let inst_bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela-lighting inst cull bgl"),
            entries: &[
                compute_uniform(0),
                ro_storage(1, cs),
                ro_storage(2, cs),
                ro_storage(3, cs),
                rw_storage(4),
                rw_storage(5),
                rw_storage(6),
                rw_storage(7),
                w::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: cs,
                    ty: w::BindingType::Texture {
                        sample_type: w::TextureSampleType::Float { filterable: false },
                        view_dimension: w::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let vs = w::ShaderStages::VERTEX;
        let virtual_bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela-lighting virtual draw bgl"),
            entries: &[ro_storage(0, vs), ro_storage(1, vs), ro_storage(2, vs)],
        });

        let cull_mod = shader_module(device, "vela-lighting cluster_cull", CLUSTER_CULL_SHADER);
        let cull_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting cluster cull pl"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let compact_mod = shader_module(
            device,
            "vela-lighting cluster_compact",
            CLUSTER_COMPACT_SHADER,
        );
        let compact_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting cluster compact pl"),
            bind_group_layouts: &[Some(&compact_bgl)],
            immediate_size: 0,
        });
        let inst_mod = shader_module(device, "vela-lighting instance_cull", INSTANCE_CULL_SHADER);
        let inst_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting instance cull pl"),
            bind_group_layouts: &[Some(&inst_bgl)],
            immediate_size: 0,
        });

        let lit_mod = shader_module(device, "vela-lighting forward_lit", FORWARD_LIT_SHADER);
        let lit_v_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting lit virtual pl"),
            bind_group_layouts: &[Some(pl.lit_bgl), Some(pl.instances_bgl), Some(&virtual_bgl)],
            immediate_size: 0,
        });
        let lit_ldr_virtual = create_lit_pipeline_virtual(
            device,
            &lit_v_pl,
            &lit_mod,
            pl.surface_format,
            true,
            w::CompareFunction::Greater,
        );
        #[cfg(feature = "hdr")]
        let lit_hdr_virtual = create_lit_pipeline_virtual(
            device,
            &lit_v_pl,
            &lit_mod,
            HDR_FORMAT,
            false,
            w::CompareFunction::GreaterEqual,
        );
        #[cfg(feature = "hdr")]
        let prepass_virtual = {
            let pre_mod = shader_module(
                device,
                "vela-lighting prepass",
                crate::gpu_layouts::PREPASS_SHADER,
            );
            let pre_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela-lighting prepass virtual pl"),
                bind_group_layouts: &[
                    Some(pl.prepass_bgl),
                    Some(pl.instances_bgl),
                    Some(&virtual_bgl),
                ],
                immediate_size: 0,
            });
            create_prepass_pipeline_virtual(device, &pre_pl, &pre_mod)
        };
        #[cfg(feature = "csm")]
        let shadow_virtual = {
            let shd_mod = shader_module(
                device,
                "vela-lighting shadow_depth",
                crate::gpu_layouts::SHADOW_DEPTH_SHADER,
            );
            let shd_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela-lighting shadow virtual pl"),
                bind_group_layouts: &[
                    Some(pl.shadow_bgl),
                    Some(pl.instances_bgl),
                    Some(&virtual_bgl),
                ],
                immediate_size: 0,
            });
            create_shadow_pipeline_virtual(device, &shd_pl, &shd_mod)
        };

        let fallback_tex = device.create_texture(&w::TextureDescriptor {
            label: Some("vela-lighting cull fallback pyr"),
            size: w::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: w::TextureFormat::R32Float,
            usage: w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let fallback_pyramid = fallback_tex.create_view(&Default::default());

        let stats_buf = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting cull stats"),
            size: CLUSTER_STATS_BYTES,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let stats_staging = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela-lighting cull stats staging"),
            size: TOTAL_STATS_BYTES,
            usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let (stats_tx, stats_rx) = mpsc::sync_channel(1);

        Self {
            layouts: CullLayouts {
                cull_bgl,
                compact_bgl,
                inst_bgl,
                virtual_bgl,
            },
            reset_cull_pipeline: make_compute(
                device,
                "reset_cull",
                &cull_pl,
                &cull_mod,
                "reset_cull",
            ),
            cull_early_pipeline: make_compute(
                device,
                "cull_clusters_early",
                &cull_pl,
                &cull_mod,
                "cull_clusters_early",
            ),
            cull_late_pipeline: make_compute(
                device,
                "cull_clusters_late",
                &cull_pl,
                &cull_mod,
                "cull_clusters_late",
            ),
            prepare_early_pipeline: make_compute(
                device,
                "prepare_early_compact",
                &cull_pl,
                &cull_mod,
                "prepare_early_compact",
            ),
            prepare_late_pipeline: make_compute(
                device,
                "prepare_late_compact",
                &cull_pl,
                &cull_mod,
                "prepare_late_compact",
            ),
            compact_pipeline: make_compute(
                device,
                "compact_cluster_tris",
                &compact_pl,
                &compact_mod,
                "compact_cluster_tris",
            ),
            clamp_compact_pipeline: make_compute(
                device,
                "clamp_compact_args",
                &compact_pl,
                &compact_mod,
                "clamp_compact_args",
            ),
            reset_inst_pipeline: make_compute(
                device,
                "reset_inst_draws",
                &inst_pl,
                &inst_mod,
                "reset_inst_draws",
            ),
            cull_inst_early_pipeline: make_compute(
                device,
                "cull_instances_early",
                &inst_pl,
                &inst_mod,
                "cull_instances_early",
            ),
            prepare_inst_late_pipeline: make_compute(
                device,
                "prepare_inst_late",
                &inst_pl,
                &inst_mod,
                "prepare_inst_late",
            ),
            cull_inst_late_pipeline: make_compute(
                device,
                "cull_instances_late",
                &inst_pl,
                &inst_mod,
                "cull_instances_late",
            ),
            lit_ldr_virtual,
            #[cfg(feature = "hdr")]
            lit_hdr_virtual,
            #[cfg(feature = "hdr")]
            prepass_virtual,
            #[cfg(feature = "csm")]
            shadow_virtual,
            fallback_pyramid,
            main_clusters: ClusterSlotBuffers::new(device, true),
            #[cfg(feature = "csm")]
            shadow_static_clusters: std::array::from_fn(|_| ClusterSlotBuffers::new(device, false)),
            #[cfg(feature = "csm")]
            shadow_movable_clusters: std::array::from_fn(|_| {
                ClusterSlotBuffers::new(device, false)
            }),
            #[cfg(feature = "csm")]
            shadow_combined_clusters: std::array::from_fn(|_| {
                ClusterSlotBuffers::new(device, false)
            }),
            whole_insts: WholeInstSlotBuffers::new(device),
            stats_buf,
            stats_staging,
            stats_tx,
            stats_rx,
            stats_pending: false,
            frame_ran_clusters: false,
            frame_ran_whole: false,
            inflight_clusters: false,
            inflight_whole: false,
            last_encoded_any: false,
            sample_seq: 0,
            latest_stats: OcclusionStats::default(),
            main_occlusion_active: false,
        }
    }

    pub fn prepare_cluster_slot(
        slot: &mut ClusterSlotBuffers,
        device: &w::Device,
        queue: &w::Queue,
        cfg: ClusterSlotPrepare<'_>,
    ) {
        let ClusterSlotPrepare {
            layouts,
            stats_buf,
            fallback_pyramid,
            pool,
            jobs,
            cam,
            pyramid,
            record_stats,
        } = cfg;
        slot.active_clusters = jobs.total_clusters;
        if jobs.total_clusters == 0 || jobs.jobs.is_empty() {
            return;
        }
        slot.ensure_capacity(
            device,
            jobs.jobs.len() as u32,
            jobs.total_clusters,
            jobs.total_tris,
        );
        queue.write_buffer(&slot.jobs_buf, 0, bytemuck::cast_slice(jobs.jobs));

        let planes = frustum_planes(cam.clip);
        let test_hiz = pyramid.is_some();
        let prev_valid = pyramid.is_some_and(|p| p.valid);
        let pyr_levels = pyramid.map_or(1.0, |p| p.levels.len().max(1) as f32);
        let hiz_size = [
            cam.size[0].max(1) as f32,
            cam.size[1].max(1) as f32,
            pyr_levels,
            0.0,
        ];

        let early_flags = (u32::from(test_hiz) << 1)
            | (u32::from(record_stats) << 2)
            | (u32::from(prev_valid) << 3);
        let (prev_clip, prev_view, prev_proj, prev_no) = pyramid.map_or(
            (
                cam.clip,
                cam.view,
                [
                    cam.proj.x_axis.x,
                    cam.proj.y_axis.y,
                    cam.proj.z_axis.z,
                    cam.proj.w_axis.z,
                ],
                [cam.near, if cam.is_ortho { 1.0 } else { 0.0 }, 0.0, 0.0],
            ),
            |p| (p.clip, p.view, p.proj_info, p.near_ortho),
        );
        let early_params = ClusterCullParams {
            clip: cam.clip.to_cols_array_2d(),
            hiz_clip: prev_clip.to_cols_array_2d(),
            hiz_view: prev_view.to_cols_array_2d(),
            planes,
            hiz_proj_info: prev_proj,
            hiz_near_ortho: prev_no,
            hiz_size,
            state: [
                jobs.total_clusters,
                jobs.jobs.len() as u32,
                early_flags,
                slot.vis_cap,
            ],
        };
        queue.write_buffer(
            &slot.cull_params_early,
            0,
            bytemuck::bytes_of(&early_params),
        );

        let early_compact = CompactParams {
            clip: cam.clip.to_cols_array_2d(),
            limits: [slot.indices_cap, 0, 0, 0],
        };
        queue.write_buffer(
            &slot.compact_params_early,
            0,
            bytemuck::bytes_of(&early_compact),
        );

        if slot.has_late {
            let late_flags =
                1u32 | (u32::from(test_hiz) << 1) | (u32::from(record_stats) << 2) | 8u32;
            let late_params = ClusterCullParams {
                clip: cam.clip.to_cols_array_2d(),
                hiz_clip: cam.clip.to_cols_array_2d(),
                hiz_view: cam.view.to_cols_array_2d(),
                planes,
                hiz_proj_info: [
                    cam.proj.x_axis.x,
                    cam.proj.y_axis.y,
                    cam.proj.z_axis.z,
                    cam.proj.w_axis.z,
                ],
                hiz_near_ortho: [cam.near, if cam.is_ortho { 1.0 } else { 0.0 }, 0.0, 0.0],
                hiz_size,
                state: [
                    jobs.total_clusters,
                    jobs.jobs.len() as u32,
                    late_flags,
                    slot.vis_cap,
                ],
            };
            queue.write_buffer(&slot.cull_params_late, 0, bytemuck::bytes_of(&late_params));
            let late_compact = CompactParams {
                clip: cam.clip.to_cols_array_2d(),
                limits: [slot.indices_cap, 1, 0, 0],
            };
            queue.write_buffer(
                &slot.compact_params_late,
                0,
                bytemuck::bytes_of(&late_compact),
            );
        }

        let pyr_gen = pyramid.map_or(0, |p| p.texture_generation);
        let cull_key = (
            pool.pool_generation,
            pool.instances_generation,
            pyr_gen,
            slot.self_gen,
        );
        if slot.cached_cull_key != cull_key || slot.cull_bg_early.is_none() {
            let owned_view = pyramid
                .and_then(|p| p.texture.as_ref())
                .map(|t| t.create_view(&Default::default()));
            let pyr_view = owned_view.as_ref().unwrap_or(fallback_pyramid);
            let make_cull_bg = |params_buf: &w::Buffer, vis_buf: &w::Buffer| {
                device.create_bind_group(&w::BindGroupDescriptor {
                    label: Some("vela-lighting cluster cull bg"),
                    layout: &layouts.cull_bgl,
                    entries: &[
                        buf_entry(0, params_buf),
                        buf_entry(1, pool.instances),
                        buf_entry(2, pool.cluster_meta),
                        buf_entry(3, &slot.jobs_buf),
                        buf_entry(4, vis_buf),
                        buf_entry(5, &slot.reject_buf),
                        buf_entry(6, &slot.ctrl_buf),
                        buf_entry(7, stats_buf),
                        w::BindGroupEntry {
                            binding: 8,
                            resource: w::BindingResource::TextureView(pyr_view),
                        },
                    ],
                })
            };
            slot.cull_bg_early = Some(make_cull_bg(&slot.cull_params_early, &slot.vis_early));
            if slot.has_late {
                slot.cull_bg_late = Some(make_cull_bg(&slot.cull_params_late, &slot.vis_late));
            }
            slot.cached_cull_key = cull_key;
        }

        let compact_key = (
            pool.pool_generation,
            pool.instances_generation,
            slot.self_gen,
        );
        if slot.cached_compact_key != compact_key || slot.compact_bg_early.is_none() {
            let make_compact =
                |params_buf: &w::Buffer, vis_buf: &w::Buffer, idx_buf: &w::Buffer| {
                    device.create_bind_group(&w::BindGroupDescriptor {
                        label: Some("vela-lighting cluster compact bg"),
                        layout: &layouts.compact_bgl,
                        entries: &[
                            buf_entry(0, params_buf),
                            buf_entry(1, pool.instances),
                            buf_entry(2, pool.vertices),
                            buf_entry(3, pool.cluster_verts),
                            buf_entry(4, pool.cluster_tris),
                            buf_entry(5, vis_buf),
                            buf_entry(6, idx_buf),
                            buf_entry(7, &slot.ctrl_buf),
                        ],
                    })
                };
            let make_virtual = |vis_buf: &w::Buffer| {
                device.create_bind_group(&w::BindGroupDescriptor {
                    label: Some("vela-lighting virtual draw bg"),
                    layout: &layouts.virtual_bgl,
                    entries: &[
                        buf_entry(0, pool.vertices),
                        buf_entry(1, pool.cluster_verts),
                        buf_entry(2, vis_buf),
                    ],
                })
            };
            slot.compact_bg_early = Some(make_compact(
                &slot.compact_params_early,
                &slot.vis_early,
                &slot.indices_early,
            ));
            slot.virtual_bg_early = Some(make_virtual(&slot.vis_early));
            if slot.has_late {
                slot.compact_bg_late = Some(make_compact(
                    &slot.compact_params_late,
                    &slot.vis_late,
                    &slot.indices_late,
                ));
                slot.virtual_bg_late = Some(make_virtual(&slot.vis_late));
            }
            slot.cached_compact_key = compact_key;
        }
    }

    pub fn prepare_whole_instances(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pool: GpuClusterPoolRef<'_>,
        whole: Option<GpuWholeStreamRef<'_>>,
        cam: CullCamera,
        pyramid: Option<&DepthPyramid>,
    ) {
        self.whole_insts.active_batches = 0;
        self.whole_insts.active_instances = 0;
        let (Some(whole), Some(pyr)) = (whole, pyramid) else {
            return;
        };
        if whole.batches.is_empty() || whole.total_instances == 0 || cam.size.contains(&0) {
            return;
        }
        let max_row_end = whole
            .batches
            .iter()
            .map(|b| b.draw_base[3] + b.count_prefix[0])
            .max()
            .unwrap_or(whole.total_instances);
        self.whole_insts
            .ensure_capacity(device, whole.batches.len() as u32, max_row_end);
        queue.write_buffer(
            &self.whole_insts.batches_buf,
            0,
            bytemuck::cast_slice(whole.batches),
        );
        let hiz_size = [
            cam.size[0] as f32,
            cam.size[1] as f32,
            pyr.levels.len().max(1) as f32,
            0.0,
        ];
        let early_p = InstCullParams {
            hiz_clip: pyr.clip.to_cols_array_2d(),
            hiz_size,
            state: [
                whole.total_instances,
                whole.batches.len() as u32,
                u32::from(pyr.valid) << 1,
                self.whole_insts.rows_cap,
            ],
        };
        let late_p = InstCullParams {
            hiz_clip: cam.clip.to_cols_array_2d(),
            hiz_size,
            state: [
                whole.total_instances,
                whole.batches.len() as u32,
                1u32 | 2u32,
                self.whole_insts.rows_cap,
            ],
        };
        queue.write_buffer(
            &self.whole_insts.params_early,
            0,
            bytemuck::bytes_of(&early_p),
        );
        queue.write_buffer(
            &self.whole_insts.params_late,
            0,
            bytemuck::bytes_of(&late_p),
        );

        let key = (
            pool.instances_generation,
            whole.rows_generation,
            pyr.texture_generation,
            self.whole_insts.self_gen,
        );
        if self.whole_insts.cached_key != key || self.whole_insts.bg_early.is_none() {
            let owned_view = pyr
                .texture
                .as_ref()
                .map(|t| t.create_view(&Default::default()));
            let pyr_view = owned_view.as_ref().unwrap_or(&self.fallback_pyramid);
            let make_bg = |params: &w::Buffer, draws: &w::Buffer, rows: &w::Buffer| {
                device.create_bind_group(&w::BindGroupDescriptor {
                    label: Some("vela-lighting whole inst cull bg"),
                    layout: &self.layouts.inst_bgl,
                    entries: &[
                        buf_entry(0, params),
                        buf_entry(1, pool.instances),
                        buf_entry(2, &self.whole_insts.batches_buf),
                        buf_entry(3, whole.rows),
                        buf_entry(4, draws),
                        buf_entry(5, rows),
                        buf_entry(6, &self.whole_insts.reject_insts),
                        buf_entry(7, &self.whole_insts.ctrl_buf),
                        w::BindGroupEntry {
                            binding: 8,
                            resource: w::BindingResource::TextureView(pyr_view),
                        },
                    ],
                })
            };
            self.whole_insts.bg_early = Some(make_bg(
                &self.whole_insts.params_early,
                &self.whole_insts.early_draws,
                &self.whole_insts.early_rows,
            ));
            self.whole_insts.bg_late = Some(make_bg(
                &self.whole_insts.params_late,
                &self.whole_insts.late_draws,
                &self.whole_insts.late_rows,
            ));
            self.whole_insts.cached_key = key;
        }
        self.whole_insts.active_batches = whole.batches.len() as u32;
        self.whole_insts.active_instances = whole.total_instances;
    }

    pub fn encode_cluster_early_cull(
        &self,
        pass: &mut w::ComputePass<'_>,
        slot: &ClusterSlotBuffers,
    ) {
        let Some(cull_bg) = &slot.cull_bg_early else {
            return;
        };
        if slot.active_clusters == 0 {
            return;
        }
        pass.set_bind_group(0, cull_bg, &[]);
        pass.set_pipeline(&self.reset_cull_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(&self.cull_early_pipeline);
        pass.dispatch_workgroups(slot.active_clusters.div_ceil(64), 1, 1);
        pass.set_pipeline(&self.prepare_early_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
    }

    pub fn copy_cluster_dispatch(encoder: &mut w::CommandEncoder, slot: &ClusterSlotBuffers) {
        if slot.active_clusters == 0 {
            return;
        }
        encoder.copy_buffer_to_buffer(&slot.ctrl_buf, 0, &slot.dispatch_buf, 0, CTRL_BYTES);
    }

    pub fn encode_cluster_early_compact(
        &self,
        pass: &mut w::ComputePass<'_>,
        slot: &ClusterSlotBuffers,
    ) {
        let Some(compact_bg) = &slot.compact_bg_early else {
            return;
        };
        if slot.active_clusters == 0 {
            return;
        }
        pass.set_bind_group(0, compact_bg, &[]);
        pass.set_pipeline(&self.compact_pipeline);
        pass.dispatch_workgroups_indirect(&slot.dispatch_buf, 0);
        pass.set_pipeline(&self.clamp_compact_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
    }

    pub fn encode_cluster_late_cull(
        &self,
        pass: &mut w::ComputePass<'_>,
        slot: &ClusterSlotBuffers,
    ) {
        let Some(cull_bg) = &slot.cull_bg_late else {
            return;
        };
        if slot.active_clusters == 0 || !slot.has_late {
            return;
        }
        pass.set_bind_group(0, cull_bg, &[]);
        pass.set_pipeline(&self.cull_late_pipeline);
        pass.dispatch_workgroups_indirect(&slot.dispatch_buf, 16);
        pass.set_pipeline(&self.prepare_late_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
    }

    pub fn encode_cluster_late_compact(
        &self,
        pass: &mut w::ComputePass<'_>,
        slot: &ClusterSlotBuffers,
    ) {
        let Some(compact_bg) = &slot.compact_bg_late else {
            return;
        };
        if slot.active_clusters == 0 || !slot.has_late {
            return;
        }
        pass.set_bind_group(0, compact_bg, &[]);
        pass.set_pipeline(&self.compact_pipeline);
        pass.dispatch_workgroups_indirect(&slot.dispatch_buf, 64);
        pass.set_pipeline(&self.clamp_compact_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
    }

    pub fn encode_whole_early_into(&self, pass: &mut w::ComputePass<'_>) {
        let Some(bg) = &self.whole_insts.bg_early else {
            return;
        };
        if self.whole_insts.active_batches == 0 || self.whole_insts.active_instances == 0 {
            return;
        }
        pass.set_bind_group(0, bg, &[]);
        pass.set_pipeline(&self.reset_inst_pipeline);
        pass.dispatch_workgroups(self.whole_insts.active_batches.div_ceil(64), 1, 1);
        pass.set_pipeline(&self.cull_inst_early_pipeline);
        pass.dispatch_workgroups(self.whole_insts.active_instances.div_ceil(64), 1, 1);
        pass.set_pipeline(&self.prepare_inst_late_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
    }

    pub fn copy_whole_dispatch(&self, encoder: &mut w::CommandEncoder) {
        if self.whole_insts.active_batches == 0 || self.whole_insts.active_instances == 0 {
            return;
        }
        encoder.copy_buffer_to_buffer(
            &self.whole_insts.ctrl_buf,
            0,
            &self.whole_insts.dispatch_buf,
            0,
            16,
        );
    }

    pub fn encode_whole_late_into(&self, pass: &mut w::ComputePass<'_>) {
        let Some(bg) = &self.whole_insts.bg_late else {
            return;
        };
        if self.whole_insts.active_batches == 0 || self.whole_insts.active_instances == 0 {
            return;
        }
        pass.set_bind_group(0, bg, &[]);
        pass.set_pipeline(&self.reset_inst_pipeline);
        pass.dispatch_workgroups(self.whole_insts.active_batches.div_ceil(64), 1, 1);
        pass.set_pipeline(&self.cull_inst_late_pipeline);
        pass.dispatch_workgroups_indirect(&self.whole_insts.dispatch_buf, 0);
    }

    /// Issue one `draw_indexed_indirect` call for a compacted virtual-cluster slot.
    pub fn draw_virtual_slot(pass: &mut w::RenderPass<'_>, slot: &ClusterSlotBuffers, late: bool) {
        if slot.active_clusters == 0 {
            return;
        }
        let (vbg, idx_buf, ctrl_off) = if late {
            (&slot.virtual_bg_late, &slot.indices_late, 80u64)
        } else {
            (&slot.virtual_bg_early, &slot.indices_early, 32u64)
        };
        let Some(vbg) = vbg else {
            return;
        };
        pass.set_bind_group(2, vbg, &[]);
        pass.set_index_buffer(idx_buf.slice(..), w::IndexFormat::Uint32);
        pass.draw_indexed_indirect(&slot.ctrl_buf, ctrl_off);
    }

    pub fn begin_frame_stats(
        &mut self,
        encoder: &mut w::CommandEncoder,
        ran_clusters: bool,
        ran_whole: bool,
    ) {
        self.frame_ran_clusters = ran_clusters;
        self.frame_ran_whole = ran_whole;
        if ran_clusters {
            encoder.clear_buffer(&self.stats_buf, 0, None);
        }
    }

    pub fn finish_stats(&mut self, encoder: &mut w::CommandEncoder) {
        let ran_c = std::mem::replace(&mut self.frame_ran_clusters, false);
        let ran_w = std::mem::replace(&mut self.frame_ran_whole, false);
        let ran_any = ran_c || ran_w;
        self.last_encoded_any = ran_any;
        if !ran_any {
            if !self.stats_pending {
                self.latest_stats = OcclusionStats::default();
            }
            return;
        }
        if self.stats_pending {
            return;
        }
        if ran_c {
            encoder.copy_buffer_to_buffer(
                &self.stats_buf,
                0,
                &self.stats_staging,
                0,
                CLUSTER_STATS_BYTES,
            );
        }
        if ran_w {
            encoder.copy_buffer_to_buffer(
                &self.whole_insts.ctrl_buf,
                0,
                &self.stats_staging,
                CLUSTER_STATS_BYTES,
                INST_CTRL_BYTES,
            );
        }
        let tx = self.stats_tx.clone();
        encoder.map_buffer_on_submit(&self.stats_staging, w::MapMode::Read, .., move |r| {
            let _ = tx.try_send(r.is_ok());
        });
        self.inflight_clusters = ran_c;
        self.inflight_whole = ran_w;
        self.stats_pending = true;
    }

    pub fn poll_stats(&mut self) -> OcclusionStats {
        if let Ok(mapped) = self.stats_rx.try_recv() {
            self.stats_pending = false;
            if mapped {
                if let Ok(bytes) = self.stats_staging.get_mapped_range(..) {
                    let [ce, cl, cc, _] = if self.inflight_clusters {
                        bytemuck::pod_read_unaligned::<[u32; 4]>(&bytes[0..16])
                    } else {
                        [0; 4]
                    };
                    let [_, _, _, _, we, wl, wc, _] = if self.inflight_whole {
                        bytemuck::pod_read_unaligned::<[u32; 8]>(&bytes[16..48])
                    } else {
                        [0; 8]
                    };
                    let early_drawn = ce.saturating_add(we);
                    let late_drawn = cl.saturating_add(wl);
                    let candidates = cc.saturating_add(wc);
                    let skipped = candidates.saturating_sub(early_drawn.saturating_add(late_drawn));
                    self.sample_seq = self.sample_seq.wrapping_add(1);
                    self.latest_stats = OcclusionStats {
                        sample_seq: self.sample_seq,
                        candidates,
                        early_drawn,
                        late_drawn,
                        skipped,
                    };
                }
                self.stats_staging.unmap();
            }
        }
        if !self.last_encoded_any {
            self.latest_stats = OcclusionStats::default();
        }
        self.latest_stats
    }
}
