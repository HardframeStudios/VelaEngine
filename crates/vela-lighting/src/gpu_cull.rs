//! Stage 2 GPU-driven cluster frustum culling, two-phase Mara-McGuire Hi-Z occlusion
//! with compact Pass-1 reject queues, indexed virtual-cluster compaction (`1` indirect draw
//! per pass on Metal/Vulkan/DX12/WebGPU), and whole-instance batched GPU occlusion.

#[path = "gpu_cull_buffers.rs"]
pub mod buffers;
pub use buffers::*;
#[path = "gpu_cull_again.rs"]
pub mod again;
pub use again::*;
#[path = "gpu_cull_dag.rs"]
pub mod dag;
#[path = "gpu_cull_lost.rs"]
pub mod lost;
#[path = "gpu_cull_prepare.rs"]
pub mod prepare;
pub use dag::*;
pub use lost::*;

use crate::{
    OcclusionStats, gpu_coverage::Coverage, gpu_prewarm::lazy_compute, gpu_pyramid::DepthPyramid,
};
#[cfg(feature = "hdr")]
use crate::{
    gpu_coverage::{PrepassKind, PrepassPipelines},
    gpu_targets::HDR_FORMAT,
};
use std::sync::mpsc::{self, Receiver, SyncSender};
use vela_shader::{LazyCompute, LazyPipeline, LazyRender};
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
    pub reset_cull_pipeline: LazyCompute,
    pub cull_early_pipeline: LazyCompute,
    pub cull_late_pipeline: LazyCompute,
    pub prepare_early_pipeline: LazyCompute,
    pub prepare_late_pipeline: LazyCompute,
    pub compact_pipeline: LazyCompute,
    pub clamp_compact_pipeline: LazyCompute,
    #[cfg(feature = "gpu-driven")]
    pub compact_inst_pipeline: LazyCompute,
    pub reset_inst_pipeline: LazyCompute,
    pub cull_inst_early_pipeline: LazyCompute,
    pub prepare_inst_late_pipeline: LazyCompute,
    pub cull_inst_late_pipeline: LazyCompute,
    pub dag: DagCullPipelines,
    pub lit_ldr_virtual: LazyRender,
    #[cfg(feature = "hdr")]
    pub lit_hdr_virtual: LazyRender,
    #[cfg(feature = "hdr")]
    pub prepass_virtual: PrepassPipelines,
    #[cfg(feature = "csm")]
    pub shadow_virtual: LazyRender,
    #[cfg(feature = "csm")]
    pub shadow_virtual_masked: LazyRender,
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
    pub frame_ran_dag: bool,
    pub frame_ran_whole: bool,
    pub inflight_clusters: bool,
    pub inflight_dag: bool,
    pub inflight_whole: bool,
    pub last_encoded_any: bool,
    pub sample_seq: u64,
    pub latest_stats: OcclusionStats,
    pub lost: LostReadback,
    /// Compacted early and late commands from the last asynchronous stats sample.
    #[cfg(feature = "gpu-driven")]
    pub live_draws: [u32; 2],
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
        let compact_bgl = crate::contracts::cluster_compact_contract().create_bind_group_layout(
            device,
            0,
            Some("vela-lighting cluster compact bgl"),
        );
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
        let dag_bgl = create_dag_bgl(device);
        let prepare = prepare::PrepareLayouts::new(device);
        let dag = DagCullPipelines::new(device, &dag_bgl, &prepare.dag);

        // SAFETY: Build-time Naga-validated GLSL shader matching crate::contracts::cluster_cull_contract().
        let cull_mod = unsafe {
            crate::gpu_layouts::create_trusted_shader_module(
                device,
                Some("vela-lighting cluster_cull"),
                CLUSTER_CULL_SHADER,
            )
        };
        let cull_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting cluster cull pl"),
            bind_group_layouts: &[Some(&cull_bgl)],
            immediate_size: 0,
        });
        let cull_prepare_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting cluster prepare pl"),
            bind_group_layouts: &[Some(&prepare.cluster)],
            immediate_size: 0,
        });
        // SAFETY: Build-time Naga-validated GLSL shader matching crate::contracts::cluster_compact_contract().
        let compact_mod = unsafe {
            crate::gpu_layouts::create_trusted_shader_module(
                device,
                Some("vela-lighting cluster_compact"),
                CLUSTER_COMPACT_SHADER,
            )
        };
        let compact_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting cluster compact pl"),
            bind_group_layouts: &[Some(&compact_bgl)],
            immediate_size: 0,
        });
        // SAFETY: Build-time Naga-validated GLSL shader matching crate::contracts::instance_cull_contract().
        let inst_mod = unsafe {
            crate::gpu_layouts::create_trusted_shader_module(
                device,
                Some("vela-lighting instance_cull"),
                INSTANCE_CULL_SHADER,
            )
        };
        let inst_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting instance cull pl"),
            bind_group_layouts: &[Some(&inst_bgl)],
            immediate_size: 0,
        });
        let inst_prepare_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting instance prepare pl"),
            bind_group_layouts: &[Some(&prepare.inst)],
            immediate_size: 0,
        });

        let lit_v_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting lit virtual pl"),
            bind_group_layouts: &[Some(pl.lit_bgl), Some(pl.instances_bgl), Some(&virtual_bgl)],
            immediate_size: 0,
        });
        let lit = |format, depth_write, depth_compare| {
            let (layout, module) = (lit_v_pl.clone(), pl.lit_mod.clone());
            let wraps = pl.map_wraps.clone();
            LazyPipeline::slow(device, move |device| {
                create_lit_pipeline_virtual(
                    device,
                    &layout,
                    &module,
                    format,
                    depth_write,
                    depth_compare,
                    wraps.options(),
                )
            })
        };
        let lit_ldr_virtual = lit(pl.surface_format, true, w::CompareFunction::Greater);
        #[cfg(feature = "hdr")]
        let lit_hdr_virtual = lit(HDR_FORMAT, false, w::CompareFunction::GreaterEqual);
        #[cfg(feature = "hdr")]
        let prepass_virtual = {
            let pre_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela-lighting prepass virtual pl"),
                bind_group_layouts: &[
                    Some(pl.prepass_bgl),
                    Some(pl.instances_bgl),
                    Some(&virtual_bgl),
                ],
                immediate_size: 0,
            });
            let kind = PrepassKind {
                clusters: true,
                ..Default::default()
            };
            PrepassPipelines::new(device, &pre_pl, pl.prepass_mod, pl.map_wraps, kind)
        };
        #[cfg(feature = "csm")]
        let (shadow_virtual, shadow_virtual_masked) = {
            let shd_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
                label: Some("vela-lighting shadow virtual pl"),
                bind_group_layouts: &[
                    Some(pl.shadow_bgl),
                    Some(pl.instances_bgl),
                    Some(&virtual_bgl),
                ],
                immediate_size: 0,
            });
            let shadow = |masked| {
                let (layout, module) = (shd_pl.clone(), pl.shadow_mod.clone());
                let wraps = pl.map_wraps.clone();
                LazyPipeline::new(device, move |device| {
                    let options = wraps.options();
                    create_shadow_pipeline_virtual(device, &layout, &module, masked, options)
                })
            };
            (shadow(false), shadow(true))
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
            reset_cull_pipeline: lazy_compute(
                device,
                "reset_cull",
                &cull_pl,
                &cull_mod,
                "reset_cull",
            ),
            cull_early_pipeline: lazy_compute(
                device,
                "cull_clusters_early",
                &cull_pl,
                &cull_mod,
                "cull_clusters_early",
            ),
            cull_late_pipeline: lazy_compute(
                device,
                "cull_clusters_late",
                &cull_pl,
                &cull_mod,
                "cull_clusters_late",
            ),
            prepare_early_pipeline: lazy_compute(
                device,
                "prepare_early_compact",
                &cull_prepare_pl,
                &cull_mod,
                "prepare_early_compact",
            ),
            prepare_late_pipeline: lazy_compute(
                device,
                "prepare_late_compact",
                &cull_prepare_pl,
                &cull_mod,
                "prepare_late_compact",
            ),
            compact_pipeline: lazy_compute(
                device,
                "compact_cluster_tris",
                &compact_pl,
                &compact_mod,
                "compact_cluster_tris",
            ),
            clamp_compact_pipeline: lazy_compute(
                device,
                "clamp_compact_args",
                &compact_pl,
                &compact_mod,
                "clamp_compact_args",
            ),
            #[cfg(feature = "gpu-driven")]
            compact_inst_pipeline: lazy_compute(
                device,
                "compact_inst_draws",
                &inst_pl,
                &inst_mod,
                "compact_inst_draws",
            ),
            reset_inst_pipeline: lazy_compute(
                device,
                "reset_inst_draws",
                &inst_pl,
                &inst_mod,
                "reset_inst_draws",
            ),
            cull_inst_early_pipeline: lazy_compute(
                device,
                "cull_instances_early",
                &inst_pl,
                &inst_mod,
                "cull_instances_early",
            ),
            prepare_inst_late_pipeline: lazy_compute(
                device,
                "prepare_inst_late",
                &inst_prepare_pl,
                &inst_mod,
                "prepare_inst_late",
            ),
            cull_inst_late_pipeline: lazy_compute(
                device,
                "cull_instances_late",
                &inst_pl,
                &inst_mod,
                "cull_instances_late",
            ),
            dag,
            lit_ldr_virtual,
            #[cfg(feature = "hdr")]
            lit_hdr_virtual,
            #[cfg(feature = "hdr")]
            prepass_virtual,
            #[cfg(feature = "csm")]
            shadow_virtual,
            #[cfg(feature = "csm")]
            shadow_virtual_masked,
            fallback_pyramid,
            main_clusters: ClusterSlotBuffers::new(device, true, &prepare),
            #[cfg(feature = "csm")]
            shadow_static_clusters: std::array::from_fn(|_| {
                ClusterSlotBuffers::new(device, false, &prepare)
            }),
            #[cfg(feature = "csm")]
            shadow_movable_clusters: std::array::from_fn(|_| {
                ClusterSlotBuffers::new(device, false, &prepare)
            }),
            #[cfg(feature = "csm")]
            shadow_combined_clusters: std::array::from_fn(|_| {
                ClusterSlotBuffers::new(device, false, &prepare)
            }),
            whole_insts: WholeInstSlotBuffers::new(device, &prepare),
            layouts: CullLayouts {
                prepare,
                cull_bgl,
                dag_bgl,
                compact_bgl,
                inst_bgl,
                virtual_bgl,
            },
            stats_buf,
            stats_staging,
            stats_tx,
            stats_rx,
            stats_pending: false,
            frame_ran_clusters: false,
            frame_ran_dag: false,
            frame_ran_whole: false,
            inflight_clusters: false,
            inflight_dag: false,
            inflight_whole: false,
            last_encoded_any: false,
            sample_seq: 0,
            latest_stats: OcclusionStats::default(),
            lost: LostReadback::default(),
            #[cfg(feature = "gpu-driven")]
            live_draws: [0; 2],
            main_occlusion_active: false,
        }
    }

    /// Flat clusters and DAG cuts append to the same visibility and index
    /// buffers. Reserve their sum before binding either writer: a growth
    /// during the second prepare would leave the first writing to old storage.
    pub fn prepare_geometry_slot(
        slot: &mut ClusterSlotBuffers,
        device: &w::Device,
        queue: &w::Queue,
        flat: ClusterSlotPrepare<'_>,
        jobs: GpuDagJobsRef<'_>,
    ) {
        if flat.jobs.total_clusters > 0 && jobs.total_tiles > 0 {
            slot.ensure_capacity(
                device,
                flat.jobs.jobs.len() as u32,
                flat.jobs
                    .total_clusters
                    .saturating_add(jobs.max_cut_clusters),
                flat.jobs.total_tris.saturating_add(jobs.max_cut_tris),
            );
        }
        let dag = DagSlotPrepare {
            layouts: flat.layouts,
            fallback_pyramid: flat.fallback_pyramid,
            pool: flat.pool,
            jobs,
            cam: flat.cam,
            pyramid: flat.pyramid,
            record_stats: flat.record_stats,
        };
        slot.coverage = flat.coverage;
        slot.view = Some(SlotView {
            cam: flat.cam,
            record_stats: flat.record_stats,
            lod_fade: jobs.lod_fade,
            max_cut_clusters: jobs.max_cut_clusters,
            max_cut_tris: jobs.max_cut_tris,
        });
        Self::prepare_cluster_slot(slot, device, queue, flat);
        prepare_dag_slot(slot, device, queue, dag);
        slot.note_bound(clusters, tris, jobs.over_budget);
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
            coverage: _,
        } = cfg;
        slot.active_clusters = jobs.total_clusters;
        slot.active_flat_tris = jobs.total_tris;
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

        let planes = cam.planes();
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
        let eye_lod = [cam.eye.x, cam.eye.y, cam.eye.z, cam.lod_scale];
        let cam_ortho = if cam.is_ortho { 1.0 } else { 0.0 };
        let early_params = ClusterCullParams {
            clip: cam.clip.to_cols_array_2d(),
            hiz_clip: prev_clip.to_cols_array_2d(),
            hiz_view: prev_view.to_cols_array_2d(),
            planes,
            eye_lod,
            hiz_proj_info: prev_proj,
            hiz_near_ortho: [prev_no[0], prev_no[1], cam.near, cam_ortho],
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

        let vp = [
            cam.size[0].max(1) as f32,
            cam.size[1].max(1) as f32,
            0.0,
            0.0,
        ];
        let early_compact = CompactParams {
            clip: cam.compact_clip(),
            viewport: vp,
            limits: [slot.indices_cap, 0, slot.split(), 0],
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
                eye_lod,
                hiz_proj_info: [
                    cam.proj.x_axis.x,
                    cam.proj.y_axis.y,
                    cam.proj.z_axis.z,
                    cam.proj.w_axis.z,
                ],
                hiz_near_ortho: [cam.near, cam_ortho, cam.near, cam_ortho],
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
                clip: cam.compact_clip(),
                viewport: vp,
                limits: [slot.indices_cap, 1, slot.split(), 0],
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
            planes: cam.planes(),
            hiz_size,
            state: [
                whole.total_instances,
                whole.batches.len() as u32,
                (u32::from(pyr.valid) << 1) | (u32::from(cfg!(feature = "gpu-driven")) << 2),
                self.whole_insts.rows_cap,
            ],
        };
        let late_p = InstCullParams {
            hiz_clip: cam.clip.to_cols_array_2d(),
            planes: early_p.planes,
            hiz_size,
            state: [
                whole.total_instances,
                whole.batches.len() as u32,
                1u32 | 2u32 | (u32::from(cfg!(feature = "gpu-driven")) << 2),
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
        self.whole_insts.solid_batches = whole.solid_batches;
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
        prepare::dispatch_threads(pass, slot.active_clusters);
        pass.set_bind_group(0, &slot.prepare.flat[0], &[]);
        pass.set_pipeline(&self.prepare_early_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
    }

    pub fn encode_cluster_early_compact(
        &self,
        pass: &mut w::ComputePass<'_>,
        slot: &ClusterSlotBuffers,
    ) {
        let Some(compact_bg) = &slot.compact_bg_early else {
            return;
        };
        if !slot.has_any() {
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
        pass.set_bind_group(0, &slot.prepare.flat[1], &[]);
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
        if !slot.has_any() || !slot.has_late {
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
        prepare::dispatch_threads(pass, self.whole_insts.active_batches);
        pass.set_pipeline(&self.cull_inst_early_pipeline);
        prepare::dispatch_threads(pass, self.whole_insts.active_instances);
        #[cfg(feature = "gpu-driven")]
        {
            pass.set_pipeline(&self.compact_inst_pipeline);
            prepare::dispatch_threads(pass, self.whole_insts.active_batches);
        }
        pass.set_bind_group(0, &self.whole_insts.prepare_bg, &[]);
        pass.set_pipeline(&self.prepare_inst_late_pipeline);
        pass.dispatch_workgroups(1, 1, 1);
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
        prepare::dispatch_threads(pass, self.whole_insts.active_batches);
        pass.set_pipeline(&self.cull_inst_late_pipeline);
        pass.dispatch_workgroups_indirect(&self.whole_insts.dispatch_buf, 0);
        #[cfg(feature = "gpu-driven")]
        {
            pass.set_pipeline(&self.compact_inst_pipeline);
            prepare::dispatch_threads(pass, self.whole_insts.active_batches);
        }
    }

    /// Draw the clusters of a shadow pass, each with the pipeline for its [`Coverage`].
    #[cfg(feature = "csm")]
    pub fn draw_shadow_slot(&self, pass: &mut w::RenderPass<'_>, slot: &ClusterSlotBuffers) {
        for (cutout, pipeline) in [
            (false, &self.shadow_virtual),
            (true, &self.shadow_virtual_masked),
        ] {
            if slot.coverage.has(cutout) {
                pass.set_pipeline(pipeline);
                Self::draw_virtual_part(pass, slot, false, cutout);
            }
        }
    }

    /// Draw a compacted virtual-cluster slot whole, whatever its [`Coverage`].
    pub fn draw_virtual_slot(pass: &mut w::RenderPass<'_>, slot: &ClusterSlotBuffers, late: bool) {
        for cutout in [false, true] {
            if slot.coverage.has(cutout) {
                Self::draw_virtual_part(pass, slot, late, cutout);
            }
        }
    }

    /// Issue one `draw_indexed_indirect` call for the clusters of a slot that cover all of
    /// their pixels or for those that may discard. Call it for what [`Coverage::has`].
    pub fn draw_virtual_part(
        pass: &mut w::RenderPass<'_>,
        slot: &ClusterSlotBuffers,
        late: bool,
        cutout: bool,
    ) {
        if !slot.has_any() {
            return;
        }
        let (vbg, idx_buf) = if late {
            (&slot.virtual_bg_late, &slot.indices_late)
        } else {
            (&slot.virtual_bg_early, &slot.indices_early)
        };
        let ctrl_off = match (slot.coverage == Coverage::Split && cutout, late) {
            (false, false) => 8 * 4,
            (false, true) => 20 * 4,
            (true, false) => 48 * 4,
            (true, true) => 56 * 4,
        };
        let Some(vbg) = vbg else {
            return;
        };
        pass.set_bind_group(2, vbg, &[]);
        pass.set_index_buffer(idx_buf.slice(..), w::IndexFormat::Uint32);
        pass.draw_indexed_indirect(&slot.ctrl_buf, ctrl_off);
    }
}
