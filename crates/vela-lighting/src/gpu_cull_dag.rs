//! Stage 3 & Stage 4 GPU-driven cluster DAG traversal pipelines, bind-group caching,
//! and compute dispatch helpers for [`crate::gpu_cull::GpuClusterCuller`].

use crate::gpu_prewarm::lazy_compute;
use crate::{
    OcclusionStats,
    gpu_cull::{
        GpuClusterCuller,
        buffers::{
            CLUSTER_STATS_BYTES, ClusterSlotBuffers, CompactParams, CullCamera, CullLayouts,
            DAG_STATS_OFFSET, DagCullParams, GpuClusterPoolRef, GpuDagJobsRef, INST_CTRL_BYTES,
            buf_entry, compute_uniform, ro_storage, rw_storage,
        },
        prepare::dispatch_threads,
    },
    gpu_pyramid::DepthPyramid,
};
use vela_shader::LazyCompute;
use wgpu as w;

pub const DAG_CULL_SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/dag_cull.wgsl"));

/// Bundled compute pipelines compiled from `dag_cull.glsl`.
pub struct DagCullPipelines {
    pub reset_dag: LazyCompute,
    pub cull_tiles: LazyCompute,
    pub prepare_groups: LazyCompute,
    pub cut_groups: LazyCompute,
    pub prepare_early: LazyCompute,
    pub cull_late: LazyCompute,
    pub cull_tiles_late: LazyCompute,
    pub prepare_late_groups: LazyCompute,
    pub cut_groups_late: LazyCompute,
    pub prepare_late: LazyCompute,
}

/// Bundled arguments for preparing one [`ClusterSlotBuffers`] DAG channel.
pub struct DagSlotPrepare<'a> {
    pub layouts: &'a CullLayouts,
    pub fallback_pyramid: &'a w::TextureView,
    pub pool: GpuClusterPoolRef<'a>,
    pub jobs: GpuDagJobsRef<'a>,
    pub cam: CullCamera,
    pub pyramid: Option<&'a DepthPyramid>,
    pub record_stats: bool,
}

pub fn create_dag_bgl(device: &w::Device) -> w::BindGroupLayout {
    let cs = w::ShaderStages::COMPUTE;
    // Strictly 8 storage buffers (`<= 8` WebGPU default limit) + 1 uniform + 1 sampled texture.
    device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
        label: Some("vela-lighting dag cull bgl"),
        entries: &[
            compute_uniform(0),
            ro_storage(1, cs),
            ro_storage(2, cs),
            ro_storage(3, cs),
            ro_storage(4, cs),
            rw_storage(5),
            rw_storage(6),
            rw_storage(7),
            rw_storage(8),
            w::BindGroupLayoutEntry {
                binding: 9,
                visibility: cs,
                ty: w::BindingType::Texture {
                    sample_type: w::TextureSampleType::Float { filterable: false },
                    view_dimension: w::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
        ],
    })
}

impl DagCullPipelines {
    pub fn new(
        device: &w::Device,
        dag_bgl: &w::BindGroupLayout,
        prepare_bgl: &w::BindGroupLayout,
    ) -> Self {
        // SAFETY: Build-time Naga-validated GLSL shader matching crate::contracts::dag_cull_contract().
        let module = unsafe {
            crate::gpu_layouts::create_trusted_shader_module(
                device,
                Some("vela-lighting dag_cull"),
                DAG_CULL_SHADER,
            )
        };
        let pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting dag cull pl"),
            bind_group_layouts: &[Some(dag_bgl)],
            immediate_size: 0,
        });
        let prepare_pl = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela-lighting dag prepare pl"),
            bind_group_layouts: &[Some(prepare_bgl)],
            immediate_size: 0,
        });
        Self {
            reset_dag: lazy_compute(device, "reset_dag_cull", &pl, &module, "reset_dag_cull"),
            cull_tiles: lazy_compute(device, "cull_dag_tiles", &pl, &module, "cull_dag_tiles"),
            prepare_groups: lazy_compute(
                device,
                "prepare_dag_groups",
                &prepare_pl,
                &module,
                "prepare_dag_groups",
            ),
            cut_groups: lazy_compute(
                device,
                "cut_and_cull_dag_groups",
                &pl,
                &module,
                "cut_and_cull_dag_groups",
            ),
            prepare_early: lazy_compute(
                device,
                "prepare_dag_early_compact",
                &prepare_pl,
                &module,
                "prepare_dag_early_compact",
            ),
            cull_late: lazy_compute(device, "cull_dag_late", &pl, &module, "cull_dag_late"),
            cull_tiles_late: lazy_compute(
                device,
                "cull_dag_tiles_late",
                &pl,
                &module,
                "cull_dag_tiles_late",
            ),
            prepare_late_groups: lazy_compute(
                device,
                "prepare_dag_late_groups",
                &prepare_pl,
                &module,
                "prepare_dag_late_groups",
            ),
            cut_groups_late: lazy_compute(
                device,
                "cut_and_cull_dag_groups_late",
                &pl,
                &module,
                "cut_and_cull_dag_groups_late",
            ),
            prepare_late: lazy_compute(
                device,
                "prepare_dag_late_compact",
                &prepare_pl,
                &module,
                "prepare_dag_late_compact",
            ),
        }
    }

    pub fn encode_tile_pass(
        &self,
        pass: &mut w::ComputePass<'_>,
        slot: &ClusterSlotBuffers,
        already_reset: bool,
    ) {
        let Some(bg) = &slot.dag_bg_early else {
            return;
        };
        if slot.active_dag_tiles == 0 {
            return;
        }
        pass.set_bind_group(0, bg, &[]);
        if !already_reset {
            pass.set_pipeline(&self.reset_dag);
            pass.dispatch_workgroups(1, 1, 1);
        }
        pass.set_pipeline(&self.cull_tiles);
        dispatch_threads(pass, slot.active_dag_tiles);
        pass.set_bind_group(0, &slot.prepare.dag[0], &[]);
        pass.set_pipeline(&self.prepare_groups);
        pass.dispatch_workgroups(1, 1, 1);
    }

    pub fn encode_group_pass(&self, pass: &mut w::ComputePass<'_>, slot: &ClusterSlotBuffers) {
        let Some(bg) = &slot.dag_bg_early else {
            return;
        };
        if slot.active_dag_tiles == 0 {
            return;
        }
        pass.set_bind_group(0, bg, &[]);
        pass.set_pipeline(&self.cut_groups);
        pass.dispatch_workgroups_indirect(&slot.dispatch_buf, 112);
        pass.set_bind_group(0, &slot.prepare.dag[0], &[]);
        pass.set_pipeline(&self.prepare_early);
        pass.dispatch_workgroups(1, 1, 1);
    }

    pub fn encode_late_pass(&self, pass: &mut w::ComputePass<'_>, slot: &ClusterSlotBuffers) {
        let Some(bg) = &slot.dag_bg_late else {
            return;
        };
        if slot.active_dag_tiles == 0 || !slot.has_late {
            return;
        }
        pass.set_bind_group(0, bg, &[]);
        pass.set_pipeline(&self.cull_late);
        pass.dispatch_workgroups_indirect(&slot.dispatch_buf, 128);
        pass.set_pipeline(&self.cull_tiles_late);
        pass.dispatch_workgroups_indirect(&slot.dispatch_buf, 160);
        pass.set_bind_group(0, &slot.prepare.dag[1], &[]);
        pass.set_pipeline(&self.prepare_late_groups);
        pass.dispatch_workgroups(1, 1, 1);
    }

    pub fn encode_late_group_pass(&self, pass: &mut w::ComputePass<'_>, slot: &ClusterSlotBuffers) {
        let Some(bg) = &slot.dag_bg_late else {
            return;
        };
        if slot.active_dag_tiles == 0 || !slot.has_late {
            return;
        }
        pass.set_bind_group(0, bg, &[]);
        pass.set_pipeline(&self.cut_groups_late);
        pass.dispatch_workgroups_indirect(&slot.dispatch_buf, 176);
        pass.set_bind_group(0, &slot.prepare.dag[1], &[]);
        pass.set_pipeline(&self.prepare_late);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

/// Prepare GPU buffers, uniforms, and cached bind groups for one DAG culling slot.
pub fn prepare_dag_slot(
    slot: &mut ClusterSlotBuffers,
    device: &w::Device,
    queue: &w::Queue,
    cfg: DagSlotPrepare<'_>,
) {
    let DagSlotPrepare {
        layouts,
        fallback_pyramid,
        pool,
        jobs,
        cam,
        pyramid,
        record_stats,
    } = cfg;
    slot.active_dag_tiles = jobs.total_tiles;
    slot.active_dag_jobs = (jobs.jobs.len() / 2) as u32;
    if jobs.total_tiles == 0 || jobs.jobs.is_empty() {
        return;
    }

    let need_vis = slot.active_clusters.saturating_add(jobs.max_cut_clusters);
    let need_tris = slot.active_flat_tris.saturating_add(jobs.max_cut_tris);
    slot.ensure_capacity(device, 0, need_vis, need_tris);
    slot.ensure_dag_capacity(
        device,
        jobs.jobs.len() as u32,
        jobs.total_groups,
        jobs.max_cut_clusters,
        jobs.total_tiles,
    );
    let job_words: &[u64] = bytemuck::cast_slice(jobs.jobs);
    let mut digest = 0xCBF2_9CE4_8422_2325_u64 ^ (job_words.len() as u64);
    for &word in job_words {
        digest = (digest ^ word).wrapping_mul(0x0100_0000_01B3);
    }
    let word_len = job_words.len() as u32;
    if digest != slot.dag_jobs_digest || word_len != slot.dag_jobs_uploaded_words {
        queue.write_buffer(&slot.dag_jobs_buf, 0, bytemuck::cast_slice(jobs.jobs));
        slot.dag_jobs_digest = digest;
        slot.dag_jobs_uploaded_words = word_len;
    }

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
    let camera_band = u32::from(slot.has_late) << 4;
    let early_flags = (u32::from(test_hiz) << 1)
        | (u32::from(record_stats) << 2)
        | (u32::from(prev_valid) << 3)
        | camera_band;
    let stream_info = [
        if pool.frame_stamp == 0 {
            0
        } else {
            (pool.group_residency.size() / 8) as u32
        },
        slot.dag_cand_cap,
        slot.dag_reject_cap,
        slot.dag_cand_cap,
    ];
    let tile_reject_info = [
        slot.dag_cand_cap + slot.dag_reject_cap,
        slot.dag_tile_reject_cap,
        jobs.lod_fade.to_bits(),
        pool.frame_counter,
    ];

    let early_params = DagCullParams {
        clip: cam.clip.to_cols_array_2d(),
        hiz_clip: prev_clip.to_cols_array_2d(),
        hiz_view: prev_view.to_cols_array_2d(),
        planes,
        eye_lod,
        hiz_proj_info: prev_proj,
        hiz_near_ortho: [
            prev_no[0],
            prev_no[1],
            cam.near,
            if cam.is_ortho { 1.0 } else { 0.0 },
        ],
        hiz_size,
        state: [
            jobs.total_tiles,
            slot.active_dag_jobs,
            early_flags,
            slot.vis_cap,
        ],
        stream_info,
        tile_reject_info,
    };
    queue.write_buffer(&slot.dag_params_early, 0, bytemuck::bytes_of(&early_params));

    // Also keep compact uniforms current even when flat `active_clusters == 0`.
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
            1u32 | (u32::from(test_hiz) << 1) | (u32::from(record_stats) << 2) | 8u32 | camera_band;
        let late_params = DagCullParams {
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
            hiz_near_ortho: [
                cam.near,
                if cam.is_ortho { 1.0 } else { 0.0 },
                cam.near,
                if cam.is_ortho { 1.0 } else { 0.0 },
            ],
            hiz_size,
            state: [
                jobs.total_tiles,
                slot.active_dag_jobs,
                late_flags,
                slot.vis_cap,
            ],
            stream_info,
            tile_reject_info,
        };
        queue.write_buffer(&slot.dag_params_late, 0, bytemuck::bytes_of(&late_params));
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
    let dag_key = (
        pool.pool_generation,
        pool.instances_generation,
        pyr_gen,
        slot.self_gen,
    );
    if slot.cached_dag_key != dag_key || slot.dag_bg_early.is_none() {
        let owned_view = pyramid
            .and_then(|p| p.texture.as_ref())
            .map(|t| t.create_view(&Default::default()));
        let pyr_view = owned_view.as_ref().unwrap_or(fallback_pyramid);
        let make_dag_bg = |params_buf: &w::Buffer, vis_buf: &w::Buffer| {
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela-lighting dag cull bg"),
                layout: &layouts.dag_bgl,
                entries: &[
                    buf_entry(0, params_buf),
                    buf_entry(1, pool.instances),
                    buf_entry(2, pool.dag_hierarchy),
                    buf_entry(3, pool.cluster_meta),
                    buf_entry(4, &slot.dag_jobs_buf),
                    buf_entry(5, pool.group_residency),
                    buf_entry(6, vis_buf),
                    buf_entry(7, &slot.dag_queues_buf),
                    buf_entry(8, &slot.ctrl_buf),
                    w::BindGroupEntry {
                        binding: 9,
                        resource: w::BindingResource::TextureView(pyr_view),
                    },
                ],
            })
        };
        slot.dag_bg_early = Some(make_dag_bg(&slot.dag_params_early, &slot.vis_early));
        if slot.has_late {
            slot.dag_bg_late = Some(make_dag_bg(&slot.dag_params_late, &slot.vis_late));
        }
        slot.cached_dag_key = dag_key;
    }

    // Ensure compact & virtual draw bind groups exist when only DAG clusters are active.
    let compact_key = (
        pool.pool_generation,
        pool.instances_generation,
        slot.self_gen,
    );
    if slot.cached_compact_key != compact_key || slot.compact_bg_early.is_none() {
        let make_compact = |params_buf: &w::Buffer, vis_buf: &w::Buffer, idx_buf: &w::Buffer| {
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

impl GpuClusterCuller {
    pub fn begin_frame_stats(
        &mut self,
        encoder: &mut w::CommandEncoder,
        ran_clusters: bool,
        ran_dag: bool,
        ran_whole: bool,
    ) {
        self.frame_ran_clusters = ran_clusters;
        self.frame_ran_dag = ran_dag;
        self.frame_ran_whole = ran_whole;
        if ran_clusters {
            encoder.clear_buffer(&self.stats_buf, 0, None);
        }
    }

    pub fn finish_stats(&mut self, encoder: &mut w::CommandEncoder) {
        let ran_c = std::mem::replace(&mut self.frame_ran_clusters, false);
        let ran_d = std::mem::replace(&mut self.frame_ran_dag, false);
        let ran_w = std::mem::replace(&mut self.frame_ran_whole, false);
        let ran_any = ran_c || ran_d || ran_w;
        self.last_encoded_any = ran_any;
        if !ran_d && !self.camera_may_overflow() {
            self.lost.camera = 0;
        }
        if !ran_any {
            if !self.stats_pending {
                self.latest_stats = OcclusionStats::default();
            }
            if !self.has_unread_losses() {
                return;
            }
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
        if ran_d {
            encoder.copy_buffer_to_buffer(
                &self.main_clusters.ctrl_buf,
                DAG_STATS_OFFSET,
                &self.stats_staging,
                CLUSTER_STATS_BYTES + INST_CTRL_BYTES,
                CLUSTER_STATS_BYTES,
            );
        }
        self.copy_losses(encoder, ran_d);
        let tx = self.stats_tx.clone();
        encoder.map_buffer_on_submit(&self.stats_staging, w::MapMode::Read, .., move |r| {
            let _ = tx.try_send(r.is_ok());
        });
        self.inflight_clusters = ran_c;
        self.inflight_dag = ran_d;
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
                    let dag = (CLUSTER_STATS_BYTES + INST_CTRL_BYTES) as usize;
                    #[cfg(feature = "gpu-driven")]
                    {
                        self.live_draws = if self.inflight_whole {
                            bytemuck::pod_read_unaligned(&bytes[dag - 8..dag])
                        } else {
                            [0; 2]
                        };
                    }
                    let [de, dl, dc, _] = if self.inflight_dag {
                        bytemuck::pod_read_unaligned::<[u32; 4]>(&bytes[dag..dag + 16])
                    } else {
                        [0; 4]
                    };
                    Self::read_losses(&mut self.lost, &bytes);
                    let early_drawn = ce.saturating_add(de).saturating_add(we);
                    let late_drawn = cl.saturating_add(dl).saturating_add(wl);
                    let candidates = cc.saturating_add(dc).saturating_add(wc);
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
            #[cfg(feature = "gpu-driven")]
            {
                self.live_draws = [0; 2];
            }
            self.latest_stats = OcclusionStats::default();
        }
        self.latest_stats
    }
}
