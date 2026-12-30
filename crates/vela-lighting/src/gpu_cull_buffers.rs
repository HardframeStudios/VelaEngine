//! Data layouts, reusable GPU buffers, and virtual-pulling render pipeline builders
//! for [`crate::gpu_cull::GpuClusterCuller`].

use crate::{gpu_coverage::Coverage, gpu_pyramid::DepthPyramid, gpu_targets::DEPTH_FORMAT};
use glam::Mat4;
use wgpu as w;

use super::prepare::{
    CLUSTER_PREPARE, DAG_PREPARE, INST_PREPARE, PrepareBuffers, PrepareGroups, PrepareLayouts,
    dispatch_buffer, prepare_group,
};

pub const CTRL_BYTES: u64 = 64 * 4;
pub const INST_CTRL_BYTES: u64 = if cfg!(feature = "gpu-driven") { 44 } else { 32 };
pub const DRAW_BYTES: u64 = if cfg!(feature = "gpu-driven") { 40 } else { 20 };
pub const CLUSTER_STATS_BYTES: u64 = 4 * 4;
pub const DAG_STATS_OFFSET: u64 = 36 * 4;
pub const TOTAL_STATS_BYTES: u64 = CLUSTER_STATS_BYTES + INST_CTRL_BYTES + CLUSTER_STATS_BYTES;

/// Uniform payload matching `DagCullParams` in `dag_cull.glsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DagCullParams {
    pub clip: [[f32; 4]; 4],
    pub hiz_clip: [[f32; 4]; 4],
    pub hiz_view: [[f32; 4]; 4],
    pub planes: [[f32; 4]; 6],
    pub eye_lod: [f32; 4],
    pub hiz_proj_info: [f32; 4],
    pub hiz_near_ortho: [f32; 4],
    pub hiz_size: [f32; 4],
    pub state: [u32; 4],
    pub stream_info: [u32; 4],
    pub tile_reject_info: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ClusterCullParams {
    pub clip: [[f32; 4]; 4],
    pub hiz_clip: [[f32; 4]; 4],
    pub hiz_view: [[f32; 4]; 4],
    pub planes: [[f32; 4]; 6],
    pub eye_lod: [f32; 4],
    pub hiz_proj_info: [f32; 4],
    pub hiz_near_ortho: [f32; 4],
    pub hiz_size: [f32; 4],
    pub state: [u32; 4],
}

/// Uniform payload matching `CompactParams` in `cluster_compact.glsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CompactParams {
    pub clip: [[f32; 4]; 4],
    pub viewport: [f32; 4],
    pub limits: [u32; 4],
}

/// Uniform payload matching `InstCullParams` in `instance_cull.glsl`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstCullParams {
    pub hiz_clip: [[f32; 4]; 4],
    pub hiz_size: [f32; 4],
    pub state: [u32; 4],
    /// Always the current view, even when testing last frame's depth.
    pub planes: [[f32; 4]; 6],
}

/// Whole-mesh batch descriptor matching `GpuWholeBatch` in `instance_cull.glsl` (`64 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuWholeBatch {
    /// `[first_index, index_count, base_vertex, first_instance]`
    pub draw_base: [u32; 4],
    /// `[instance_count, prefix_end, material_id, cutout]`: 0 or, for a batch that may discard,
    /// one more than the number of solid batches, which come first.
    pub count_prefix: [u32; 4],
    pub local_center: [f32; 4],
    pub local_half: [f32; 4],
}

const _: () = assert!(size_of::<GpuWholeBatch>() == 64);

/// Borrowed GPU pool buffers required by GPU cluster/DAG culling and virtual vertex pulling.
#[derive(Clone, Copy)]
pub struct GpuClusterPoolRef<'a> {
    pub vertices: &'a w::Buffer,
    pub cluster_meta: &'a w::Buffer,
    pub cluster_verts: &'a w::Buffer,
    pub cluster_tris: &'a w::Buffer,
    pub dag_hierarchy: &'a w::Buffer,
    /// Two equal planes of u32s: persistent cluster addresses then transient demand.
    pub group_residency: &'a w::Buffer,
    pub pool_generation: u64,
    pub instances: &'a w::Buffer,
    pub instances_generation: u64,
    /// Set to zero for eager geometry to skip demand feedback.
    pub frame_stamp: u32,
    /// Full rolling frame clock for admission fades.
    pub frame_counter: u32,
}

/// Per-view Stage 3/4 DAG jobs uploaded to [`crate::gpu_cull::dag::prepare_dag_slot`].
#[derive(Clone, Copy)]
pub struct GpuDagJobsRef<'a> {
    /// 2 `vec4u` entries per virtualized instance job.
    pub jobs: &'a [[u32; 4]],
    pub total_tiles: u32,
    pub total_groups: u32,
    pub max_cut_clusters: u32,
    pub max_cut_tris: u32,
    pub lod_fade: f32,
}

/// Per-view clustered instance jobs uploaded to the GPU culler.
#[derive(Clone, Copy)]
pub struct GpuClusterJobsRef<'a> {
    pub jobs: &'a [[u32; 4]],
    pub total_clusters: u32,
    pub total_tris: u32,
}

/// Per-view whole-mesh batches for whole-instance batched GPU Hi-Z occlusion.
#[derive(Clone, Copy)]
pub struct GpuWholeStreamRef<'a> {
    pub batches: &'a [GpuWholeBatch],
    pub rows: &'a w::Buffer,
    pub rows_generation: u64,
    pub total_instances: u32,
    /// How many batches from the first on cover all of their pixels.
    pub solid_batches: u32,
}

/// Camera matrices needed for exact 1-RCP Mara-McGuire Hi-Z projection, frustum culling, and DAG LOD.
#[derive(Clone, Copy, Debug)]
pub struct CullCamera {
    pub clip: Mat4,
    pub view: Mat4,
    pub proj: Mat4,
    pub eye: glam::Vec3,
    pub scissor: Option<[u32; 4]>,
    pub lod_scale: f32,
    pub near: f32,
    pub is_ortho: bool,
    pub size: [u32; 2],
}

impl CullCamera {
    /// `clip` for triangle compaction, which tells front from back by the winding in clip
    /// space. A mirrored view turns it over for every instance, so its X is mirrored back.
    pub fn compact_clip(&self) -> [[f32; 4]; 4] {
        let view = glam::Mat3::from_mat4(self.view).determinant();
        let x = (view * self.proj.x_axis.x * self.proj.y_axis.y).signum();
        self.clip
            .to_cols_array_2d()
            .map(|[a, b, c, d]| [a * x, b, c, d])
    }
    /// Restrict flat and DAG cluster rejection, not the projection used by
    /// triangle compaction: subpixel tests must use the original texel grid.
    pub fn planes(&self) -> [[f32; 4]; 6] {
        let Some([l, t, r, b]) = self.scissor else {
            return frustum_planes(self.clip);
        };
        let sx = 2. / self.size[0].max(1) as f32;
        let sy = 2. / self.size[1].max(1) as f32;
        let [x, y, z, w] = self
            .clip
            .transpose()
            .to_cols_array_2d()
            .map(glam::Vec4::from);
        [
            x + w * (1. - l as f32 * sx),
            w * (r as f32 * sx - 1.) - x,
            y + w * (b as f32 * sy - 1.),
            w * (1. - t as f32 * sy) - y,
            z,
            w - z,
        ]
        .map(|p| p.to_array())
    }
}

/// Extract the six inward frustum planes from a Reverse-Z `clip` matrix (`0 <= z <= w`).
pub fn frustum_planes(clip: Mat4) -> [[f32; 4]; 6] {
    let t = clip.transpose().to_cols_array_2d();
    let (x, y, z, w) = (
        glam::Vec4::from(t[0]),
        glam::Vec4::from(t[1]),
        glam::Vec4::from(t[2]),
        glam::Vec4::from(t[3]),
    );
    [
        (w + x).to_array(),
        (w - x).to_array(),
        (w + y).to_array(),
        (w - y).to_array(),
        z.to_array(),
        (w - z).to_array(),
    ]
}

/// Bind group layouts shared across [`crate::gpu_cull::GpuClusterCuller`] pipelines.
pub struct CullLayouts {
    pub prepare: PrepareLayouts,
    pub cull_bgl: w::BindGroupLayout,
    pub dag_bgl: w::BindGroupLayout,
    pub compact_bgl: w::BindGroupLayout,
    pub inst_bgl: w::BindGroupLayout,
    pub virtual_bgl: w::BindGroupLayout,
}

/// Layouts needed to construct [`crate::gpu_cull::GpuClusterCuller`]'s virtual render pipelines.
pub struct VirtualPipelineLayouts<'a> {
    pub surface_format: w::TextureFormat,
    pub lit_bgl: &'a w::BindGroupLayout,
    pub lit_mod: &'a w::ShaderModule,
    pub instances_bgl: &'a w::BindGroupLayout,
    pub map_wraps: &'a crate::gpu_map_wraps::MapWraps,
    #[cfg(feature = "hdr")]
    pub prepass_bgl: &'a w::BindGroupLayout,
    #[cfg(feature = "hdr")]
    pub prepass_mod: &'a w::ShaderModule,
    #[cfg(feature = "csm")]
    pub shadow_bgl: &'a w::BindGroupLayout,
    #[cfg(feature = "csm")]
    pub shadow_mod: &'a w::ShaderModule,
}

/// Bundled arguments for preparing one [`ClusterSlotBuffers`] channel.
pub struct ClusterSlotPrepare<'a> {
    pub layouts: &'a CullLayouts,
    pub stats_buf: &'a w::Buffer,
    pub fallback_pyramid: &'a w::TextureView,
    pub pool: GpuClusterPoolRef<'a>,
    pub jobs: GpuClusterJobsRef<'a>,
    pub cam: CullCamera,
    pub pyramid: Option<&'a DepthPyramid>,
    pub record_stats: bool,
    /// Split needs the jobs marked, see [`crate::gpu_coverage`].
    pub coverage: Coverage,
}

/// Reusable GPU buffers and cached bind groups for one cluster culling channel.
pub struct ClusterSlotBuffers {
    pub jobs_buf: w::Buffer,
    pub jobs_cap: u32,
    pub vis_early: w::Buffer,
    pub vis_late: w::Buffer,
    pub vis_cap: u32,
    pub reject_buf: w::Buffer,
    pub reject_cap: u32,
    pub indices_early: w::Buffer,
    pub indices_late: w::Buffer,
    pub indices_cap: u32,
    pub ctrl_buf: w::Buffer,
    /// Indirect arguments in the layout of `ctrl_buf` for `dispatch_workgroups_indirect`,
    /// written by the `prepare_*` entries through `prepare`
    /// (WebGPU forbids binding one buffer as `STORAGE_READ_WRITE` and `INDIRECT` in the same dispatch).
    pub dispatch_buf: w::Buffer,
    pub prepare: PrepareGroups,
    pub cull_params_early: w::Buffer,
    pub cull_params_late: w::Buffer,
    pub compact_params_early: w::Buffer,
    pub compact_params_late: w::Buffer,
    pub dag_jobs_buf: w::Buffer,
    pub dag_jobs_cap: u32,
    pub dag_queues_buf: w::Buffer,
    pub dag_cand_cap: u32,
    pub dag_reject_cap: u32,
    pub dag_tile_reject_cap: u32,
    pub dag_params_early: w::Buffer,
    pub dag_params_late: w::Buffer,
    pub self_gen: u64,
    pub cached_cull_key: (u64, u64, u64, u64),
    pub cached_dag_key: (u64, u64, u64, u64),
    pub cached_compact_key: (u64, u64, u64),
    pub cull_bg_early: Option<w::BindGroup>,
    pub cull_bg_late: Option<w::BindGroup>,
    pub dag_bg_early: Option<w::BindGroup>,
    pub dag_bg_late: Option<w::BindGroup>,
    pub compact_bg_early: Option<w::BindGroup>,
    pub compact_bg_late: Option<w::BindGroup>,
    pub virtual_bg_early: Option<w::BindGroup>,
    pub virtual_bg_late: Option<w::BindGroup>,
    pub active_clusters: u32,
    pub active_flat_tris: u32,
    pub coverage: Coverage,
    /// How the slot was last prepared.
    pub view: Option<super::SlotView>,
    pub active_dag_tiles: u32,
    pub active_dag_jobs: u32,
    pub dag_jobs_digest: u64,
    pub dag_jobs_uploaded_words: u32,
    pub has_late: bool,
}

impl ClusterSlotBuffers {
    pub fn new(device: &w::Device, with_late: bool, layouts: &PrepareLayouts) -> Self {
        let storage = |label, bytes: u64, extra: w::BufferUsages| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some(label),
                size: bytes.max(16),
                usage: w::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };
        let uniform = |label, size| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some(label),
                size,
                usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let init_vis = 64u32;
        let init_idx = 4096u32;
        let ctrl_buf = storage(
            "vela cull ctrl",
            CTRL_BYTES,
            w::BufferUsages::INDIRECT | w::BufferUsages::COPY_SRC | w::BufferUsages::COPY_DST,
        );
        let dispatch_buf = dispatch_buffer(device, "vela cull dispatch", CTRL_BYTES);
        let cull_params_early =
            uniform("vela cull params e", size_of::<ClusterCullParams>() as u64);
        let cull_params_late = uniform("vela cull params l", size_of::<ClusterCullParams>() as u64);
        let dag_params_early = uniform("vela dag params e", size_of::<DagCullParams>() as u64);
        let dag_params_late = uniform("vela dag params l", size_of::<DagCullParams>() as u64);
        let group = |layout, at, params| {
            prepare_group(
                device,
                layout,
                at,
                PrepareBuffers {
                    params,
                    ctrl: &ctrl_buf,
                    dispatch: &dispatch_buf,
                },
            )
        };
        let prepare = PrepareGroups {
            flat: [&cull_params_early, &cull_params_late]
                .map(|params| group(&layouts.cluster, CLUSTER_PREPARE, params)),
            dag: [&dag_params_early, &dag_params_late]
                .map(|params| group(&layouts.dag, DAG_PREPARE, params)),
        };
        Self {
            jobs_buf: storage("vela cull jobs", 16 * 16, w::BufferUsages::COPY_DST),
            jobs_cap: 16,
            vis_early: storage(
                "vela vis early",
                u64::from(init_vis) * 16,
                w::BufferUsages::empty(),
            ),
            vis_late: storage(
                "vela vis late",
                if with_late {
                    u64::from(init_vis) * 16
                } else {
                    16
                },
                w::BufferUsages::empty(),
            ),
            vis_cap: init_vis,
            reject_buf: storage(
                "vela reject clusters",
                if with_late {
                    u64::from(init_vis) * 4
                } else {
                    16
                },
                w::BufferUsages::empty(),
            ),
            reject_cap: init_vis,
            indices_early: storage(
                "vela compacted idx early",
                u64::from(init_idx) * 4,
                w::BufferUsages::INDEX,
            ),
            indices_late: storage(
                "vela compacted idx late",
                if with_late {
                    u64::from(init_idx) * 4
                } else {
                    16
                },
                w::BufferUsages::INDEX,
            ),
            indices_cap: init_idx,
            ctrl_buf,
            dispatch_buf,
            prepare,
            cull_params_early,
            cull_params_late,
            compact_params_early: uniform(
                "vela compact params e",
                size_of::<CompactParams>() as u64,
            ),
            compact_params_late: uniform(
                "vela compact params l",
                size_of::<CompactParams>() as u64,
            ),
            dag_jobs_buf: storage("vela dag jobs", 32 * 16, w::BufferUsages::COPY_DST),
            dag_jobs_cap: 32,
            dag_queues_buf: storage("vela dag queues", 320 * 8, w::BufferUsages::empty()),
            dag_cand_cap: 128,
            dag_reject_cap: 128,
            dag_tile_reject_cap: 64,
            dag_params_early,
            dag_params_late,
            self_gen: 1,
            cached_cull_key: (u64::MAX, u64::MAX, u64::MAX, u64::MAX),
            cached_dag_key: (u64::MAX, u64::MAX, u64::MAX, u64::MAX),
            cached_compact_key: (u64::MAX, u64::MAX, u64::MAX),
            cull_bg_early: None,
            cull_bg_late: None,
            dag_bg_early: None,
            dag_bg_late: None,
            compact_bg_early: None,
            compact_bg_late: None,
            virtual_bg_early: None,
            virtual_bg_late: None,
            active_clusters: 0,
            active_flat_tris: 0,
            coverage: Coverage::Cutout,
            active_dag_tiles: 0,
            active_dag_jobs: 0,
            dag_jobs_digest: 0,
            dag_jobs_uploaded_words: u32::MAX,
            has_late: with_late,
            view: None,
        }
    }

    #[inline]
    pub fn has_any(&self) -> bool {
        self.active_clusters > 0 || self.active_dag_tiles > 0
    }

    /// The flag that has the compaction keep clusters that may discard apart.
    pub fn split(&self) -> u32 {
        u32::from(self.coverage == Coverage::Split)
    }

    pub fn ensure_dag_capacity(
        &mut self,
        device: &w::Device,
        job_vec4s: u32,
        cand_groups: u32,
        reject_clusters: u32,
        reject_tiles: u32,
    ) {
        let limits = device.limits();
        let max_bytes = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let mut grew = false;
        if job_vec4s > self.dag_jobs_cap {
            self.dag_jobs_cap = job_vec4s
                .checked_next_power_of_two()
                .unwrap_or(job_vec4s)
                .max(32);
            self.dag_jobs_buf = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela dag jobs"),
                size: (u64::from(self.dag_jobs_cap) * 16).min(max_bytes),
                usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.dag_jobs_uploaded_words = u32::MAX;
            grew = true;
        }
        let max_q_entries = (max_bytes / 8) as u32;
        let max_third = (max_q_entries / 3).max(64);
        let need_cand = cand_groups.max(128).min(max_third);
        let need_rej = if self.has_late {
            reject_clusters.max(128).min(max_third)
        } else {
            64
        };
        let need_tile_rej = if self.has_late {
            reject_tiles.max(64).min(max_third)
        } else {
            64
        };
        if need_cand > self.dag_cand_cap
            || need_rej > self.dag_reject_cap
            || need_tile_rej > self.dag_tile_reject_cap
        {
            self.dag_cand_cap = need_cand
                .max(self.dag_cand_cap)
                .checked_next_power_of_two()
                .unwrap_or(max_third)
                .min(max_third);
            self.dag_reject_cap = need_rej
                .max(self.dag_reject_cap)
                .checked_next_power_of_two()
                .unwrap_or(max_third)
                .min(max_third);
            self.dag_tile_reject_cap = need_tile_rej
                .max(self.dag_tile_reject_cap)
                .checked_next_power_of_two()
                .unwrap_or(max_third)
                .min(max_third);
            let total_entries = u64::from(self.dag_cand_cap)
                + u64::from(self.dag_reject_cap)
                + u64::from(self.dag_tile_reject_cap);
            self.dag_queues_buf = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela dag queues"),
                size: (total_entries * 8).min(max_bytes),
                usage: w::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            grew = true;
        }
        if grew {
            self.self_gen = self.self_gen.wrapping_add(1);
        }
    }

    pub fn ensure_capacity(
        &mut self,
        device: &w::Device,
        jobs: u32,
        clusters: u32,
        total_tris: u32,
    ) {
        let limits = device.limits();
        let max_bytes = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let mut grew = false;
        if jobs > self.jobs_cap {
            self.jobs_cap = jobs.checked_next_power_of_two().unwrap_or(jobs).max(16);
            self.jobs_buf = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela cull jobs"),
                size: (u64::from(self.jobs_cap) * 16).min(max_bytes),
                usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            grew = true;
        }
        let max_vis_fit = ((max_bytes / 16) as u32).min((1u32 << 23) - 1);
        let need_vis = clusters.min(max_vis_fit).max(64);
        if need_vis > self.vis_cap {
            self.vis_cap = need_vis
                .checked_next_power_of_two()
                .unwrap_or(max_vis_fit)
                .min(max_vis_fit);
            self.vis_early = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela vis early"),
                size: u64::from(self.vis_cap) * 16,
                usage: w::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            if self.has_late {
                self.vis_late = device.create_buffer(&w::BufferDescriptor {
                    label: Some("vela vis late"),
                    size: u64::from(self.vis_cap) * 16,
                    usage: w::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                self.reject_cap = self.vis_cap;
                self.reject_buf = device.create_buffer(&w::BufferDescriptor {
                    label: Some("vela reject clusters"),
                    size: u64::from(self.reject_cap) * 4,
                    usage: w::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
            }
            grew = true;
        }
        let max_idx_fit = ((max_bytes / 4) as u32 / 3) * 3;
        let need_idx = (u64::from(total_tris) * 3).min(u64::from(max_idx_fit)) as u32;
        let need_idx = need_idx.max(4096).min(max_idx_fit);
        if need_idx > self.indices_cap {
            // Shadow views have no late phase. Round large transient draws
            // to 1/8-power-of-two steps rather than reserving up to 2x.
            let upper = need_idx.checked_next_power_of_two().unwrap_or(max_idx_fit);
            self.indices_cap = if !self.has_late && upper >= 65_536 {
                let step = upper / 8;
                need_idx.div_ceil(step).saturating_mul(step)
            } else {
                upper
            }
            .min(max_idx_fit);
            self.indices_early = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela compacted idx early"),
                size: u64::from(self.indices_cap) * 4,
                usage: w::BufferUsages::STORAGE | w::BufferUsages::INDEX,
                mapped_at_creation: false,
            });
            if self.has_late {
                self.indices_late = device.create_buffer(&w::BufferDescriptor {
                    label: Some("vela compacted idx late"),
                    size: u64::from(self.indices_cap) * 4,
                    usage: w::BufferUsages::STORAGE | w::BufferUsages::INDEX,
                    mapped_at_creation: false,
                });
            }
            grew = true;
        }
        if grew {
            self.self_gen = self.self_gen.wrapping_add(1);
        }
    }

    /// Release oversized (> 256 KiB) transient cluster/index/queue buffers on idle shadow slots.
    pub fn shrink_to_idle(&mut self, device: &w::Device) {
        let mut shrank = false;
        if u64::from(self.indices_cap) * 4 > 256 * 1024 {
            let init_idx = 4096u32;
            self.indices_cap = init_idx;
            self.indices_early = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela compacted idx early"),
                size: u64::from(init_idx) * 4,
                usage: w::BufferUsages::STORAGE | w::BufferUsages::INDEX,
                mapped_at_creation: false,
            });
            if self.has_late {
                self.indices_late = device.create_buffer(&w::BufferDescriptor {
                    label: Some("vela compacted idx late"),
                    size: u64::from(init_idx) * 4,
                    usage: w::BufferUsages::STORAGE | w::BufferUsages::INDEX,
                    mapped_at_creation: false,
                });
            }
            shrank = true;
        }
        if u64::from(self.vis_cap) * 16 > 256 * 1024 {
            let init_vis = 64u32;
            self.vis_cap = init_vis;
            self.vis_early = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela vis early"),
                size: u64::from(init_vis) * 16,
                usage: w::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            if self.has_late {
                self.vis_late = device.create_buffer(&w::BufferDescriptor {
                    label: Some("vela vis late"),
                    size: u64::from(init_vis) * 16,
                    usage: w::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
                self.reject_cap = init_vis;
                self.reject_buf = device.create_buffer(&w::BufferDescriptor {
                    label: Some("vela reject clusters"),
                    size: u64::from(init_vis) * 4,
                    usage: w::BufferUsages::STORAGE,
                    mapped_at_creation: false,
                });
            }
            shrank = true;
        }
        if (u64::from(self.dag_cand_cap)
            + u64::from(self.dag_reject_cap)
            + u64::from(self.dag_tile_reject_cap))
            * 8
            > 256 * 1024
        {
            self.dag_cand_cap = 128;
            self.dag_reject_cap = 128;
            self.dag_tile_reject_cap = 64;
            self.dag_queues_buf = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela dag queues"),
                size: 320 * 8,
                usage: w::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            shrank = true;
        }
        if shrank {
            self.self_gen = self.self_gen.wrapping_add(1);
            self.cull_bg_early = None;
            self.cull_bg_late = None;
            self.dag_bg_early = None;
            self.dag_bg_late = None;
            self.compact_bg_early = None;
            self.compact_bg_late = None;
            self.virtual_bg_early = None;
            self.virtual_bg_late = None;
        }
    }
}

/// Reusable GPU buffers and cached bind groups for whole-instance batched occlusion.
pub struct WholeInstSlotBuffers {
    #[cfg(feature = "gpu-driven")]
    pub counted: bool,
    pub batches_buf: w::Buffer,
    pub batches_cap: u32,
    pub early_draws: w::Buffer,
    pub late_draws: w::Buffer,
    pub early_rows: w::Buffer,
    pub late_rows: w::Buffer,
    pub reject_insts: w::Buffer,
    pub rows_cap: u32,
    pub ctrl_buf: w::Buffer,
    /// Indirect arguments of the late cull for `dispatch_workgroups_indirect`,
    /// written by `prepare_inst_late` through `prepare_bg`.
    pub dispatch_buf: w::Buffer,
    pub prepare_bg: w::BindGroup,
    pub params_early: w::Buffer,
    pub params_late: w::Buffer,
    pub self_gen: u64,
    pub cached_key: (u64, u64, u64, u64),
    pub bg_early: Option<w::BindGroup>,
    pub bg_late: Option<w::BindGroup>,
    pub active_batches: u32,
    pub solid_batches: u32,
    pub active_instances: u32,
}

impl WholeInstSlotBuffers {
    /// The batches that cover all of their pixels, or those that may discard.
    pub fn part(&self, cutout: bool) -> std::ops::Range<u32> {
        if cutout {
            self.solid_batches..self.active_batches
        } else {
            0..self.solid_batches
        }
    }

    pub fn new(device: &w::Device, layouts: &PrepareLayouts) -> Self {
        let storage = |label, size: u64, extra: w::BufferUsages| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage: w::BufferUsages::STORAGE | extra,
                mapped_at_creation: false,
            })
        };
        let uniform = |label| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some(label),
                size: size_of::<InstCullParams>() as u64,
                usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let init_b = 32u32;
        let init_r = 256u32;
        let ctrl_buf = storage(
            "vela whole inst ctrl",
            INST_CTRL_BYTES,
            w::BufferUsages::INDIRECT | w::BufferUsages::COPY_SRC | w::BufferUsages::COPY_DST,
        );
        let dispatch_buf = dispatch_buffer(device, "vela whole inst dispatch", 16);
        let params_early = uniform("vela inst params e");
        let prepare_bg = prepare_group(
            device,
            &layouts.inst,
            INST_PREPARE,
            PrepareBuffers {
                params: &params_early,
                ctrl: &ctrl_buf,
                dispatch: &dispatch_buf,
            },
        );
        Self {
            batches_buf: storage(
                "vela whole batches",
                u64::from(init_b) * size_of::<GpuWholeBatch>() as u64,
                w::BufferUsages::COPY_DST,
            ),
            #[cfg(feature = "gpu-driven")]
            counted: crate::gpu_passes::counted_draws(device),
            batches_cap: init_b,
            early_draws: storage(
                "vela whole draws early",
                u64::from(init_b) * DRAW_BYTES,
                w::BufferUsages::INDIRECT,
            ),
            late_draws: storage(
                "vela whole draws late",
                u64::from(init_b) * DRAW_BYTES,
                w::BufferUsages::INDIRECT,
            ),
            early_rows: storage(
                "vela whole rows early",
                u64::from(init_r) * 4,
                w::BufferUsages::VERTEX,
            ),
            late_rows: storage(
                "vela whole rows late",
                u64::from(init_r) * 4,
                w::BufferUsages::VERTEX,
            ),
            reject_insts: storage(
                "vela reject insts",
                u64::from(init_r) * 8,
                w::BufferUsages::empty(),
            ),
            rows_cap: init_r,
            ctrl_buf,
            dispatch_buf,
            prepare_bg,
            params_early,
            params_late: uniform("vela inst params l"),
            self_gen: 1,
            cached_key: (u64::MAX, u64::MAX, u64::MAX, u64::MAX),
            bg_early: None,
            bg_late: None,
            active_batches: 0,
            solid_batches: 0,
            active_instances: 0,
        }
    }

    pub fn ensure_capacity(&mut self, device: &w::Device, batches: u32, rows_total: u32) {
        let mut grew = false;
        if batches > self.batches_cap {
            self.batches_cap = batches
                .checked_next_power_of_two()
                .unwrap_or(batches)
                .max(32);
            self.batches_buf = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela whole batches"),
                size: u64::from(self.batches_cap) * size_of::<GpuWholeBatch>() as u64,
                usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.early_draws = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela whole draws early"),
                size: u64::from(self.batches_cap) * DRAW_BYTES,
                usage: w::BufferUsages::STORAGE | w::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            });
            self.late_draws = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela whole draws late"),
                size: u64::from(self.batches_cap) * DRAW_BYTES,
                usage: w::BufferUsages::STORAGE | w::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            });
            grew = true;
        }
        if rows_total > self.rows_cap {
            self.rows_cap = rows_total
                .checked_next_power_of_two()
                .unwrap_or(rows_total)
                .max(256);
            self.early_rows = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela whole rows early"),
                size: u64::from(self.rows_cap) * 4,
                usage: w::BufferUsages::STORAGE | w::BufferUsages::VERTEX,
                mapped_at_creation: false,
            });
            self.late_rows = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela whole rows late"),
                size: u64::from(self.rows_cap) * 4,
                usage: w::BufferUsages::STORAGE | w::BufferUsages::VERTEX,
                mapped_at_creation: false,
            });
            self.reject_insts = device.create_buffer(&w::BufferDescriptor {
                label: Some("vela reject insts"),
                size: u64::from(self.rows_cap) * 8,
                usage: w::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            grew = true;
        }
        if grew {
            self.self_gen = self.self_gen.wrapping_add(1);
        }
    }
}

pub fn ro_storage(binding: u32, visibility: w::ShaderStages) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: w::BindingType::Buffer {
            ty: w::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub fn rw_storage(binding: u32) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility: w::ShaderStages::COMPUTE,
        ty: w::BindingType::Buffer {
            ty: w::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub fn compute_uniform(binding: u32) -> w::BindGroupLayoutEntry {
    w::BindGroupLayoutEntry {
        binding,
        visibility: w::ShaderStages::COMPUTE,
        ty: w::BindingType::Buffer {
            ty: w::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub fn buf_entry(binding: u32, buffer: &w::Buffer) -> w::BindGroupEntry<'_> {
    w::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

pub fn make_compute(
    device: &w::Device,
    label: &str,
    layout: &w::PipelineLayout,
    module: &w::ShaderModule,
    entry: &str,
) -> w::ComputePipeline {
    device.create_compute_pipeline(&w::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
        cache: vela_shader::pipeline_cache!(device),
    })
}

pub fn virtual_depth_state(write: bool, compare: w::CompareFunction) -> w::DepthStencilState {
    w::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(write),
        depth_compare: Some(compare),
        stencil: Default::default(),
        bias: Default::default(),
    }
}

pub fn create_lit_pipeline_virtual(
    device: &w::Device,
    layout: &w::PipelineLayout,
    shader: &w::ShaderModule,
    format: w::TextureFormat,
    depth_write: bool,
    depth_compare: w::CompareFunction,
    options: w::PipelineCompilationOptions<'static>,
) -> w::RenderPipeline {
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some("vela-lighting forward_lit virtual"),
        layout: Some(layout),
        vertex: w::VertexState {
            module: shader,
            entry_point: Some("vertex_virtual"),
            compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: Some(virtual_depth_state(depth_write, depth_compare)),
        multisample: Default::default(),
        fragment: Some(w::FragmentState {
            module: shader,
            entry_point: Some("fragment"),
            compilation_options: options,
            targets: &[Some(format.into())],
        }),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}

/// Clusters of a shadow pass; `masked` ones may have holes.
#[cfg(feature = "csm")]
pub fn create_shadow_pipeline_virtual(
    device: &w::Device,
    layout: &w::PipelineLayout,
    shader: &w::ShaderModule,
    masked: bool,
    options: w::PipelineCompilationOptions<'static>,
) -> w::RenderPipeline {
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some("vela-lighting shadow virtual"),
        layout: Some(layout),
        vertex: w::VertexState {
            module: shader,
            entry_point: Some("depth_virtual"),
            compilation_options: crate::gpu_layouts::FAST_PIPELINE_OPTIONS,
            buffers: &[],
        },
        primitive: Default::default(),
        depth_stencil: Some(virtual_depth_state(true, w::CompareFunction::Greater)),
        multisample: Default::default(),
        fragment: masked.then(|| crate::gpu_layouts::shadow_coverage(shader, options)),
        multiview_mask: None,
        cache: vela_shader::pipeline_cache!(device),
    })
}
