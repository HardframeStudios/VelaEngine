//! Indirect dispatch arguments of the GPU culling stages.
//!
//! A culling stage learns how many threads the next one needs only on the GPU.
//! WebGPU forbids a dispatch from reading its indirect arguments out of a
//! buffer the same dispatch binds for writing, so the single-thread
//! `prepare_*` entries write those arguments into a second buffer. They bind
//! it through a layout of their own, which keeps every other pipeline within
//! `max_storage_buffers_per_shader_stage` and lets all stages share one pass.

use wgpu as w;

use super::buffers::{buf_entry, compute_uniform, rw_storage};

/// Where one `prepare_*` family finds its buffers. The parameter block is
/// always binding 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrepareBindings {
    /// The control block the entry clamps.
    pub ctrl: u32,
    /// The dispatch arguments the entry writes.
    pub dispatch: u32,
}

/// `cluster_cull.glsl`.
pub const CLUSTER_PREPARE: PrepareBindings = PrepareBindings {
    ctrl: 6,
    dispatch: 9,
};
/// `dag_cull.glsl`.
pub const DAG_PREPARE: PrepareBindings = PrepareBindings {
    ctrl: 8,
    dispatch: 10,
};
/// `instance_cull.glsl`.
pub const INST_PREPARE: PrepareBindings = PrepareBindings {
    ctrl: 7,
    dispatch: 9,
};

/// The most workgroups that one dimension of a dispatch takes. Longer ones go in rows of this
/// many: keep in sync with `dispatch.glsl`, which numbers their threads.
pub const ROW_WORKGROUPS: u32 = 65_535;

/// Dispatch a shader of 64x1x1 threads per workgroup that finds its item with `row_thread`.
pub fn dispatch_threads(pass: &mut w::ComputePass<'_>, threads: u32) {
    let groups = threads.div_ceil(64);
    let rows = groups.div_ceil(ROW_WORKGROUPS).max(1);
    pass.dispatch_workgroups(groups.min(ROW_WORKGROUPS), rows, 1);
}

/// Bind group layouts of the three `prepare_*` families.
pub struct PrepareLayouts {
    pub cluster: w::BindGroupLayout,
    pub dag: w::BindGroupLayout,
    pub inst: w::BindGroupLayout,
}

impl PrepareLayouts {
    pub fn new(device: &w::Device) -> Self {
        let layout = |label, at: PrepareBindings| {
            device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: &[
                    compute_uniform(0),
                    rw_storage(at.ctrl),
                    rw_storage(at.dispatch),
                ],
            })
        };
        Self {
            cluster: layout("vela-lighting cluster prepare bgl", CLUSTER_PREPARE),
            dag: layout("vela-lighting dag prepare bgl", DAG_PREPARE),
            inst: layout("vela-lighting instance prepare bgl", INST_PREPARE),
        }
    }
}

/// The buffers of one `prepare_*` bind group.
pub struct PrepareBuffers<'a> {
    pub params: &'a w::Buffer,
    pub ctrl: &'a w::Buffer,
    pub dispatch: &'a w::Buffer,
}

/// A zeroed buffer of indirect dispatch arguments.
pub fn dispatch_buffer(device: &w::Device, label: &str, size: u64) -> w::Buffer {
    device.create_buffer(&w::BufferDescriptor {
        label: Some(label),
        size,
        usage: w::BufferUsages::INDIRECT | w::BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

/// Binds `buffers` for one `prepare_*` family.
pub fn prepare_group(
    device: &w::Device,
    layout: &w::BindGroupLayout,
    at: PrepareBindings,
    buffers: PrepareBuffers<'_>,
) -> w::BindGroup {
    device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela-lighting cull prepare"),
        layout,
        entries: &[
            buf_entry(0, buffers.params),
            buf_entry(at.ctrl, buffers.ctrl),
            buf_entry(at.dispatch, buffers.dispatch),
        ],
    })
}

/// The `prepare_*` bind groups of one cluster slot, early phase then late.
pub struct PrepareGroups {
    pub flat: [w::BindGroup; 2],
    pub dag: [w::BindGroup; 2],
}
