//! Compute dispatches of more workgroups than one dimension takes.

use wgpu as w;

/// The most workgroups that one dimension of a dispatch takes. Longer ones go in rows of this
/// many: keep in sync with `dispatch.glsl`, which numbers their threads.
pub const ROW_WORKGROUPS: u32 = 65_535;

/// Dispatch a shader of 64x1x1 threads per workgroup that finds its item with `row_thread`.
pub fn dispatch_threads(pass: &mut w::ComputePass<'_>, threads: u32) {
    let groups = threads.div_ceil(64);
    let rows = groups.div_ceil(ROW_WORKGROUPS).max(1);
    pass.dispatch_workgroups(groups.min(ROW_WORKGROUPS), rows, 1);
}
