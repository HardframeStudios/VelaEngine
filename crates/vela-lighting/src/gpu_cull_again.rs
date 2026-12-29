//! Prepare a culling slot once more in a frame.
//!
//! Renderers share one geometry pool. When another of them pools a mesh after a slot was
//! prepared, the pool may move what the jobs of the slot point at and replace its buffers.

use super::{
    ClusterSlotBuffers, ClusterSlotPrepare, CullCamera, CullLayouts, GpuClusterCuller,
    GpuClusterJobsRef, GpuClusterPoolRef, GpuDagJobsRef,
};
use crate::gpu_pyramid::DepthPyramid;
use wgpu as w;

/// What a slot was prepared with besides the jobs, the pool and the depth pyramid.
#[derive(Clone, Copy, Debug)]
pub struct SlotView {
    pub cam: CullCamera,
    pub record_stats: bool,
    pub lod_fade: f32,
    pub max_cut_clusters: u32,
    pub max_cut_tris: u32,
}

/// The new places of the jobs of one slot: the same jobs in the same order, without those whose
/// geometry is gone.
#[derive(Clone, Copy)]
pub struct MovedJobs<'a> {
    pub pool: GpuClusterPoolRef<'a>,
    pub flat: GpuClusterJobsRef<'a>,
    pub dag: &'a [[u32; 4]],
    pub total_tiles: u32,
    pub total_groups: u32,
}

/// The parts of a [`GpuClusterCuller`] that all of its slots are prepared with.
#[derive(Clone, Copy)]
pub struct SlotParts<'a> {
    pub layouts: &'a CullLayouts,
    pub stats_buf: &'a w::Buffer,
    pub fallback_pyramid: &'a w::TextureView,
    /// The pyramid that the frame was prepared with.
    pub pyramid: Option<&'a DepthPyramid>,
}

impl ClusterSlotBuffers {
    /// Point a slot that takes part in the frame at jobs whose geometry has moved.
    pub fn prepare_again(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        parts: SlotParts<'_>,
        moved: MovedJobs<'_>,
    ) {
        let Some(view) = self.view.filter(|_| self.has_any()) else {
            return;
        };
        let flat = ClusterSlotPrepare {
            layouts: parts.layouts,
            stats_buf: parts.stats_buf,
            fallback_pyramid: parts.fallback_pyramid,
            pool: moved.pool,
            jobs: moved.flat,
            cam: view.cam,
            pyramid: parts.pyramid,
            record_stats: view.record_stats,
            coverage: self.coverage,
        };
        let dag = GpuDagJobsRef {
            jobs: moved.dag,
            total_tiles: moved.total_tiles,
            total_groups: moved.total_groups,
            max_cut_clusters: view.max_cut_clusters,
            max_cut_tris: view.max_cut_tris,
            lod_fade: view.lod_fade,
        };
        GpuClusterCuller::prepare_geometry_slot(self, device, queue, flat, dag);
    }
}
