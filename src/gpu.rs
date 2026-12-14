//! Optional wgpu backend. The caller owns the device, queue, command encoder,
//! main pass and presentation. No polling or CPU readback in the render path.
use crate::{
    geometry::Vertex,
    view::{Batch, ClusterDraw, RenderList, ViewError},
};
use std::ops::Range;
pub use wgpu;
use wgpu as w;

pub const DEPTH_FORMAT: w::TextureFormat = w::TextureFormat::Depth32Float;
pub const SHADER: &str = include_str!(concat!(env!("OUT_DIR"), "/scene.wgsl"));
pub const VERTEX_ATTRIBUTES: [w::VertexAttribute; 2] =
    w::vertex_attr_array![0=>Float32x3,1=>Float32x3];
/// Per-instance vertex stream: the row of the instance in the [`InstanceBuffer`].
pub const ROW_ATTRIBUTES: [w::VertexAttribute; 1] = w::vertex_attr_array![2=>Uint32];

const _: () = assert!(size_of::<Vertex>() == 24);
const _: () = assert!(size_of::<crate::view::Instance>() == 80);

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct BufferTooLarge {
    pub required: u64,
    pub limit: u64,
}
impl std::fmt::Display for BufferTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} bytes exceed GPU buffer limit {}",
            self.required, self.limit
        )
    }
}
impl std::error::Error for BufferTooLarge {}

/// What can stop a one-call `render(scene, camera)`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum RenderError {
    View(ViewError),
    Buffer(BufferTooLarge),
}
impl From<ViewError> for RenderError {
    fn from(error: ViewError) -> Self {
        Self::View(error)
    }
}
impl From<BufferTooLarge> for RenderError {
    fn from(error: BufferTooLarge) -> Self {
        Self::Buffer(error)
    }
}
impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::View(error) => error.fmt(f),
            Self::Buffer(error) => error.fmt(f),
        }
    }
}
impl std::error::Error for RenderError {}

pub struct Draw {
    /// [`Geometry::key`](crate::geometry::Geometry::key) of a [`GeometryPool`] slot.
    pub key: usize,
    /// Range in the row stream.
    pub instances: Range<u32>,
}
/// What [`Stream::upload`] takes from a view or a caster list: instance rows
/// grouped by `batches`, the cluster ranges of partly visible instances, and
/// (empty or one per range) their world boxes.
#[derive(Clone, Copy)]
pub struct StreamInput<'a> {
    pub rows: &'a [u32],
    pub batches: &'a [Batch],
    pub clusters: &'a [ClusterDraw],
    pub boxes: &'a [[f32; 8]],
}
impl<'a> From<&'a RenderList> for StreamInput<'a> {
    fn from(list: &'a RenderList) -> Self {
        Self {
            rows: list.rows(),
            batches: list.batches(),
            clusters: &list.clusters,
            boxes: &list.cluster_boxes,
        }
    }
}

/// One view's draw calls and its row stream: a `u32` instance row per drawn instance.
#[derive(Default)]
pub struct Stream {
    pub buffer: Option<w::Buffer>,
    /// Generation bumped whenever [`Stream::buffer`] is created or resized.
    pub buffer_generation: u64,
    /// Whole-mesh draws: one per batch with instances that are entirely in view.
    pub draws: Vec<Draw>,
    /// Local `(center, half_size)` bounds parallel to [`Stream::draws`] for whole-instance GPU occlusion.
    pub draw_bounds: Vec<([f32; 3], [f32; 3])>,
    /// Clustered `(geometry_key, instance_row)` pairs dispatched to GPU cluster culling.
    pub clustered_instances: Vec<(usize, u32)>,
    /// Resolved flat GPU cluster jobs: `[instance_row, cluster_offset, cluster_count, prefix_end]`.
    pub cluster_jobs: Vec<[u32; 4]>,
    pub total_gpu_clusters: u32,
    pub total_gpu_tris: u32,
    /// Resolved Stage 3/4 DAG jobs: 2 `vec4u` per virtualized instance.
    pub dag_jobs: Vec<[u32; 4]>,
    pub total_dag_tiles: u32,
    pub total_dag_groups: u32,
    pub max_dag_cut_clusters: u32,
    pub max_dag_cut_tris: u32,
    /// Cluster runs of partly visible instances and the geometry key of every batch.
    pub clusters: Vec<ClusterDraw>,
    pub keys: Vec<usize>,
    /// `clusters` as `DrawIndexedIndirectArgs` (index count, 1, first index, base
    /// vertex, first instance) for the pool generation they were resolved against.
    pub args: Vec<[u32; 5]>,
    pub indirect: Option<w::Buffer>,
    /// World box of every cluster run (see [`RenderList::cluster_boxes`]) and its
    /// GPU copy: with `indirect`, the candidates of a GPU occlusion test.
    pub boxes: Vec<[f32; 8]>,
    pub box_buffer: Option<w::Buffer>,
    /// Whether one multi-draw replaces a draw call per cluster run: needs
    /// [`w::Features::INDIRECT_FIRST_INSTANCE`].
    pub multi_draw: bool,
}
impl Stream {
    /// Upload `rows` (grouped by `batches`) and pool every batch geometry. Call
    /// [`Stream::resolve_clusters`] once every stream of the frame is uploaded.
    pub fn upload(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        StreamInput {
            rows,
            batches,
            clusters,
            boxes,
        }: StreamInput<'_>,
        pool: &mut GeometryPool,
    ) -> Result<(), BufferTooLarge> {
        self.draws.clear();
        self.draw_bounds.clear();
        self.clustered_instances.clear();
        self.cluster_jobs.clear();
        self.total_gpu_clusters = 0;
        self.total_gpu_tris = 0;
        self.dag_jobs.clear();
        self.total_dag_tiles = 0;
        self.total_dag_groups = 0;
        self.max_dag_cut_clusters = 0;
        self.max_dag_cut_tris = 0;
        self.keys.clear();
        self.clusters.clear();
        self.args.clear();
        self.boxes.clear();
        if rows.is_empty() {
            return Ok(());
        }
        let bytes: &[u8] = bytemuck::cast_slice(rows);
        let size = bytes.len() as u64;
        let limits = device.limits();
        let limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        if size > limit {
            return Err(BufferTooLarge {
                required: size,
                limit,
            });
        }
        if self.buffer.as_ref().is_none_or(|b| b.size() < size) {
            self.buffer = Some(
                device.create_buffer(&w::BufferDescriptor {
                    label: Some("vela instance rows"),
                    size: size
                        .checked_next_power_of_two()
                        .unwrap_or(limit)
                        .min(limit & !3),
                    usage: w::BufferUsages::VERTEX
                        | w::BufferUsages::STORAGE
                        | w::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
            );
            self.buffer_generation = self.buffer_generation.wrapping_add(1);
        }
        #[cfg(feature = "audit-alloc")]
        let _p31 = crate::audit_probe::span(31);
        if let Some(buffer) = &self.buffer {
            queue.write_buffer(buffer, 0, bytes);
        }
        #[cfg(feature = "audit-alloc")]
        drop(_p31);
        let supports_indirect = device
            .features()
            .contains(w::Features::INDIRECT_FIRST_INSTANCE);
        for batch in batches {
            #[cfg(feature = "audit-alloc")]
            let _p30 = crate::audit_probe::span(30);
            pool.ensure(device, queue, &batch.geometry)?;
            #[cfg(feature = "audit-alloc")]
            drop(_p30);
            let key = batch.geometry.key();
            let bounds = batch.geometry.bounds();
            let local_bounds = (bounds.center.to_array(), bounds.half_size.to_array());
            self.keys.push(key);
            if batch.clustered > 0 && clusters.is_empty() && !supports_indirect {
                if !batch.instances.is_empty() {
                    self.draws.push(Draw {
                        key,
                        instances: batch.instances.clone(),
                    });
                    self.draw_bounds.push(local_bounds);
                }
                continue;
            }
            let whole = batch.instances.start..batch.instances.end - batch.clustered;
            if !whole.is_empty() {
                self.draws.push(Draw {
                    key,
                    instances: whole.clone(),
                });
                self.draw_bounds.push(local_bounds);
            }
            if batch.clustered > 0 && clusters.is_empty() {
                let tail = whole.end..batch.instances.end;
                self.clustered_instances.reserve(tail.len());
                for idx in tail {
                    if let Some(&row) = rows.get(idx as usize) {
                        self.clustered_instances.push((key, row));
                    }
                }
            }
        }
        self.clusters.extend_from_slice(clusters);
        if boxes.len() == clusters.len() {
            self.boxes.extend_from_slice(boxes);
        }
        Ok(())
    }
    /// Turn the cluster runs into indirect draw arguments against the final
    /// layout of the pool and upload them. Pooling more geometry afterwards may
    /// move slots: resolve last.
    pub fn resolve_clusters(&mut self, device: &w::Device, queue: &w::Queue, pool: &GeometryPool) {
        self.resolve_clusters_with(device, queue, pool, &[]);
    }
    /// Like [`Stream::resolve_clusters`], supplying per-row `double_sided` flags (`1` = two-sided)
    /// so Stage 3 DAG culling can enable normal-cone backface culling on single-sided meshes.
    pub fn resolve_clusters_with(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pool: &GeometryPool,
        double_sided: &[u8],
    ) {
        self.args.clear();
        self.cluster_jobs.clear();
        self.total_gpu_clusters = 0;
        self.total_gpu_tris = 0;
        self.dag_jobs.clear();
        self.total_dag_tiles = 0;
        self.total_dag_groups = 0;
        self.max_dag_cut_clusters = 0;
        self.max_dag_cut_tris = 0;
        self.multi_draw = device
            .features()
            .contains(w::Features::INDIRECT_FIRST_INSTANCE);
        if self.multi_draw && !self.clustered_instances.is_empty() {
            self.cluster_jobs.reserve(self.clustered_instances.len());
            self.dag_jobs.reserve(self.clustered_instances.len() * 2);
            for &(key, row) in &self.clustered_instances {
                let Some(slot) = pool.slot(key) else {
                    continue;
                };
                if slot.dag_group_count > 0 && slot.dag_tile_count > 0 {
                    let ds_bit =
                        u32::from(double_sided.get(row as usize).copied().unwrap_or(1) != 0);
                    self.total_dag_tiles = self.total_dag_tiles.saturating_add(slot.dag_tile_count);
                    self.total_dag_groups =
                        self.total_dag_groups.saturating_add(slot.dag_group_count);
                    self.max_dag_cut_clusters = self
                        .max_dag_cut_clusters
                        .saturating_add(slot.dag_leaf_clusters.max(1));
                    self.max_dag_cut_tris = self
                        .max_dag_cut_tris
                        .saturating_add(slot.dag_leaf_tris.max(1));
                    self.dag_jobs.push([
                        row,
                        slot.dag_tile_offset,
                        slot.dag_tile_count,
                        self.total_dag_tiles,
                    ]);
                    self.dag_jobs.push([
                        slot.dag_group_offset,
                        slot.residency_offset,
                        slot.dag_group_count,
                        ds_bit,
                    ]);
                } else if slot.cluster_count > 0 {
                    let ds_bit =
                        u32::from(double_sided.get(row as usize).copied().unwrap_or(1) != 0);
                    self.total_gpu_clusters =
                        self.total_gpu_clusters.saturating_add(slot.cluster_count);
                    self.total_gpu_tris =
                        self.total_gpu_tris.saturating_add(slot.cluster_tri_count);
                    self.cluster_jobs.push([
                        row | (ds_bit << 31),
                        slot.cluster_offset,
                        slot.cluster_count,
                        self.total_gpu_clusters,
                    ]);
                }
            }
        }
        for c in &self.clusters {
            let Some(slot) = self
                .keys
                .get(c.batch as usize)
                .and_then(|&key| pool.slot(key))
            else {
                // An empty draw keeps the arguments aligned with the boxes.
                self.args.push([0; 5]);
                continue;
            };
            self.args.push([
                c.index_count,
                1,
                slot.first_index + c.first_index,
                slot.base_vertex,
                c.instance,
            ]);
        }
        if self.args.is_empty() || !self.multi_draw {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(&self.args);
        let size = bytes.len() as u64;
        if self.indirect.as_ref().is_none_or(|b| b.size() < size) {
            self.indirect = Some(device.create_buffer(&w::BufferDescriptor {
                label: Some("vela cluster draws"),
                size: size.next_power_of_two(),
                usage: w::BufferUsages::INDIRECT
                    | w::BufferUsages::STORAGE
                    | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(buffer) = &self.indirect {
            queue.write_buffer(buffer, 0, bytes);
        }
        if self.boxes.len() != self.args.len() {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(&self.boxes);
        let size = bytes.len() as u64;
        if self.box_buffer.as_ref().is_none_or(|b| b.size() < size) {
            self.box_buffer = Some(device.create_buffer(&w::BufferDescriptor {
                label: Some("vela cluster boxes"),
                size: size.next_power_of_two(),
                usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(buffer) = &self.box_buffer {
            queue.write_buffer(buffer, 0, bytes);
        }
    }
    /// The cluster draws with their world boxes as buffers for a GPU occlusion
    /// test, when the view recorded boxes and one multi-draw can issue the result.
    pub fn candidates(&self) -> Option<(&w::Buffer, &w::Buffer, u32)> {
        let (draws, count) = self.multi_draw()?;
        let boxes = self.box_buffer.as_ref()?;
        (self.boxes.len() == self.args.len()).then_some((draws, boxes, count))
    }
    /// The indirect buffer and draw count of the cluster runs, when one multi-draw can issue them.
    pub fn multi_draw(&self) -> Option<(&w::Buffer, u32)> {
        let buffer = self.indirect.as_ref()?;
        (self.multi_draw && !self.args.is_empty()).then_some((buffer, self.args.len() as u32))
    }
    /// Draw with the pool bound once. The pipeline's instance storage buffer
    /// must already be bound.
    pub fn draw(&self, pass: &mut w::RenderPass<'_>, pool: &GeometryPool) {
        let Some(rows) = &self.buffer else {
            return;
        };
        if self.draws.is_empty() && self.args.is_empty() {
            return;
        }
        pass.set_vertex_buffer(0, pool.vertices.slice(..));
        pass.set_vertex_buffer(1, rows.slice(..));
        pass.set_index_buffer(pool.indices.slice(..), w::IndexFormat::Uint32);
        for d in &self.draws {
            let Some(slot) = pool.slot(d.key) else {
                continue;
            };
            pass.draw_indexed(
                slot.first_index..slot.first_index + slot.index_count,
                slot.base_vertex as i32,
                d.instances.clone(),
            );
        }
        if let Some((buffer, count)) = self.multi_draw() {
            pass.multi_draw_indexed_indirect(buffer, 0, count);
        } else {
            for &[count, instances, first, base, instance] in &self.args {
                pass.draw_indexed(
                    first..first + count,
                    base as i32,
                    instance..instance + instances,
                );
            }
        }
    }
}

#[path = "gpu_renderer.rs"]
pub mod renderer;
pub use renderer::*;

#[path = "gpu_pool.rs"]
pub mod pool;
pub use pool::{
    GeometryPool, GpuClusterMeta, GpuScene, InstanceBuffer, OPTIONAL_FEATURES, RangeFreeList,
    SharedGpuScene, Slot, device_descriptor, lock_scene, request_device,
};

#[path = "gpu_cloud.rs"]
pub mod cloud;
#[path = "gpu_cloud_layouts.rs"]
pub mod cloud_layouts;
pub use cloud::{
    CLOUD_COMPUTE_SHADER, CLOUD_RENDER_SHADER, CloudBuffers, CloudEncode, CloudFrame,
    CloudRenderer, CloudStats,
};

#[cfg(feature = "diagnostics")]
#[path = "gpu_stats.rs"]
pub mod stats;
#[cfg(feature = "diagnostics")]
pub use stats::{BufferStats, PassTimer};
