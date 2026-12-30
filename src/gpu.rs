//! Optional wgpu backend. The caller owns the device, queue, command encoder,
//! main pass and presentation. No polling or CPU readback in the render path.
use crate::{
    geometry::Vertex,
    view::{Batch, ClusterDraw, Instance, RenderList, ViewError},
};
use glam::Vec3;
use std::ops::Range;
#[cfg(feature = "pipeline-cache")]
pub use vela_shader::cache::PipelineLibrary;
pub use wgpu;
#[cfg(any(
    feature = "gpu-water",
    feature = "particle-sprites",
    feature = "gpu-liquid"
))]
#[path = "gpu_effects.rs"]
pub mod effects;
#[cfg(feature = "gpu-liquid")]
#[path = "gpu_liquid.rs"]
pub mod liquid;
#[cfg(feature = "gpu-sand")]
#[path = "gpu_sand.rs"]
pub mod sand;
#[cfg(feature = "gpu-skinning")]
#[path = "gpu_skinning.rs"]
pub mod skinning;
#[cfg(all(feature = "pipeline-cache", any(feature = "hdr", feature = "csm")))]
#[path = "gpu_warmup.rs"]
pub mod warmup;
use wgpu as w;

/// Browser GPU handles are thread-affine, unlike native wgpu resources.
#[cfg(target_arch = "wasm32")]
pub use std::rc::{Rc as GpuRef, Weak as GpuWeak};
#[cfg(not(target_arch = "wasm32"))]
pub use std::sync::{Arc as GpuRef, Weak as GpuWeak};

/// Synchronously drive a future to completion on the current thread using `std::task::Wake`
/// and `std::thread::park`, avoiding external async-executor dependencies such as `pollster`.
#[cfg(not(target_arch = "wasm32"))]
pub fn block_on<F: std::future::Future>(future: F) -> F::Output {
    use std::pin::pin;
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};
    use std::thread::{self, Thread};

    struct ThreadWaker(Thread);
    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }

    let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => thread::park(),
        }
    }
}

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
            "{} bytes exceed the limit of {}",
            self.required, self.limit
        )
    }
}
impl std::error::Error for BufferTooLarge {}

/// What can stop a one-call `render(scene, camera)`.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum RenderError {
    #[cfg(feature = "gpu-skinning")]
    Animation(crate::animation::AnimationError),
    View(ViewError),
    Buffer(BufferTooLarge),
    #[cfg(feature = "baked-light")]
    BakedLight(crate::lighting::baked::BakedLightError),
    #[cfg(feature = "advanced-lighting")]
    UntexturedClusters(crate::lighting::materials::UntexturedClusters),
}
#[cfg(feature = "advanced-lighting")]
impl From<crate::lighting::materials::UntexturedClusters> for RenderError {
    fn from(error: crate::lighting::materials::UntexturedClusters) -> Self {
        Self::UntexturedClusters(error)
    }
}
#[cfg(feature = "baked-light")]
impl From<crate::lighting::baked::BakedLightError> for RenderError {
    fn from(error: crate::lighting::baked::BakedLightError) -> Self {
        Self::BakedLight(error)
    }
}
#[cfg(feature = "gpu-skinning")]
impl From<crate::animation::AnimationError> for RenderError {
    fn from(error: crate::animation::AnimationError) -> Self {
        Self::Animation(error)
    }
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
            #[cfg(feature = "gpu-skinning")]
            Self::Animation(error) => error.fmt(f),
            Self::View(error) => error.fmt(f),
            Self::Buffer(error) => error.fmt(f),
            #[cfg(feature = "baked-light")]
            Self::BakedLight(error) => error.fmt(f),
            #[cfg(feature = "advanced-lighting")]
            Self::UntexturedClusters(error) => error.fmt(f),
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
            rows: if list.lod_rows.is_empty() {
                list.rows()
            } else {
                &list.lod_rows
            },
            batches: list.batches(),
            clusters: &list.clusters,
            boxes: &list.cluster_boxes,
        }
    }
}

/// Camera LOD hint for tight conservative [`Stream::resolve_clusters_with_camera`] DAG buffer sizing.
#[derive(Clone, Copy)]
pub struct DagCameraHint<'a> {
    pub eye: Vec3,
    pub lod_scale: f32,
    pub lod_fade: f32,
    pub is_ortho: bool,
    pub immediate: bool,
    pub instances: &'a [Instance],
}

/// Conservative upper bound on the maximum singular value of an [`Instance`]'s 3×3 transform,
/// matching `dag_cull.glsl::instance_stretch`.
#[inline]
pub fn instance_stretch(inst: &Instance) -> f32 {
    let [a, b, c] = inst.rows;
    let col_x = Vec3::new(a[0], b[0], c[0]);
    let col_y = Vec3::new(a[1], b[1], c[1]);
    let col_z = Vec3::new(a[2], b[2], c[2]);
    let xx = col_x.dot(col_x);
    let yy = col_y.dot(col_y);
    let zz = col_z.dot(col_z);
    let xy = col_x.dot(col_y).abs();
    let xz = col_x.dot(col_z).abs();
    let yz = col_y.dot(col_z).abs();
    (xx + xy + xz)
        .max(xy + yy + yz)
        .max(xz + yz + zz)
        .min(xx + yy + zz)
        .max(0.0)
        .sqrt()
}

/// Transform a local point by a packed [`Instance`].
#[inline]
pub fn transform_instance_point(inst: &Instance, p: Vec3) -> Vec3 {
    let [a, b, c] = inst.rows;
    Vec3::new(
        a[0] * p.x + a[1] * p.y + a[2] * p.z + a[3],
        b[0] * p.x + b[1] * p.y + b[2] * p.z + b[3],
        c[0] * p.x + c[1] * p.y + c[2] * p.z + c[3],
    )
}

/// Flags of a cluster job: which winding in clip space `cluster_compact.glsl` leaves out.
/// Neither for a two-sided mesh, the positive one where a mirroring transform turned the
/// front faces over. `sides` is a value of
/// [`InstanceTable::double_sided`](crate::view::InstanceTable::double_sided).
pub const fn winding_drops(sides: Option<u8>) -> u32 {
    match sides {
        Some(0) => 1 << 31,
        Some(crate::view::table::MIRRORED) => 1 << 28,
        _ => 0,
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
    /// Resolved flat jobs: `[packed_row, cluster_offset | (two_sided << 31), count, prefix_end]`.
    pub cluster_jobs: Vec<[u32; 4]>,
    pub total_gpu_clusters: u32,
    pub total_gpu_tris: u32,
    /// Resolved Stage 3/4 DAG jobs: 2 `vec4u` per virtualized instance.
    pub dag_jobs: Vec<[u32; 4]>,
    /// Minimum object-space refinement threshold per orthographic DAG run.
    /// Retained with the rendered cut, not the next frame's caster transforms.
    pub dag_min_errors: Vec<(usize, f32)>,
    /// [`crate::streaming::VirtualStreamer::frame_counter`] when the cut was resolved.
    pub resolved_frame: u64,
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
    /// [`GeometryPool::slot_layout`] that the runs and jobs were resolved against.
    pub layout: [u64; 3],
    #[cfg(feature = "vertex-colors")]
    pub has_vertex_colors: bool,
}
impl Stream {
    /// Upload `rows` (grouped by `batches`) and pool every batch geometry. One that has no room
    /// is left out, see [`GeometryPool::admit`]. Call [`Stream::resolve_clusters`] once every
    /// stream of the frame is uploaded.
    pub fn upload(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        input: StreamInput<'_>,
        pool: &mut GeometryPool,
    ) -> Result<(), BufferTooLarge> {
        self.upload_stream(device, queue, input, pool, true, None)
    }

    /// Like [`Stream::upload`], skipping geometries that hit a device buffer limit and
    /// recording them in `refused` so the rest of the frame still draws.
    pub fn upload_tolerant(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        input: StreamInput<'_>,
        pool: &mut GeometryPool,
        refused: &mut PoolRefusals,
    ) -> Result<(), BufferTooLarge> {
        self.upload_stream(device, queue, input, pool, true, Some(refused))
    }

    /// Disable GPU cluster jobs for renderers which only issue indexed draws,
    /// even if the input list was extracted for a GPU-culling renderer.
    pub fn upload_with_culling(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        input: StreamInput<'_>,
        pool: &mut GeometryPool,
        gpu_culling: bool,
    ) -> Result<(), BufferTooLarge> {
        self.upload_stream(device, queue, input, pool, gpu_culling, None)
    }

    /// Core upload path shared by strict and refusal-tolerant callers.
    pub fn upload_stream(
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
        gpu_culling: bool,
        mut refused: Option<&mut PoolRefusals>,
    ) -> Result<(), BufferTooLarge> {
        #[cfg(feature = "vertex-colors")]
        {
            self.has_vertex_colors = false;
        }
        self.draws.clear();
        self.draw_bounds.clear();
        self.clustered_instances.clear();
        self.cluster_jobs.clear();
        self.total_gpu_clusters = 0;
        self.total_gpu_tris = 0;
        self.dag_jobs.clear();
        self.dag_min_errors.clear();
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
            self.buffer.iter().for_each(|old| pool.retired.retire(old));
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
        let gpu_culling = gpu_culling
            && device
                .features()
                .contains(w::Features::INDIRECT_FIRST_INSTANCE);
        for batch in batches {
            #[cfg(feature = "vertex-colors")]
            {
                self.has_vertex_colors |= vertex_colors::colors(&batch.geometry).is_some();
            }
            let key = batch.geometry.key();
            let bounds = batch.geometry.bounds();
            let local_bounds = (bounds.center.to_array(), bounds.half_size.to_array());
            self.keys.push(key);
            let gpu_tail = batch.clustered > 0 && clusters.is_empty();
            let mut whole = batch.instances.clone();
            if !gpu_tail || gpu_culling {
                whole.end -= batch.clustered;
            }
            // Some instances of one geometry can disable clustering while others
            // use the DAG. CPU cluster runs also read the indexed representation.
            let need_base = !whole.is_empty() || (batch.clustered > 0 && !clusters.is_empty());
            let base_ok = if !need_base {
                true
            } else if let Some(refused) = refused.as_deref_mut() {
                refused.ensure_base(device, queue, pool, &batch.geometry)
            } else {
                pool.ensure_base(device, queue, &batch.geometry)?;
                true
            };
            if base_ok && !whole.is_empty() {
                self.draws.push(Draw {
                    key,
                    instances: whole.clone(),
                });
                self.draw_bounds.push(local_bounds);
            }
            if gpu_tail && gpu_culling {
                let pages_ok = if let Some(refused) = refused.as_deref_mut() {
                    refused.ensure_pages(device, queue, pool, &batch.geometry)
                } else {
                    pool.ensure(device, queue, &batch.geometry)?;
                    true
                };
                if pages_ok {
                    let tail = whole.end..batch.instances.end;
                    self.clustered_instances.reserve(tail.len());
                    for idx in tail {
                        if let Some(&row) = rows.get(idx as usize) {
                            self.clustered_instances.push((key, row));
                        }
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
    /// Like [`Stream::resolve_clusters`], supplying the per-row flags of
    /// [`InstanceTable::double_sided`](crate::view::InstanceTable::double_sided) so single-sided
    /// meshes lose their back faces, by cluster and by triangle.
    pub fn resolve_clusters_with(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pool: &GeometryPool,
        double_sided: &[u8],
    ) {
        self.resolve_clusters_with_camera(device, queue, pool, double_sided, None);
    }
    /// Like [`Stream::resolve_clusters_with`], using an optional [`DagCameraHint`] to bound
    /// `max_dag_cut_clusters` and `max_dag_cut_tris` tightly to the view's error band instead
    /// of worst-case all-leaves sums.
    pub fn resolve_clusters_with_camera(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pool: &GeometryPool,
        double_sided: &[u8],
        cam: Option<DagCameraHint<'_>>,
    ) {
        #[cfg(not(feature = "virtual-geometry"))]
        let _ = (double_sided, cam);
        self.layout = pool.slot_layout();
        self.args.clear();
        self.cluster_jobs.clear();
        self.total_gpu_clusters = 0;
        self.total_gpu_tris = 0;
        self.dag_jobs.clear();
        self.dag_min_errors.clear();
        self.total_dag_tiles = 0;
        self.total_dag_groups = 0;
        self.max_dag_cut_clusters = 0;
        self.max_dag_cut_tris = 0;
        self.multi_draw = device
            .features()
            .contains(w::Features::INDIRECT_FIRST_INSTANCE);
        #[cfg(feature = "virtual-geometry")]
        {
            self.resolved_frame = pool.streamer.frame_counter;
        }
        #[cfg(feature = "virtual-geometry")]
        if self.multi_draw && !self.clustered_instances.is_empty() {
            self.cluster_jobs.reserve(self.clustered_instances.len());
            self.dag_jobs.reserve(self.clustered_instances.len() * 2);
            if cam.is_some_and(|c| c.is_ortho && !c.immediate) {
                self.dag_min_errors.reserve(self.keys.len());
            }
            let budgeted_ortho = cam.is_some_and(|c| c.is_ortho && !c.immediate);
            let mut cached_asset = None;
            let mut last_cut = None;
            let mut cached_key = usize::MAX;
            let mut cached_data: Option<std::sync::Arc<crate::geometry::Data>> = None;
            for &(key, encoded) in &self.clustered_instances {
                let row = encoded & crate::view::lod::ROW_MASK;
                let Some(slot) = pool.slot(key) else {
                    continue;
                };
                if slot.dag_group_count > 0 && slot.dag_tile_count > 0 {
                    let drops = winding_drops(double_sided.get(row as usize).copied());
                    self.total_dag_tiles = self.total_dag_tiles.saturating_add(slot.dag_tile_count);
                    self.total_dag_groups =
                        self.total_dag_groups.saturating_add(slot.dag_group_count);
                    let (ub_c, ub_t) = if let Some(hint) = cam
                        && hint.lod_scale > 0.0
                        && let Some(inst) = hint.instances.get(row as usize)
                    {
                        if key != cached_key {
                            cached_key = key;
                            if budgeted_ortho {
                                cached_asset = pool.streamer.assets.iter().find(|a| a.key == key);
                                last_cut = None;
                            }
                            cached_data = slot.owner.upgrade();
                        }
                        if let Some(dag) = cached_data
                            .as_ref()
                            .and_then(|d| d.clusters.as_ref())
                            .and_then(|c| c.dag.as_ref())
                            && let Some(root) = dag.groups.first()
                        {
                            let stretch = instance_stretch(inst).max(1e-6);
                            let inv_sl = 1.0 / (stretch * hint.lod_scale);
                            let (min, max) = if hint.is_ortho {
                                // Match group_refines in dag_cull.glsl with the same
                                // conservative guard as the scratch-space estimate.
                                if !hint.immediate {
                                    let threshold = (0.98 * inv_sl).min(1e29);
                                    if let Some((last, error)) = self.dag_min_errors.last_mut()
                                        && *last == key
                                    {
                                        *error = error.min(threshold);
                                    } else {
                                        self.dag_min_errors.push((key, threshold));
                                    }
                                }
                                (1., 1.)
                            } else {
                                let wc = transform_instance_point(inst, root.sphere.center_vec());
                                let wr = root.sphere.radius * stretch * 1.02;
                                let d = wc.distance(hint.eye);
                                ((d - wr).max(0.), d + 2. * wr)
                            };
                            let (lo, hi) = (min * 0.98 * inv_sl, max * 1.02 * inv_sl);
                            if let Some(asset) = cached_asset {
                                // Instances in a batch often share the same scale.
                                if let Some((scale, bound)) = last_cut
                                    && scale == inv_sl
                                {
                                    bound
                                } else {
                                    let bound = asset.resident_cut_bound(
                                        lo,
                                        hi * (1. + 2. * hint.lod_fade),
                                        pool.streamer.frame_counter as u32,
                                        hint.lod_fade > 0.,
                                    );
                                    last_cut = Some((inv_sl, bound));
                                    bound
                                }
                            } else if hint.is_ortho {
                                dag.orthographic_cut_bound(
                                    lo,
                                    hi * (1. + 2. * hint.lod_fade),
                                    hint.immediate,
                                )
                            } else if hint.lod_fade > 0. {
                                dag.upper_bound_band(
                                    lo,
                                    hi * (1. + 2. * hint.lod_fade),
                                    hint.immediate,
                                )
                            } else {
                                dag.upper_bound_cut(lo, hi, hint.immediate)
                            }
                        } else {
                            (slot.dag_leaf_clusters.max(1), slot.dag_leaf_tris.max(1))
                        }
                    } else {
                        (slot.dag_leaf_clusters.max(1), slot.dag_leaf_tris.max(1))
                    };
                    self.max_dag_cut_clusters = self.max_dag_cut_clusters.saturating_add(ub_c);
                    self.max_dag_cut_tris = self.max_dag_cut_tris.saturating_add(ub_t);
                    self.dag_jobs.push([
                        encoded,
                        slot.dag_tile_offset,
                        slot.dag_tile_count,
                        self.total_dag_tiles,
                    ]);
                    self.dag_jobs.push([
                        slot.dag_group_offset,
                        slot.residency_offset,
                        slot.dag_group_count,
                        drops,
                    ]);
                } else if slot.cluster_count > 0 {
                    let drops = winding_drops(double_sided.get(row as usize).copied());
                    self.total_gpu_clusters =
                        self.total_gpu_clusters.saturating_add(slot.cluster_count);
                    self.total_gpu_tris =
                        self.total_gpu_tris.saturating_add(slot.cluster_tri_count);
                    self.cluster_jobs.push([
                        encoded,
                        slot.cluster_offset | drops,
                        slot.cluster_count,
                        self.total_gpu_clusters,
                    ]);
                }
            }
        }
        for run in &self.clusters {
            self.args.push(self.run_args(run, pool));
        }
        if self.args.is_empty() || !self.multi_draw {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(&self.args);
        let size = bytes.len() as u64;
        if self.indirect.as_ref().is_none_or(|b| b.size() < size) {
            self.indirect
                .iter()
                .for_each(|old| pool.retired.retire(old));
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
            let old = self.box_buffer.iter();
            old.for_each(|old| pool.retired.retire(old));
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
        if self.layout != pool.slot_layout() {
            // Another renderer has pooled a mesh since: the arguments may point elsewhere.
            for run in &self.clusters {
                let [count, instances, first, base, instance] = self.run_args(run, pool);
                pass.draw_indexed(
                    first..first + count,
                    base as i32,
                    instance..instance + instances,
                );
            }
        } else if let Some((buffer, count)) = self.multi_draw() {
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

#[cfg(feature = "textures")]
#[path = "gpu_texture.rs"]
pub mod textures;

#[cfg(feature = "vertex-colors")]
#[path = "gpu_vertex_colors.rs"]
pub mod vertex_colors;

#[cfg(feature = "pbr")]
#[path = "gpu_pbr.rs"]
pub mod pbr;

#[cfg(any(feature = "forward-hooks", feature = "forward-transmittance"))]
#[path = "gpu_pbr_hooks.rs"]
pub mod pbr_hooks;
#[cfg(any(feature = "forward-hooks", feature = "forward-transmittance"))]
pub use pbr_hooks::*;

#[cfg(feature = "forward-ao")]
#[path = "gpu_ao.rs"]
pub mod ao;
#[cfg(feature = "forward-ao")]
pub use ao::{ForwardAoEncode, ForwardAoOptions, ForwardAoPass};

#[path = "gpu_pass.rs"]
pub mod pass;
pub use pass::*;

#[cfg(feature = "texture-render-target")]
#[path = "gpu_mips.rs"]
pub mod mips;
#[cfg(feature = "texture-render-target")]
pub use mips::{LayerMipGenerator, MipFilter};

#[path = "gpu_refused.rs"]
pub mod refused;
pub use refused::*;

#[path = "gpu_moved_slots.rs"]
pub mod moved_slots;

#[path = "gpu_renderer.rs"]
pub mod renderer;
pub use renderer::*;

#[path = "gpu_adapter.rs"]
pub mod adapter;
pub use adapter::{AdapterLack, check_adapter, warn_adapter};

#[path = "gpu_fit.rs"]
pub mod fit;
pub use fit::{NoAdapter, UnfitAdapter, check_fit, request_adapter};

#[path = "gpu_pool.rs"]
pub mod pool;
pub use pool::{
    GeometryPool, GpuClusterMeta, GpuScene, InstanceBuffer, OPTIONAL_FEATURES, PoolReserve,
    RangeFreeList, SharedGpuScene, Slot, WANTED_SAMPLED_TEXTURES, device_descriptor, device_limits,
    instance_descriptor, instance_flags, lock_scene, request_device, required_resources,
};

#[cfg(feature = "clouds")]
#[path = "gpu_cloud.rs"]
pub mod cloud;
#[cfg(feature = "clouds")]
#[path = "gpu_cloud_layouts.rs"]
pub mod cloud_layouts;
#[cfg(feature = "clouds")]
pub use cloud::{
    CLOUD_COMPUTE_SHADER, CLOUD_RENDER_SHADER, CloudBuffers, CloudEncode, CloudFog, CloudFrame,
    CloudRenderer, CloudStats,
};

#[cfg(feature = "diagnostics")]
#[path = "gpu_stats.rs"]
pub mod stats;
#[cfg(feature = "diagnostics")]
pub use stats::{BufferStats, PassTimer};
