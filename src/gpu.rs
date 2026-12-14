//! Optional wgpu backend. The caller owns the device, queue, command encoder,
//! main pass and presentation. No polling or CPU readback in the render path.
use crate::{
    geometry::Vertex,
    scene::{Object, Scene},
    view::{Batch, ClusterDraw, Light, RenderList, ViewError},
};
use glam::{Mat4, Vec3};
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
        if let Some(buffer) = &self.buffer {
            queue.write_buffer(buffer, 0, bytes);
        }
        let supports_indirect = device
            .features()
            .contains(w::Features::INDIRECT_FIRST_INSTANCE);
        for batch in batches {
            pool.ensure(device, queue, &batch.geometry)?;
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

pub struct Renderer {
    pub device: w::Device,
    /// The `Frame` uniform of `scene.wesl`: 14 `vec4f`.
    pub uniform: w::Buffer,
    pub main: w::RenderPipeline,
    pub group: w::BindGroup,
    pub shadow: w::RenderPipeline,
    pub shadow_group: w::BindGroup,
    pub map: w::TextureView,
    pub sampler: w::Sampler,
    /// Shared GPU geometry pool and persistent instance buffer (shareable with [`crate::lighting::LightingPipeline`]).
    pub scene_gpu: SharedGpuScene,
    /// [`InstanceBuffer::generation`] the bind groups were built for.
    pub bound_instances: u64,
    /// Bytes written to the instance buffer during the last `prepare`.
    pub uploaded_bytes: u64,
    pub color: Stream,
    pub casters: Stream,
    /// The view of the last [`Renderer::render`], retained between frames.
    pub list: RenderList,
    /// Depth target of [`Renderer::render`] and the size it was created for.
    pub depth: Option<(w::TextureView, [u32; 2])>,
    /// Whether the last `prepare` received a light view.
    pub shadows: bool,
    /// Dimension of the square light depth texture in texels.
    pub shadow_size: u32,
    /// Reverse-Z depth offset, packed into `frame.sun.w`. Zero is a valid bias:
    /// shadows are switched by `frame.radiance.w`, not by this value.
    pub shadow_bias: f32,
    /// Application-controlled shader input, packed into `frame.eye.w`.
    pub time_seconds: f32,
}
impl Renderer {
    /// Use an sRGB render target. `shadow_size` is the dimension of the square
    /// light depth texture; set to 1 for a minimal placeholder without shadows.
    pub fn new(device: &w::Device, format: w::TextureFormat, shadow_size: u32) -> Self {
        Self::with_shader_and_scene(
            device,
            format,
            shadow_size,
            SHADER,
            GpuScene::shared(device),
        )
    }
    /// Construct a renderer sharing an existing [`SharedGpuScene`] with another renderer.
    pub fn with_gpu_scene(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        scene_gpu: SharedGpuScene,
    ) -> Self {
        Self::with_shader_and_scene(device, format, shadow_size, SHADER, scene_gpu)
    }
    /// Supply a compiled shader with the scene bindings, layouts and entry points.
    pub fn with_shader(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        source: &str,
    ) -> Self {
        Self::with_shader_and_scene(
            device,
            format,
            shadow_size,
            source,
            GpuScene::shared(device),
        )
    }
    /// Supply both a custom shader and a shared [`SharedGpuScene`].
    pub fn with_shader_and_scene(
        device: &w::Device,
        format: w::TextureFormat,
        shadow_size: u32,
        source: &str,
        scene_gpu: SharedGpuScene,
    ) -> Self {
        let shader = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("vela scene"),
            source: w::ShaderSource::Wgsl(source.into()),
        });
        let main = pipeline(device, &shader, Some(format));
        let shadow = pipeline(device, &shader, None);
        let uniform = device.create_buffer(&w::BufferDescriptor {
            label: Some("vela view"),
            size: 14 * 16,
            usage: w::BufferUsages::UNIFORM | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let map = depth_texture(device, shadow_size, shadow_size);
        let sampler = device.create_sampler(&w::SamplerDescriptor {
            label: Some("vela shadows"),
            compare: Some(w::CompareFunction::GreaterEqual),
            min_filter: w::FilterMode::Linear,
            mag_filter: w::FilterMode::Linear,
            ..Default::default()
        });
        let (group, shadow_group, bound_instances) = {
            let gpu = lock_scene(&scene_gpu);
            let (g, sg) = bind_groups(
                device,
                (&main, &shadow),
                (&uniform, &gpu.instances.buffer),
                (&map, &sampler),
            );
            (g, sg, gpu.instances.generation)
        };
        Self {
            device: device.clone(),
            uniform,
            main,
            group,
            shadow,
            shadow_group,
            map,
            sampler,
            scene_gpu,
            bound_instances,
            uploaded_bytes: 0,
            color: Stream::default(),
            casters: Stream::default(),
            list: RenderList::new(),
            depth: None,
            shadows: false,
            shadow_size: shadow_size.max(1),
            shadow_bias: 0.0008,
            time_seconds: 0.,
        }
    }
    /// Attach an externally owned [`SharedGpuScene`] (for sharing with `LightingPipeline`).
    pub fn share_gpu_scene(&mut self, scene_gpu: SharedGpuScene) {
        self.scene_gpu = scene_gpu;
        self.bound_instances = u64::MAX;
    }
    /// Draw the meshes of the scene into `target` as `camera` sees them and submit,
    /// like three.js `renderer.render(scene, camera)`: world matrices are updated,
    /// lights are the scene's [`crate::lights`] objects, the clear color is
    /// `scene.background`. Shadows and sphere clouds need the explicit calls below.
    pub fn render(
        &mut self,
        queue: &w::Queue,
        scene: &mut Scene,
        camera: Object,
        target: &w::TextureView,
    ) -> Result<(), RenderError> {
        let size = target.texture().size();
        let extent = [size.width, size.height];
        let mut list = std::mem::take(&mut self.list);
        let prepared = list
            .capture(scene, camera, size.width, size.height)
            .map_err(RenderError::from)
            .and_then(|()| Ok(self.prepare(queue, &list, Light::from_scene(scene), None)?));
        self.list = list;
        prepared?;
        if self.depth.as_ref().is_none_or(|(_, made)| *made != extent) {
            let view = depth_texture(&self.device, size.width, size.height);
            self.depth = Some((view, extent));
        }
        let mut encoder = self.device.create_command_encoder(&Default::default());
        {
            let mut gpu = lock_scene(&self.scene_gpu);
            gpu.instances.flush_scatter(&mut encoder);
        }
        if let Some((depth, _)) = &self.depth {
            let mut pass = begin_pass(&mut encoder, target, depth, scene.background);
            self.draw(&mut pass);
        }
        queue.submit([encoder.finish()]);
        Ok(())
    }
    /// Upload one frame. Submit the previous draws **before** calling again:
    /// queue writes precede the next submission. Use one renderer per in-flight view.
    pub fn prepare(
        &mut self,
        queue: &w::Queue,
        view: &RenderList,
        light: Light,
        shadow: Option<&RenderList>,
    ) -> Result<(), BufferTooLarge> {
        // A light view extracted from another scene state has rows of another table.
        let shadow = shadow.filter(|s| {
            (s.scene_id, s.graph_epoch, s.mesh_epoch)
                == (view.scene_id, view.graph_epoch, view.mesh_epoch)
        });
        let shared = std::sync::Arc::clone(&self.scene_gpu);
        let mut gpu = lock_scene(&shared);
        gpu.pool.release_dead();
        gpu.instances.upload(&self.device, queue, &view.table)?;
        self.uploaded_bytes = gpu.instances.uploaded_bytes;
        if self.bound_instances != gpu.instances.generation {
            (self.group, self.shadow_group) = bind_groups(
                &self.device,
                (&self.main, &self.shadow),
                (&self.uniform, &gpu.instances.buffer),
                (&self.map, &self.sampler),
            );
            self.bound_instances = gpu.instances.generation;
        }
        self.color
            .upload(&self.device, queue, view.into(), &mut gpu.pool)?;
        self.shadows = shadow.is_some();
        if let Some(s) = shadow {
            self.casters
                .upload(&self.device, queue, s.into(), &mut gpu.pool)?;
            self.casters
                .resolve_clusters(&self.device, queue, &gpu.pool);
        }
        self.color.resolve_clusters(&self.device, queue, &gpu.pool);
        drop(gpu);
        let mut data = [[0_f32; 4]; 14];
        data[..4].copy_from_slice(&view.view_projection().to_cols_array_2d());
        data[4..8].copy_from_slice(
            &shadow
                .map_or(Mat4::IDENTITY, RenderList::view_projection)
                .to_cols_array_2d(),
        );
        data[8] = view.eye().extend(self.time_seconds).to_array();
        if let Some(dir) = view.parallel() {
            data[9] = dir.extend(1.).to_array()
        }
        data[10] = light
            .direction
            .normalize_or_zero()
            .extend(self.shadow_bias)
            .to_array();
        data[11] = light
            .radiance
            .extend(if self.shadows { 1. } else { 0. })
            .to_array();
        let shadow_texel_per_w = shadow.map_or(0.0, |s| {
            let p = s.projection_matrix();
            let scale = p.x_axis.x.abs().min(p.y_axis.y.abs()).max(1e-6);
            2.0 / (scale * self.shadow_size.max(1) as f32)
        });
        data[12] = light.sky.extend(shadow_texel_per_w).to_array();
        data[13] = light.ground.extend(0.).to_array();
        queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&data));
        Ok(())
    }
    /// The row stream of the main view: one `u32` instance row per drawn instance.
    pub fn row_buffer(&self) -> Option<&w::Buffer> {
        self.color.buffer.as_ref()
    }
    pub fn shadow_map(&self) -> &w::TextureView {
        &self.map
    }
    /// Encode before the main pass. This is a no-op without a light view.
    pub fn draw_shadows(&self, encoder: &mut w::CommandEncoder) {
        if !self.shadows {
            return;
        }
        let mut pass = encoder.begin_render_pass(&w::RenderPassDescriptor {
            label: Some("vela shadows"),
            depth_stencil_attachment: Some(depth_attachment(&self.map)),
            ..Default::default()
        });
        pass.set_pipeline(&self.shadow);
        pass.set_bind_group(0, &self.shadow_group, &[]);
        let gpu = lock_scene(&self.scene_gpu);
        self.casters.draw(&mut pass, &gpu.pool);
    }
    /// Add scene draws to a caller-owned single-sample, reverse-Z pass.
    pub fn draw(&self, pass: &mut w::RenderPass<'_>) {
        pass.set_pipeline(&self.main);
        pass.set_bind_group(0, &self.group, &[]);
        let gpu = lock_scene(&self.scene_gpu);
        self.color.draw(pass, &gpu.pool);
    }
}

/// The scene bind group of the main pipeline and the depth-only one of the
/// shadow pipeline, both over the frame uniform and the instance storage buffer.
pub fn bind_groups(
    device: &w::Device,
    (main, shadow): (&w::RenderPipeline, &w::RenderPipeline),
    (uniform, instances): (&w::Buffer, &w::Buffer),
    (map, sampler): (&w::TextureView, &w::Sampler),
) -> (w::BindGroup, w::BindGroup) {
    let entries = [
        w::BindGroupEntry {
            binding: 0,
            resource: uniform.as_entire_binding(),
        },
        w::BindGroupEntry {
            binding: 3,
            resource: instances.as_entire_binding(),
        },
        w::BindGroupEntry {
            binding: 1,
            resource: w::BindingResource::TextureView(map),
        },
        w::BindGroupEntry {
            binding: 2,
            resource: w::BindingResource::Sampler(sampler),
        },
    ];
    let group = device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela scene"),
        layout: &main.get_bind_group_layout(0),
        entries: &entries,
    });
    let shadow_group = device.create_bind_group(&w::BindGroupDescriptor {
        label: Some("vela depth"),
        layout: &shadow.get_bind_group_layout(0),
        entries: &entries[..2],
    });
    (group, shadow_group)
}

pub fn depth_texture(device: &w::Device, width: u32, height: u32) -> w::TextureView {
    device
        .create_texture(&w::TextureDescriptor {
            label: Some("vela depth"),
            size: w::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: w::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: w::TextureUsages::RENDER_ATTACHMENT | w::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}
pub fn depth_attachment(view: &w::TextureView) -> w::RenderPassDepthStencilAttachment<'_> {
    w::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(w::Operations {
            load: w::LoadOp::Clear(0.),
            store: w::StoreOp::Store,
        }),
        stencil_ops: None,
    }
}
/// Convenience for a standalone frame. The returned pass is still yours to extend.
pub fn begin_pass<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
) -> w::RenderPass<'a> {
    begin_pass_timed(encoder, target, depth, clear, None)
}
/// Like `begin_pass`, with native pass-boundary timestamps.
pub fn begin_pass_timed<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
    timestamp_writes: Option<w::RenderPassTimestampWrites<'_>>,
) -> w::RenderPass<'a> {
    begin_pass_opts(
        encoder,
        target,
        depth,
        clear,
        timestamp_writes,
        w::StoreOp::Store,
    )
}
/// TBDR-friendly pass that discards transient depth after rendering (avoids DRAM writeback).
pub fn begin_pass_fast<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
    timestamp_writes: Option<w::RenderPassTimestampWrites<'_>>,
) -> w::RenderPass<'a> {
    begin_pass_opts(
        encoder,
        target,
        depth,
        clear,
        timestamp_writes,
        w::StoreOp::Discard,
    )
}
pub fn begin_pass_opts<'a>(
    encoder: &'a mut w::CommandEncoder,
    target: &w::TextureView,
    depth: &w::TextureView,
    clear: Vec3,
    timestamp_writes: Option<w::RenderPassTimestampWrites<'_>>,
    depth_store: w::StoreOp,
) -> w::RenderPass<'a> {
    let color = w::Color {
        r: clear.x as f64,
        g: clear.y as f64,
        b: clear.z as f64,
        a: 1.,
    };
    encoder.begin_render_pass(&w::RenderPassDescriptor {
        label: Some("vela color"),
        timestamp_writes,
        color_attachments: &[Some(w::RenderPassColorAttachment {
            view: target,
            depth_slice: None,
            resolve_target: None,
            ops: w::Operations {
                load: w::LoadOp::Clear(color),
                store: w::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: Some(w::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(w::Operations {
                load: w::LoadOp::Clear(0.),
                store: depth_store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    })
}
/// The opaque pipeline for a color format, or the depth-only shadow pipeline for `None`.
pub fn pipeline(
    device: &w::Device,
    shader: &w::ShaderModule,
    format: Option<w::TextureFormat>,
) -> w::RenderPipeline {
    let targets = [format.map(Into::into)];
    device.create_render_pipeline(&w::RenderPipelineDescriptor {
        label: Some("vela opaque"),
        layout: None,
        vertex: w::VertexState {
            module: shader,
            entry_point: Some(if format.is_some() { "vertex" } else { "depth" }),
            compilation_options: Default::default(),
            buffers: &[
                Some(w::VertexBufferLayout {
                    array_stride: size_of::<Vertex>() as u64,
                    step_mode: w::VertexStepMode::Vertex,
                    attributes: &VERTEX_ATTRIBUTES,
                }),
                Some(w::VertexBufferLayout {
                    array_stride: 4,
                    step_mode: w::VertexStepMode::Instance,
                    attributes: &ROW_ATTRIBUTES,
                }),
            ],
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
        fragment: format.map(|_| w::FragmentState {
            module: shader,
            entry_point: Some("fragment"),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Select a cross-platform surface present mode (`Fifo` with vsync, `Immediate`/`Mailbox`/`AutoNoVsync` unlocked).
pub fn pick_present_mode(modes: &[w::PresentMode], vsync: bool) -> w::PresentMode {
    if vsync {
        if modes.contains(&w::PresentMode::Fifo) {
            return w::PresentMode::Fifo;
        }
    } else {
        for pref in [
            w::PresentMode::Immediate,
            w::PresentMode::Mailbox,
            w::PresentMode::AutoNoVsync,
        ] {
            if modes.contains(&pref) {
                return pref;
            }
        }
    }
    modes.first().copied().unwrap_or(w::PresentMode::Fifo)
}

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
