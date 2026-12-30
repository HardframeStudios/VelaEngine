//! Shared GPU buffers of the mesh path: one vertex, index, and virtual-cluster pool
//! for every geometry, and the persistent instance buffer that mirrors an [`InstanceTable`].
//! All pool buffers are `STORAGE` buffers so compute and virtual-pulling vertex shaders
//! can read them directly.

#[cfg(feature = "virtual-geometry")]
#[path = "gpu_pool_dag.rs"]
pub mod dag_pool;
#[cfg(feature = "virtual-geometry")]
pub use dag_pool::*;
#[path = "gpu_pool_grow.rs"]
pub mod grow;

#[path = "gpu_instances.rs"]
pub mod instances;
pub use instances::*;

use super::{
    BufferTooLarge,
    refused::{Refusals, Room},
    w,
};
use crate::{
    geometry::{Data, Geometry, Vertex},
    store::KeyMap,
};
#[cfg(feature = "virtual-geometry")]
use crate::{
    gpu::refused::Crowded,
    simd,
    streaming::{StreamingPolicy, VirtualStreamer},
};
use std::sync::{Arc, Weak};
use vela_shader::Retired;

/// GPU-side metadata for one virtual cluster (`48 bytes`, aligned to 16 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuClusterMeta {
    /// Local AABB center (`xyz`) and conservative tight radius around that center (`w`).
    pub center_radius: [f32; 4],
    /// Conservative ceil-rounded `f16` half-extents `(hx, hy)` packed via `pack2x16float`.
    pub half_xy_f16: u32,
    /// Low half: ceil-rounded `f16` half depth. High half: dense meshlet counts
    /// (`triangles - 1` in 7 bits, vertex count in 9 bits).
    pub half_z_tris_flags: u32,
    /// Word offset into [`GeometryPool::cluster_verts`]. The top two bits distinguish
    /// quantized DAG vertices, full DAG vertices and untagged flat pool indices.
    pub vert_offset: u32,
    /// Offset into [`GeometryPool::cluster_tris`] (stores packed 3x9-bit local triangle indices).
    pub tri_offset: u32,
    /// Packed `snorm8x4` normal cone (`0x7F00_0000` disables backface cone culling).
    pub cone: u32,
    /// Object-space self simplification error (Stage 3 DAG, `0.0` for leaf clusters).
    pub self_error: f32,
    /// Object-space parent simplification error (Stage 3 DAG, `f32::MAX` for root clusters).
    pub parent_error: f32,
    /// Cluster group ID (Stage 3/4 streaming residency, `0` in flat Stage 2).
    pub group_id: u32,
}

const _: () = assert!(size_of::<GpuClusterMeta>() == 48);

impl GpuClusterMeta {
    /// Both packers allocate local vertices on first use, so every index in
    /// `0..vertices` is referenced. The GPU can transform that range directly.
    pub fn pack_counts(hz: u16, triangles: u32, vertices: u32) -> u32 {
        debug_assert!((1..=128).contains(&triangles));
        debug_assert!((1..=384).contains(&vertices));
        u32::from(hz) | ((triangles - 1) << 16) | (vertices << 23)
    }
}

/// Where one geometry lives in the pool. DAG pages and indexed ranges are
/// independent: `index_count == 0` until a draw actually needs the base mesh.
#[derive(Clone, Debug, Default)]
pub struct Slot {
    /// Keeps the allocation behind the key from being reused while pooled.
    pub owner: Weak<Data>,
    /// Registered by the first compute dispatch, not by static uploads.
    #[cfg(all(feature = "gpu-skinning", feature = "post"))]
    pub deformation: std::sync::OnceLock<super::GpuRef<super::skinning::PreviousPositions>>,
    #[cfg(feature = "gpu-skinning")]
    pub pose: super::skinning::PoseRevision,
    /// Added to every index: pass as `base_vertex` of `draw_indexed`.
    pub base_vertex: u32,
    pub first_index: u32,
    pub vertex_count: u32,
    pub index_count: u32,
    /// Range in [`GeometryPool::clusters`] (`0` count for non-clustered geometries).
    pub cluster_offset: u32,
    pub cluster_count: u32,
    /// Range in [`GeometryPool::cluster_verts`].
    pub cluster_vert_offset: u32,
    pub cluster_vert_count: u32,
    /// Range in [`GeometryPool::cluster_tris`].
    pub cluster_tri_offset: u32,
    pub cluster_tri_count: u32,
    /// Stage 3/4 DAG offsets inside [`GeometryPool::dag_hierarchy`] & [`GeometryPool::group_residency`].
    pub dag_tile_offset: u32,
    pub dag_tile_count: u32,
    pub dag_group_offset: u32,
    pub dag_group_count: u32,
    pub residency_offset: u32,
    pub root_cluster_global: u32,
    pub dag_leaf_clusters: u32,
    pub dag_leaf_tris: u32,
}

/// Every uploaded geometry in shared GPU storage buffers.
pub struct GeometryPool {
    pub vertices: w::Buffer,
    #[cfg(feature = "textures")]
    pub uvs: Option<w::Buffer>,
    pub indices: w::Buffer,
    #[cfg(feature = "virtual-geometry")]
    pub clusters: w::Buffer,
    #[cfg(feature = "virtual-geometry")]
    pub cluster_verts: w::Buffer,
    #[cfg(feature = "virtual-geometry")]
    pub cluster_tris: w::Buffer,
    /// Stage 3/4 DAG macro-BVH tiles & group descriptors (`vec4u` stream).
    #[cfg(feature = "virtual-geometry")]
    pub dag_hierarchy: w::Buffer,
    /// Stage 4 32-bit group residency + GPU `atomicMax` streaming request table.
    #[cfg(feature = "virtual-geometry")]
    pub group_residency: w::Buffer,
    /// Capacities and bump cursors, in elements.
    pub vertex_capacity: u64,
    pub index_capacity: u64,
    #[cfg(feature = "virtual-geometry")]
    pub cluster_capacity: u64,
    #[cfg(feature = "virtual-geometry")]
    pub cluster_vert_capacity: u64,
    #[cfg(feature = "virtual-geometry")]
    pub cluster_tri_capacity: u64,
    #[cfg(feature = "virtual-geometry")]
    pub dag_vec4_capacity: u64,
    #[cfg(feature = "virtual-geometry")]
    pub residency_capacity: u64,
    pub vertex_len: u64,
    pub index_len: u64,
    #[cfg(feature = "virtual-geometry")]
    pub cluster_len: u64,
    #[cfg(feature = "virtual-geometry")]
    pub cluster_vert_len: u64,
    #[cfg(feature = "virtual-geometry")]
    pub cluster_tri_len: u64,
    #[cfg(feature = "virtual-geometry")]
    pub dag_vec4_len: u64,
    #[cfg(feature = "virtual-geometry")]
    pub residency_len: u64,
    /// Takes the buffers that larger ones replace. Whoever turns it on takes a
    /// [`Retired::hold`] for every encoder and pass that reads the pool.
    pub retired: Retired,
    /// Coalescing free-lists allowing hole reuse without full pool repacks.
    pub free_vertices: RangeFreeList,
    pub free_indices: RangeFreeList,
    #[cfg(feature = "virtual-geometry")]
    pub free_clusters: RangeFreeList,
    #[cfg(feature = "virtual-geometry")]
    pub free_cluster_verts: RangeFreeList,
    #[cfg(feature = "virtual-geometry")]
    pub free_cluster_tris: RangeFreeList,
    #[cfg(feature = "virtual-geometry")]
    pub free_dag_vec4s: RangeFreeList,
    #[cfg(feature = "virtual-geometry")]
    pub free_residency: RangeFreeList,
    /// Stage 4 LOD streaming policy, per-frame streamer, and slab byte cap.
    #[cfg(feature = "virtual-geometry")]
    pub policy: StreamingPolicy,
    /// The policy's upload budget is what other uploads left of the frame: the first DAG page has
    /// to fit too, unless it is larger than a whole frame's allowance and nothing else was sent.
    /// Set by `ResidencyManager::begin_frame`.
    #[cfg(feature = "texture-streaming")]
    pub strict_budget: bool,
    #[cfg(feature = "virtual-geometry")]
    pub max_slab_bytes: u64,
    #[cfg(feature = "virtual-geometry")]
    pub streamer: VirtualStreamer,
    /// By [`Geometry::key`].
    pub slots: KeyMap<Slot>,
    /// Whole meshes and cluster hierarchies that found no room, see [`Self::admit`].
    pub refused_meshes: Refusals<Data, Room>,
    pub refused_clusters: Refusals<Data, Room>,
    #[cfg(feature = "virtual-geometry")]
    pub crowded: Option<Crowded>,
    /// Incremented whenever geometry whose last owner is gone gives its room back.
    pub frees: u64,
    /// Incremented whenever the vertices of a geometry get a place, their first or another.
    pub vertex_moves: u64,
    /// Incremented whenever [`Self::release_dead`] frees at least one geometry or page.
    pub releases: u64,
    /// Incremented whenever [`Self::repack`] compacts the pool.
    pub repacks: u64,
    /// Live element counts across all resident geometries and DAG pages, updated in O(1).
    pub live: super::PoolLive,
    /// Incremented whenever any pool buffer is replaced or live slots move.
    pub generation: u64,
    /// Reusable scratch staging buffers for cluster uploads.
    #[cfg(feature = "virtual-geometry")]
    pub scratch_meta: Vec<GpuClusterMeta>,
    #[cfg(feature = "virtual-geometry")]
    pub scratch_verts: Vec<u32>,
}

/// Capacity hint passed to [`GeometryPool::reserve`] before loading large scenes
/// to eliminate frame-1 power-of-two reallocations and temporary 2x VRAM spikes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolReserve {
    pub vertices: u64,
    pub indices: u64,
    pub clusters: u64,
    pub cluster_verts: u64,
    pub cluster_tris: u64,
}

impl GeometryPool {
    pub const VERTEX_BYTES: u64 = size_of::<Vertex>() as u64;
    pub const CLUSTER_BYTES: u64 = size_of::<GpuClusterMeta>() as u64;
    /// Leave the two high bits of every cluster vertex offset available for format tags.
    #[cfg(feature = "virtual-geometry")]
    pub const MAX_CLUSTER_VERT_WORDS: u64 = crate::dag::FULL_VERT_FLAG as u64;
    /// Jobs and visible-cluster records keep flags in the four high bits of the offsets of
    /// clusters and of their triangles.
    #[cfg(feature = "virtual-geometry")]
    pub const MAX_CLUSTERS: u64 = 1 << 28;
    #[cfg(feature = "virtual-geometry")]
    pub const MAX_CLUSTER_TRIS: u64 = 1 << 28;

    pub fn new(device: &w::Device) -> Self {
        Self::with_capacity(device, 4096, 16_384)
    }

    pub fn with_capacity(device: &w::Device, vertices: u64, indices: u64) -> Self {
        let (vertex_capacity, index_capacity) = (vertices.max(1), indices.max(1));
        #[cfg(feature = "virtual-geometry")]
        let (cluster_capacity, cluster_vert_capacity, cluster_tri_capacity) = (256, 4096, 4096);
        #[cfg(feature = "virtual-geometry")]
        let (dag_vec4_capacity, residency_capacity) = (256, 256);
        #[cfg(feature = "virtual-geometry")]
        let max_slab_bytes = Self::storage_limit(device);
        Self {
            vertices: Self::vertex_buffer(device, vertex_capacity),
            #[cfg(feature = "textures")]
            uvs: None,
            indices: Self::index_buffer(device, index_capacity),
            #[cfg(feature = "virtual-geometry")]
            clusters: Self::storage_buffer(
                device,
                "vela cluster meta pool",
                cluster_capacity * Self::CLUSTER_BYTES,
            ),
            #[cfg(feature = "virtual-geometry")]
            cluster_verts: Self::storage_buffer(
                device,
                "vela cluster vert pool",
                cluster_vert_capacity * 4,
            ),
            #[cfg(feature = "virtual-geometry")]
            cluster_tris: Self::storage_buffer(
                device,
                "vela cluster tri pool",
                cluster_tri_capacity * 4,
            ),
            #[cfg(feature = "virtual-geometry")]
            dag_hierarchy: Self::storage_buffer(
                device,
                "vela dag hierarchy",
                dag_vec4_capacity * 16,
            ),
            #[cfg(feature = "virtual-geometry")]
            group_residency: Self::storage_buffer(
                device,
                "vela group residency",
                residency_capacity * 8,
            ),
            vertex_capacity,
            index_capacity,
            #[cfg(feature = "virtual-geometry")]
            cluster_capacity,
            #[cfg(feature = "virtual-geometry")]
            cluster_vert_capacity,
            #[cfg(feature = "virtual-geometry")]
            cluster_tri_capacity,
            #[cfg(feature = "virtual-geometry")]
            dag_vec4_capacity,
            #[cfg(feature = "virtual-geometry")]
            residency_capacity,
            vertex_len: 0,
            index_len: 0,
            #[cfg(feature = "virtual-geometry")]
            cluster_len: 0,
            #[cfg(feature = "virtual-geometry")]
            cluster_vert_len: 0,
            #[cfg(feature = "virtual-geometry")]
            cluster_tri_len: 0,
            #[cfg(feature = "virtual-geometry")]
            dag_vec4_len: 0,
            #[cfg(feature = "virtual-geometry")]
            residency_len: 0,
            retired: Retired::default(),
            free_vertices: RangeFreeList::default(),
            free_indices: RangeFreeList::default(),
            #[cfg(feature = "virtual-geometry")]
            free_clusters: RangeFreeList::default(),
            #[cfg(feature = "virtual-geometry")]
            free_cluster_verts: RangeFreeList::default(),
            #[cfg(feature = "virtual-geometry")]
            free_cluster_tris: RangeFreeList::default(),
            #[cfg(feature = "virtual-geometry")]
            free_dag_vec4s: RangeFreeList::default(),
            #[cfg(feature = "virtual-geometry")]
            free_residency: RangeFreeList::default(),
            #[cfg(feature = "virtual-geometry")]
            policy: StreamingPolicy::Immediate,
            #[cfg(feature = "texture-streaming")]
            strict_budget: false,
            #[cfg(feature = "virtual-geometry")]
            max_slab_bytes,
            #[cfg(feature = "virtual-geometry")]
            streamer: VirtualStreamer::new(),
            slots: KeyMap::default(),
            refused_meshes: Refusals::default(),
            refused_clusters: Refusals::default(),
            #[cfg(feature = "virtual-geometry")]
            crowded: None,
            frees: 0,
            vertex_moves: 0,
            releases: 0,
            repacks: 0,
            live: super::PoolLive::default(),
            generation: 0,
            #[cfg(feature = "virtual-geometry")]
            scratch_meta: Vec::new(),
            #[cfg(feature = "virtual-geometry")]
            scratch_verts: Vec::new(),
        }
    }

    pub fn storage_limit(device: &w::Device) -> u64 {
        let limits = device.limits();
        limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size)
    }

    pub fn vertex_buffer(device: &w::Device, capacity: u64) -> w::Buffer {
        device.create_buffer(&w::BufferDescriptor {
            label: Some("vela vertex pool"),
            size: capacity * Self::VERTEX_BYTES,
            usage: w::BufferUsages::VERTEX
                | w::BufferUsages::STORAGE
                | w::BufferUsages::COPY_SRC
                | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn index_buffer(device: &w::Device, capacity: u64) -> w::Buffer {
        device.create_buffer(&w::BufferDescriptor {
            label: Some("vela index pool"),
            size: capacity * 4,
            usage: w::BufferUsages::INDEX
                | w::BufferUsages::STORAGE
                | w::BufferUsages::COPY_SRC
                | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn make_buffer(
        device: &w::Device,
        label: &'static str,
        size: u64,
        usage: w::BufferUsages,
    ) -> w::Buffer {
        device.create_buffer(&w::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage,
            mapped_at_creation: false,
        })
    }

    pub fn storage_buffer(device: &w::Device, label: &'static str, size: u64) -> w::Buffer {
        Self::make_buffer(
            device,
            label,
            size,
            w::BufferUsages::STORAGE | w::BufferUsages::COPY_SRC | w::BufferUsages::COPY_DST,
        )
    }

    pub fn uses_strict_budget(&self) -> bool {
        #[cfg(feature = "texture-streaming")]
        return self.strict_budget;
        #[cfg(not(feature = "texture-streaming"))]
        false
    }

    /// The slot of a live pooled geometry.
    pub fn slot(&self, key: usize) -> Option<&Slot> {
        self.slots.get(&key)
    }

    /// Forget geometries whose last owner is gone and return their ranges to the free-lists.
    pub fn release_dead(&mut self) {
        let mut freed_any = false;
        self.slots.retain(|_, slot| {
            if slot.owner.strong_count() > 0 {
                return true;
            }
            self.live.sub_slot(slot);
            self.free_vertices
                .free(u64::from(slot.base_vertex), u64::from(slot.vertex_count));
            self.free_indices
                .free(u64::from(slot.first_index), u64::from(slot.index_count));
            #[cfg(feature = "virtual-geometry")]
            {
                self.free_clusters.free(
                    u64::from(slot.cluster_offset),
                    u64::from(slot.cluster_count),
                );
                self.free_cluster_verts.free(
                    u64::from(slot.cluster_vert_offset),
                    u64::from(slot.cluster_vert_count),
                );
                self.free_cluster_tris.free(
                    u64::from(slot.cluster_tri_offset),
                    u64::from(slot.cluster_tri_count),
                );
                if slot.dag_group_count > 0 {
                    let total_vec4s = u64::from(slot.dag_tile_count)
                        * u64::from(GPU_DAG_TILE_VEC4S)
                        + u64::from(slot.dag_group_count) * u64::from(GPU_DAG_GROUP_VEC4S);
                    self.free_dag_vec4s
                        .free(u64::from(slot.dag_tile_offset), total_vec4s);
                    self.free_residency.free(
                        u64::from(slot.residency_offset),
                        u64::from(slot.dag_group_count),
                    );
                }
            }
            freed_any = true;
            false
        });
        // Release resident group ranges of dead streamed DAG assets.
        #[cfg(feature = "virtual-geometry")]
        {
            let mut i = 0usize;
            while i < self.streamer.assets.len() {
                if self.streamer.assets[i].owner.strong_count() > 0 {
                    i += 1;
                    continue;
                }
                let dead = self.streamer.assets.swap_remove(i);
                // A new asset can reuse these words before the asynchronous
                // feedback for the old owner completes.
                self.streamer.readback_len = 0;
                for a in dead.groups {
                    if !a.resident {
                        continue;
                    }
                    self.free_clusters
                        .free(u64::from(a.cluster_offset), u64::from(a.cluster_count));
                    self.free_cluster_verts
                        .free(u64::from(a.vert_offset), u64::from(a.vert_count));
                    self.free_cluster_tris
                        .free(u64::from(a.tri_offset), u64::from(a.tri_count));
                    self.live.sub_clusters(
                        u64::from(a.cluster_count),
                        u64::from(a.vert_count),
                        u64::from(a.tri_count),
                    );
                    self.streamer.resident_bytes =
                        self.streamer.resident_bytes.saturating_sub(a.payload_bytes);
                    freed_any = true;
                }
            }
        }
        self.refused_meshes.drop_dead();
        self.refused_clusters.drop_dead();
        if freed_any {
            self.releases = self.releases.wrapping_add(1);
            self.free_vertices.trim_tail(&mut self.vertex_len);
            self.free_indices.trim_tail(&mut self.index_len);
            #[cfg(feature = "virtual-geometry")]
            {
                self.free_clusters.trim_tail(&mut self.cluster_len);
                self.free_cluster_verts
                    .trim_tail(&mut self.cluster_vert_len);
                self.free_cluster_tris.trim_tail(&mut self.cluster_tri_len);
                self.free_dag_vec4s.trim_tail(&mut self.dag_vec4_len);
                self.free_residency.trim_tail(&mut self.residency_len);
            }
        }
    }

    pub fn alloc_range(
        free: &mut RangeFreeList,
        cursor: &mut u64,
        capacity: u64,
        len: u64,
    ) -> Option<u64> {
        if len == 0 {
            return Some(0);
        }
        if let Some(offset) = free.alloc(len) {
            return Some(offset);
        }
        if *cursor + len <= capacity {
            let offset = *cursor;
            *cursor += len;
            return Some(offset);
        }
        None
    }

    /// Give back the vertices and indices of a mesh that did not fit as a whole.
    pub fn free_base(&mut self, offsets: [u64; 2], lens: [u64; 2]) {
        self.free_vertices.free(offsets[0], lens[0]);
        self.free_vertices.trim_tail(&mut self.vertex_len);
        self.free_indices.free(offsets[1], lens[1]);
        self.free_indices.trim_tail(&mut self.index_len);
    }

    /// Growing for a newly visible mesh LOD must not reset unrelated streamed
    /// cuts to their roots. Keep offsets (including flat cluster references)
    /// intact. Fall back to compaction if only packing can fit the new data.
    pub fn grow_base_buffers(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        extra_vertices: u64,
        extra_indices: u64,
    ) -> bool {
        let vertices = self.vertex_len + extra_vertices;
        let indices = self.index_len + extra_indices;
        let limit = Self::storage_limit(device);
        let max_vertices = limit / Self::VERTEX_BYTES;
        let max_indices = limit / 4;
        if vertices > max_vertices || indices > max_indices {
            return false;
        }
        let mut encoder = device.create_command_encoder(&Default::default());
        if vertices > self.vertex_capacity {
            self.vertex_capacity = vertices.next_power_of_two().min(max_vertices);
            let next = Self::vertex_buffer(device, self.vertex_capacity);
            if self.vertex_len > 0 {
                encoder.copy_buffer_to_buffer(
                    &self.vertices,
                    0,
                    &next,
                    0,
                    self.vertex_len * Self::VERTEX_BYTES,
                );
            }
            self.vertices = next;
            #[cfg(feature = "textures")]
            if let Some(uvs) = &mut self.uvs {
                let next = Self::uv_buffer(device, self.vertex_capacity);
                if self.vertex_len > 0 {
                    encoder.copy_buffer_to_buffer(uvs, 0, &next, 0, self.vertex_len * 8);
                }
                *uvs = next;
            }
        }
        if indices > self.index_capacity {
            self.index_capacity = indices.next_power_of_two().min(max_indices);
            let next = Self::index_buffer(device, self.index_capacity);
            if self.index_len > 0 {
                encoder.copy_buffer_to_buffer(&self.indices, 0, &next, 0, self.index_len * 4);
            }
            self.indices = next;
        }
        queue.submit([encoder.finish()]);
        self.generation += 1;
        true
    }

    /// Pool the geometry for GPU cluster culling. DAGs need only their streamed
    /// payload; call [`Self::ensure_base`] for indexed draws of the same key.
    pub fn ensure(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        g: &Geometry,
    ) -> Result<(), BufferTooLarge> {
        #[cfg(feature = "virtual-geometry")]
        if g.dag().is_some() {
            if self.slot(g.key()).is_some_and(|s| s.dag_group_count > 0) {
                return Ok(());
            }
            return self.write(device, queue, g);
        }
        self.ensure_base(device, queue, g)
    }

    /// Vertices, indices, clusters, cluster vertices and cluster triangles of the indexed
    /// representation, with the flat meshlets.
    pub fn base_need(g: &Geometry) -> [u64; 5] {
        let (vertices, indices) = (g.vertices().len() as u64, g.indices().len() as u64);
        #[cfg(feature = "virtual-geometry")]
        if let Some(c) = g.clusters().filter(|c| c.dag.is_none()) {
            let [clusters, verts, tris] = [
                c.gpu_clusters.len(),
                c.local_verts.len(),
                c.local_tris.len(),
            ]
            .map(|n| n as u64);
            return [vertices, indices, clusters, verts, tris];
        }
        [vertices, indices, 0, 0, 0]
    }

    /// Request the indexed representation for whole meshes or CPU cluster runs.
    /// A fallback-only DAG does not consume any streaming budget.
    pub fn ensure_base(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        g: &Geometry,
    ) -> Result<(), BufferTooLarge> {
        if self.slot(g.key()).is_some_and(|s| s.index_count > 0) {
            return Ok(());
        }
        let need = Self::base_need(g);
        let [v_need, i_need, ..] = need;
        #[cfg(feature = "virtual-geometry")]
        let [.., c_need, cv_need, ct_need] = need;

        let can_fit = |free: &RangeFreeList, cursor: u64, cap: u64, len: u64| {
            len == 0 || cursor + len <= cap || free.ranges.iter().any(|&[_, avail]| avail >= len)
        };
        let base_fits = can_fit(
            &self.free_vertices,
            self.vertex_len,
            self.vertex_capacity,
            v_need,
        ) && can_fit(
            &self.free_indices,
            self.index_len,
            self.index_capacity,
            i_need,
        );
        #[cfg(feature = "virtual-geometry")]
        {
            let cluster_fits = |meta, verts, tris| {
                can_fit(&self.free_clusters, self.cluster_len, meta, c_need)
                    && can_fit(
                        &self.free_cluster_verts,
                        self.cluster_vert_len,
                        verts,
                        cv_need,
                    )
                    && can_fit(&self.free_cluster_tris, self.cluster_tri_len, tris, ct_need)
            };
            if !base_fits
                || !cluster_fits(
                    self.cluster_capacity,
                    self.cluster_vert_capacity,
                    self.cluster_tri_capacity,
                )
            {
                // Flat meshlets can grow their own buffers in-place via alloc_cluster_*.
                // Prefer that to throwing away streamed refinements and pending feedback.
                let limit = Self::storage_limit(device);
                let preserve = matches!(self.policy, StreamingPolicy::Budgeted { .. })
                    && (!self.streamer.assets.is_empty() || self.uses_strict_budget())
                    && cluster_fits(
                        (limit / Self::CLUSTER_BYTES).min(Self::MAX_CLUSTERS),
                        (limit / 4).min(Self::MAX_CLUSTER_VERT_WORDS),
                        (limit / 4).min(Self::MAX_CLUSTER_TRIS),
                    )
                    && (base_fits || self.grow_base_buffers(device, queue, v_need, i_need));
                if !preserve {
                    self.repack(device, queue, need)?;
                }
            }
        }
        #[cfg(not(feature = "virtual-geometry"))]
        if !base_fits {
            self.repack(device, queue, need)?;
        }
        self.write_base(device, queue, g)
    }

    /// Write the default representation, preserving any existing fallback ranges.
    pub fn write(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        g: &Geometry,
    ) -> Result<(), BufferTooLarge> {
        #[cfg(feature = "virtual-geometry")]
        if let Some(dag) = g.clusters().and_then(|c| c.dag.as_ref()) {
            let mut slot = self.slot(g.key()).cloned().unwrap_or_default();
            if slot.dag_group_count == 0 {
                slot.owner = Arc::downgrade(&g.0);
                self.upload_dag_for_slot(device, queue, g, dag, &mut slot)?;
                self.slots.insert(g.key(), slot);
            }
            return Ok(());
        }
        self.write_base(device, queue, g)
    }

    /// Allocate indexed ranges and optional flat meshlet data after capacity checks.
    pub fn write_base(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        g: &Geometry,
    ) -> Result<(), BufferTooLarge> {
        self.write_base_from(device, queue, g, None)
    }

    /// Deformed positions live only on the GPU, not in `Geometry::vertices`.
    pub fn write_base_from(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        g: &Geometry,
        pose: Option<(&mut w::CommandEncoder, &w::Buffer, u32)>,
    ) -> Result<(), BufferTooLarge> {
        let v_len = g.vertices().len() as u64;
        let i_len = g.indices().len() as u64;
        let limit = Self::storage_limit(device);
        let base_vertex = Self::alloc_range(
            &mut self.free_vertices,
            &mut self.vertex_len,
            self.vertex_capacity,
            v_len,
        )
        .ok_or(BufferTooLarge {
            required: (self.vertex_len + v_len) * Self::VERTEX_BYTES,
            limit,
        })?;
        let first_index = Self::alloc_range(
            &mut self.free_indices,
            &mut self.index_len,
            self.index_capacity,
            i_len,
        )
        .ok_or(BufferTooLarge {
            required: (self.index_len + i_len) * 4,
            limit,
        })
        .inspect_err(|_| self.free_base([base_vertex, 0], [v_len, 0]))?;
        #[cfg(feature = "virtual-geometry")]
        let flat = g
            .clusters()
            .filter(|c| c.dag.is_none() && !c.gpu_clusters.is_empty());
        #[cfg(feature = "virtual-geometry")]
        let payload = flat.map_or([0; 3], |c| {
            [
                c.gpu_clusters.len(),
                c.local_verts.len(),
                c.local_tris.len(),
            ]
            .map(|n| n as u64)
        });
        #[cfg(feature = "virtual-geometry")]
        let [co, cvo, cto] = self
            .alloc_payload(device, queue, payload)
            .inspect_err(|_| self.free_base([base_vertex, first_index], [v_len, i_len]))?;

        if let Some((encoder, old, offset)) = pose {
            encoder.copy_buffer_to_buffer(
                old,
                u64::from(offset) * Self::VERTEX_BYTES,
                &self.vertices,
                base_vertex * Self::VERTEX_BYTES,
                v_len * Self::VERTEX_BYTES,
            );
        } else {
            queue.write_buffer(
                &self.vertices,
                base_vertex * Self::VERTEX_BYTES,
                bytemuck::cast_slice(g.vertices()),
            );
        }
        queue.write_buffer(
            &self.indices,
            first_index * 4,
            bytemuck::cast_slice(g.indices()),
        );
        #[cfg(feature = "textures")]
        if let Some(uvs) = &self.uvs {
            Self::write_uvs(queue, uvs, base_vertex, g);
        }

        #[cfg(not(feature = "virtual-geometry"))]
        let (c_off, c_cnt, cv_off, cv_cnt, ct_off, ct_cnt) = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
        #[cfg(feature = "virtual-geometry")]
        let (mut c_off, mut c_cnt, mut cv_off, mut cv_cnt, mut ct_off, mut ct_cnt) =
            (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
        #[cfg(feature = "virtual-geometry")]
        if let Some(clusters) = flat {
            let [cn, cvn, ctn] = payload;
            self.scratch_meta.clear();
            self.scratch_meta.reserve(clusters.gpu_clusters.len());
            for desc in &clusters.gpu_clusters {
                let [hx, hy, hz, _] =
                    simd::f32_to_f16_ceil_x4([desc.half[0], desc.half[1], desc.half[2], 0.0]);
                self.scratch_meta.push(GpuClusterMeta {
                    center_radius: [desc.center[0], desc.center[1], desc.center[2], desc.radius],
                    half_xy_f16: u32::from(hx) | (u32::from(hy) << 16),
                    half_z_tris_flags: GpuClusterMeta::pack_counts(
                        hz,
                        desc.tri_count,
                        desc.vert_count,
                    ),
                    vert_offset: cvo as u32 + desc.vert_offset,
                    tri_offset: cto as u32 + desc.tri_offset,
                    cone: desc.cone,
                    self_error: 0.0,
                    parent_error: f32::MAX,
                    group_id: 0,
                });
            }
            self.scratch_verts.clear();
            self.scratch_verts.reserve(clusters.local_verts.len());
            let bv = base_vertex as u32;
            for &local_vi in &clusters.local_verts {
                self.scratch_verts.push(bv + local_vi);
            }

            queue.write_buffer(
                &self.clusters,
                co * Self::CLUSTER_BYTES,
                bytemuck::cast_slice(&self.scratch_meta),
            );
            queue.write_buffer(
                &self.cluster_verts,
                cvo * 4,
                bytemuck::cast_slice(&self.scratch_verts),
            );
            queue.write_buffer(
                &self.cluster_tris,
                cto * 4,
                bytemuck::cast_slice(&clusters.local_tris),
            );
            (c_off, c_cnt) = (co as u32, cn as u32);
            (cv_off, cv_cnt) = (cvo as u32, cvn as u32);
            (ct_off, ct_cnt) = (cto as u32, ctn as u32);
        }

        // A repack during capacity checks may have moved this DAG. Update the
        // current slot without registering a second copy of its streaming groups.
        self.vertex_moves += 1;
        self.live.add_base(v_len, i_len, [c_cnt, cv_cnt, ct_cnt]);
        let slot = self.slots.entry(g.key()).or_default();
        slot.owner = Arc::downgrade(&g.0);
        slot.base_vertex = base_vertex as u32;
        slot.first_index = first_index as u32;
        slot.vertex_count = v_len as u32;
        slot.index_count = i_len as u32;
        slot.cluster_offset = c_off;
        slot.cluster_count = c_cnt;
        slot.cluster_vert_offset = cv_off;
        slot.cluster_vert_count = cv_cnt;
        slot.cluster_tri_offset = ct_off;
        slot.cluster_tri_count = ct_cnt;
        Ok(())
    }

    /// Preallocate pool capacities so subsequent uploads avoid incremental repacks.
    pub fn reserve(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        hint: PoolReserve,
    ) -> Result<(), BufferTooLarge> {
        let need_v = hint.vertices.saturating_sub(self.vertex_len);
        let need_i = hint.indices.saturating_sub(self.index_len);
        #[cfg(feature = "virtual-geometry")]
        let (need_c, need_cv, need_ct, cluster_ok) = (
            hint.clusters.saturating_sub(self.cluster_len),
            hint.cluster_verts.saturating_sub(self.cluster_vert_len),
            hint.cluster_tris.saturating_sub(self.cluster_tri_len),
            self.cluster_capacity >= hint.clusters
                && self.cluster_vert_capacity >= hint.cluster_verts
                && self.cluster_tri_capacity >= hint.cluster_tris,
        );
        #[cfg(not(feature = "virtual-geometry"))]
        let (need_c, need_cv, need_ct, cluster_ok) = (0, 0, 0, true);
        if self.vertex_capacity >= hint.vertices
            && self.index_capacity >= hint.indices
            && cluster_ok
        {
            return Ok(());
        }
        self.repack(device, queue, [need_v, need_i, need_c, need_cv, need_ct])
    }

    /// Compact all live geometries from offset 0, growing any buffer whose capacity is exceeded.
    pub fn repack(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        extra: [u64; 5],
    ) -> Result<(), BufferTooLarge> {
        let mut live = Vec::with_capacity(self.slots.len());
        let mut need = extra;
        for slot in self.slots.values() {
            let Some(owner) = slot.owner.upgrade() else {
                continue;
            };
            let g = Geometry(owner);
            // Count only resident representations. In particular a CPU-only DAG
            // has base ranges but no pages, and a GPU-only DAG has the reverse.
            need[0] += u64::from(slot.vertex_count);
            need[1] += u64::from(slot.index_count);
            need[2] += u64::from(slot.cluster_count);
            need[3] += u64::from(slot.cluster_vert_count);
            need[4] += u64::from(slot.cluster_tri_count);
            #[cfg(feature = "virtual-geometry")]
            if slot.dag_group_count > 0
                && let Some(dag) = g.dag()
            {
                for (need, len) in need[2..].iter_mut().zip(self.initial_payload(dag)) {
                    *need += len;
                }
            }
            live.push((g, slot.clone()));
        }
        let limit = Self::storage_limit(device);
        let bytes = [
            need[0] * Self::VERTEX_BYTES,
            need[1] * 4,
            need[2] * Self::CLUSTER_BYTES,
            need[3] * 4,
            need[4] * 4,
        ];
        for required in bytes {
            if required > limit || need[0] > u64::from(u32::MAX) {
                return Err(BufferTooLarge { required, limit });
            }
        }
        let grow = |need_el: u64, elem_bytes: u64| {
            need_el
                .max(1)
                .checked_next_power_of_two()
                .unwrap_or(limit / elem_bytes)
                .min(limit / elem_bytes)
        };
        #[cfg(feature = "virtual-geometry")]
        if need[3] > Self::MAX_CLUSTER_VERT_WORDS {
            return Err(BufferTooLarge {
                required: need[3] * 4,
                limit: Self::MAX_CLUSTER_VERT_WORDS * 4,
            });
        }
        let mut poses = live
            .iter()
            .any(|(g, slot)| g.deformable() && slot.vertex_count != 0)
            .then(|| {
                (
                    device.create_command_encoder(&Default::default()),
                    self.vertices.clone(),
                )
            });
        if poses.is_some() && need[0] <= self.vertex_capacity {
            self.vertices = Self::vertex_buffer(device, self.vertex_capacity);
            #[cfg(feature = "textures")]
            if self.uvs.is_some() {
                self.uvs = Some(Self::uv_buffer(device, self.vertex_capacity));
            }
        }
        if need[0] > self.vertex_capacity {
            self.vertex_capacity = grow(need[0], Self::VERTEX_BYTES);
            self.vertices = Self::vertex_buffer(device, self.vertex_capacity);
            #[cfg(feature = "textures")]
            if self.uvs.is_some() {
                self.uvs = Some(Self::uv_buffer(device, self.vertex_capacity));
            }
        }
        if need[1] > self.index_capacity {
            self.index_capacity = grow(need[1], 4);
            self.indices = Self::index_buffer(device, self.index_capacity);
        }
        #[cfg(feature = "virtual-geometry")]
        {
            if need[2] > self.cluster_capacity {
                self.cluster_capacity = grow(need[2], Self::CLUSTER_BYTES);
                self.clusters = Self::storage_buffer(
                    device,
                    "vela cluster meta pool",
                    self.cluster_capacity * Self::CLUSTER_BYTES,
                );
            }
            if need[3] > self.cluster_vert_capacity {
                self.cluster_vert_capacity = grow(need[3], 4);
                self.cluster_verts = Self::storage_buffer(
                    device,
                    "vela cluster vert pool",
                    self.cluster_vert_capacity * 4,
                );
            }
            if need[4] > self.cluster_tri_capacity {
                self.cluster_tri_capacity = grow(need[4], 4);
                self.cluster_tris = Self::storage_buffer(
                    device,
                    "vela cluster tri pool",
                    self.cluster_tri_capacity * 4,
                );
            }
        }
        self.slots.clear();
        self.free_vertices.clear();
        self.free_indices.clear();
        self.vertex_len = 0;
        self.index_len = 0;
        #[cfg(feature = "virtual-geometry")]
        {
            self.free_clusters.clear();
            self.free_cluster_verts.clear();
            self.free_cluster_tris.clear();
            self.free_dag_vec4s.clear();
            self.free_residency.clear();
            self.streamer.clear();
            self.cluster_len = 0;
            self.cluster_vert_len = 0;
            self.cluster_tri_len = 0;
            self.dag_vec4_len = 0;
            self.residency_len = 0;
        }
        self.generation += 1;
        for (g, slot) in live {
            if slot.index_count > 0 {
                let pose = poses
                    .as_mut()
                    .filter(|_| g.deformable())
                    .map(|(encoder, buffer)| (encoder, &*buffer, slot.base_vertex));
                self.write_base_from(device, queue, &g, pose)?;
                #[cfg(all(feature = "gpu-skinning", feature = "post"))]
                if let Some(next) = self.slots.get_mut(&g.key()) {
                    next.deformation = slot.deformation;
                }
            }
            if slot.dag_group_count > 0 {
                self.write(device, queue, &g)?;
            }
        }
        if let Some((encoder, _)) = poses {
            queue.submit([encoder.finish()]);
        }
        Ok(())
    }
}

#[path = "gpu_pool_repack.rs"]
pub mod repack;
