//! Shared GPU buffers of the mesh path: one vertex, index, and virtual-cluster pool
//! for every geometry, and the persistent instance buffer that mirrors an [`InstanceTable`].
//! All pool buffers are `STORAGE` buffers so compute and virtual-pulling vertex shaders
//! can read them directly.

#[path = "gpu_pool_dag.rs"]
pub mod dag_pool;
pub use dag_pool::*;

use super::{BufferTooLarge, w};
use crate::{
    geometry::{Data, Geometry, Vertex},
    simd,
    store::KeyMap,
    streaming::{StreamingPolicy, VirtualStreamer},
    view::{Instance, InstanceTable},
};
use std::sync::{Arc, Mutex, MutexGuard, Weak};

/// GPU-side metadata for one virtual cluster (`48 bytes`, aligned to 16 B).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuClusterMeta {
    /// Local AABB center (`xyz`) and conservative tight radius around that center (`w`).
    pub center_radius: [f32; 4],
    /// Conservative ceil-rounded `f16` half-extents `(hx, hy)` packed via `pack2x16float`.
    pub half_xy_f16: u32,
    /// `[0..15]`: ceil-rounded `f16` `hz`; `[16..23]`: `tri_count` (`1..=128`); `[24..31]`: flags.
    pub half_z_tris_flags: u32,
    /// Offset into [`GeometryPool::cluster_verts`] (stores global pool vertex indices).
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

/// Sorted, coalescing range free-list `[start, len]` for sub-allocating pool slots without repacks.
#[derive(Default, Clone, Debug)]
pub struct RangeFreeList {
    pub ranges: Vec<[u64; 2]>,
}

impl RangeFreeList {
    pub fn clear(&mut self) {
        self.ranges.clear();
    }

    /// Allocate `len` elements via first-fit, returning the start offset.
    pub fn alloc(&mut self, len: u64) -> Option<u64> {
        if len == 0 {
            return Some(0);
        }
        for i in 0..self.ranges.len() {
            let [start, avail] = self.ranges[i];
            if avail >= len {
                if avail == len {
                    self.ranges.remove(i);
                } else {
                    self.ranges[i] = [start + len, avail - len];
                }
                return Some(start);
            }
        }
        None
    }

    /// Return `[start, start + len)` and coalesce adjacent free intervals.
    pub fn free(&mut self, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let pos = self.ranges.partition_point(|r| r[0] < start);
        self.ranges.insert(pos, [start, len]);
        if pos + 1 < self.ranges.len() {
            let [a_s, a_l] = self.ranges[pos];
            let [b_s, b_l] = self.ranges[pos + 1];
            if a_s + a_l == b_s {
                self.ranges[pos] = [a_s, a_l + b_l];
                self.ranges.remove(pos + 1);
            }
        }
        if pos > 0 {
            let [p_s, p_l] = self.ranges[pos - 1];
            let [c_s, c_l] = self.ranges[pos];
            if p_s + p_l == c_s {
                self.ranges[pos - 1] = [p_s, p_l + c_l];
                self.ranges.remove(pos);
            }
        }
    }

    /// Reclaim trailing free interval directly into the bump cursor `cursor`.
    pub fn trim_tail(&mut self, cursor: &mut u64) {
        while let Some(&[start, len]) = self.ranges.last() {
            if start + len == *cursor {
                *cursor = start;
                self.ranges.pop();
            } else {
                break;
            }
        }
    }
}

/// Where one geometry lives in the pool.
#[derive(Clone, Debug)]
pub struct Slot {
    /// Keeps the allocation behind the key from being reused while pooled.
    pub owner: Weak<Data>,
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
    pub indices: w::Buffer,
    pub clusters: w::Buffer,
    pub cluster_verts: w::Buffer,
    pub cluster_tris: w::Buffer,
    /// Stage 3/4 DAG macro-BVH tiles & group descriptors (`vec4u` stream).
    pub dag_hierarchy: w::Buffer,
    /// Stage 4 32-bit group residency + GPU `atomicMax` streaming request table.
    pub group_residency: w::Buffer,
    /// Capacities and bump cursors, in elements.
    pub vertex_capacity: u64,
    pub index_capacity: u64,
    pub cluster_capacity: u64,
    pub cluster_vert_capacity: u64,
    pub cluster_tri_capacity: u64,
    pub dag_vec4_capacity: u64,
    pub residency_capacity: u64,
    pub vertex_len: u64,
    pub index_len: u64,
    pub cluster_len: u64,
    pub cluster_vert_len: u64,
    pub cluster_tri_len: u64,
    pub dag_vec4_len: u64,
    pub residency_len: u64,
    /// Coalescing free-lists allowing hole reuse without full pool repacks.
    pub free_vertices: RangeFreeList,
    pub free_indices: RangeFreeList,
    pub free_clusters: RangeFreeList,
    pub free_cluster_verts: RangeFreeList,
    pub free_cluster_tris: RangeFreeList,
    pub free_dag_vec4s: RangeFreeList,
    pub free_residency: RangeFreeList,
    /// Stage 4 LOD streaming policy, per-frame streamer, and slab byte cap.
    pub policy: StreamingPolicy,
    pub max_slab_bytes: u64,
    pub streamer: VirtualStreamer,
    /// By [`Geometry::key`].
    pub slots: KeyMap<Slot>,
    /// Incremented whenever any pool buffer is replaced or live slots move.
    pub generation: u64,
    /// Reusable scratch staging buffers for cluster uploads.
    pub scratch_meta: Vec<GpuClusterMeta>,
    pub scratch_verts: Vec<u32>,
}

impl GeometryPool {
    pub const VERTEX_BYTES: u64 = size_of::<Vertex>() as u64;
    pub const CLUSTER_BYTES: u64 = size_of::<GpuClusterMeta>() as u64;

    pub fn new(device: &w::Device) -> Self {
        Self::with_capacity(device, 4096, 16_384)
    }

    pub fn with_capacity(device: &w::Device, vertices: u64, indices: u64) -> Self {
        let (vertex_capacity, index_capacity) = (vertices.max(1), indices.max(1));
        let (cluster_capacity, cluster_vert_capacity, cluster_tri_capacity) = (256, 4096, 4096);
        let (dag_vec4_capacity, residency_capacity) = (256, 256);
        let max_slab_bytes = Self::storage_limit(device);
        Self {
            vertices: Self::vertex_buffer(device, vertex_capacity),
            indices: Self::index_buffer(device, index_capacity),
            clusters: Self::storage_buffer(
                device,
                "vela cluster meta pool",
                cluster_capacity * Self::CLUSTER_BYTES,
            ),
            cluster_verts: Self::storage_buffer(
                device,
                "vela cluster vert pool",
                cluster_vert_capacity * 4,
            ),
            cluster_tris: Self::storage_buffer(
                device,
                "vela cluster tri pool",
                cluster_tri_capacity * 4,
            ),
            dag_hierarchy: Self::storage_buffer(
                device,
                "vela dag hierarchy",
                dag_vec4_capacity * 16,
            ),
            group_residency: Self::storage_buffer(
                device,
                "vela group residency",
                residency_capacity * 4,
            ),
            vertex_capacity,
            index_capacity,
            cluster_capacity,
            cluster_vert_capacity,
            cluster_tri_capacity,
            dag_vec4_capacity,
            residency_capacity,
            vertex_len: 0,
            index_len: 0,
            cluster_len: 0,
            cluster_vert_len: 0,
            cluster_tri_len: 0,
            dag_vec4_len: 0,
            residency_len: 0,
            free_vertices: RangeFreeList::default(),
            free_indices: RangeFreeList::default(),
            free_clusters: RangeFreeList::default(),
            free_cluster_verts: RangeFreeList::default(),
            free_cluster_tris: RangeFreeList::default(),
            free_dag_vec4s: RangeFreeList::default(),
            free_residency: RangeFreeList::default(),
            policy: StreamingPolicy::Immediate,
            max_slab_bytes,
            streamer: VirtualStreamer::new(),
            slots: KeyMap::default(),
            generation: 0,
            scratch_meta: Vec::new(),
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
            usage: w::BufferUsages::VERTEX | w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn index_buffer(device: &w::Device, capacity: u64) -> w::Buffer {
        device.create_buffer(&w::BufferDescriptor {
            label: Some("vela index pool"),
            size: capacity * 4,
            usage: w::BufferUsages::INDEX | w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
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
            self.free_vertices
                .free(u64::from(slot.base_vertex), u64::from(slot.vertex_count));
            self.free_indices
                .free(u64::from(slot.first_index), u64::from(slot.index_count));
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
                let total_vec4s = u64::from(slot.dag_tile_count) * u64::from(GPU_DAG_TILE_VEC4S)
                    + u64::from(slot.dag_group_count) * u64::from(GPU_DAG_GROUP_VEC4S);
                self.free_dag_vec4s
                    .free(u64::from(slot.dag_tile_offset), total_vec4s);
                self.free_residency.free(
                    u64::from(slot.residency_offset),
                    u64::from(slot.dag_group_count),
                );
            }
            freed_any = true;
            false
        });
        // Release resident group ranges of dead streamed DAG assets.
        let mut i = 0usize;
        while i < self.streamer.assets.len() {
            if self.streamer.assets[i].owner.strong_count() > 0 {
                i += 1;
                continue;
            }
            let dead = self.streamer.assets.swap_remove(i);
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
                self.streamer.resident_bytes =
                    self.streamer.resident_bytes.saturating_sub(a.payload_bytes);
                freed_any = true;
            }
        }
        if freed_any {
            self.free_vertices.trim_tail(&mut self.vertex_len);
            self.free_indices.trim_tail(&mut self.index_len);
            self.free_clusters.trim_tail(&mut self.cluster_len);
            self.free_cluster_verts
                .trim_tail(&mut self.cluster_vert_len);
            self.free_cluster_tris.trim_tail(&mut self.cluster_tri_len);
            self.free_dag_vec4s.trim_tail(&mut self.dag_vec4_len);
            self.free_residency.trim_tail(&mut self.residency_len);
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

    /// Upload a geometry once. Tries free-list hole reuse and bump allocation before repacking.
    pub fn ensure(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        g: &Geometry,
    ) -> Result<(), BufferTooLarge> {
        let key = g.key();
        if self
            .slots
            .get(&key)
            .is_some_and(|slot| slot.owner.strong_count() > 0)
        {
            return Ok(());
        }
        let (v_need, i_need) = (g.vertices().len() as u64, g.indices().len() as u64);
        let has_dag = g.dag().is_some();
        let (c_need, cv_need, ct_need) = if has_dag {
            (0, 0, 0)
        } else {
            g.clusters().map_or((0, 0, 0), |c| {
                (
                    c.gpu_clusters.len() as u64,
                    c.local_verts.len() as u64,
                    c.local_tris.len() as u64,
                )
            })
        };

        let can_fit = |free: &RangeFreeList, cursor: u64, cap: u64, len: u64| {
            len == 0 || cursor + len <= cap || free.ranges.iter().any(|&[_, avail]| avail >= len)
        };
        if !can_fit(
            &self.free_vertices,
            self.vertex_len,
            self.vertex_capacity,
            v_need,
        ) || !can_fit(
            &self.free_indices,
            self.index_len,
            self.index_capacity,
            i_need,
        ) || !can_fit(
            &self.free_clusters,
            self.cluster_len,
            self.cluster_capacity,
            c_need,
        ) || !can_fit(
            &self.free_cluster_verts,
            self.cluster_vert_len,
            self.cluster_vert_capacity,
            cv_need,
        ) || !can_fit(
            &self.free_cluster_tris,
            self.cluster_tri_len,
            self.cluster_tri_capacity,
            ct_need,
        ) {
            self.repack(device, queue, [v_need, i_need, c_need, cv_need, ct_need])?;
        }
        self.write(device, queue, g)?;
        Ok(())
    }

    /// Allocate ranges (free-list first, then bump cursor) and write one geometry.
    pub fn write(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        g: &Geometry,
    ) -> Result<(), BufferTooLarge> {
        let v_len = g.vertices().len() as u64;
        let i_len = g.indices().len() as u64;
        let base_vertex = Self::alloc_range(
            &mut self.free_vertices,
            &mut self.vertex_len,
            self.vertex_capacity,
            v_len,
        )
        .unwrap_or(self.vertex_len);
        let first_index = Self::alloc_range(
            &mut self.free_indices,
            &mut self.index_len,
            self.index_capacity,
            i_len,
        )
        .unwrap_or(self.index_len);

        queue.write_buffer(
            &self.vertices,
            base_vertex * Self::VERTEX_BYTES,
            bytemuck::cast_slice(g.vertices()),
        );
        queue.write_buffer(
            &self.indices,
            first_index * 4,
            bytemuck::cast_slice(g.indices()),
        );

        let (mut c_off, mut c_cnt, mut cv_off, mut cv_cnt, mut ct_off, mut ct_cnt) =
            (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
        if let Some(clusters) = g.clusters()
            && clusters.dag.is_none()
            && !clusters.gpu_clusters.is_empty()
        {
            let cn = clusters.gpu_clusters.len() as u64;
            let cvn = clusters.local_verts.len() as u64;
            let ctn = clusters.local_tris.len() as u64;
            let co = Self::alloc_range(
                &mut self.free_clusters,
                &mut self.cluster_len,
                self.cluster_capacity,
                cn,
            )
            .unwrap_or(self.cluster_len);
            let cvo = Self::alloc_range(
                &mut self.free_cluster_verts,
                &mut self.cluster_vert_len,
                self.cluster_vert_capacity,
                cvn,
            )
            .unwrap_or(self.cluster_vert_len);
            let cto = Self::alloc_range(
                &mut self.free_cluster_tris,
                &mut self.cluster_tri_len,
                self.cluster_tri_capacity,
                ctn,
            )
            .unwrap_or(self.cluster_tri_len);

            self.scratch_meta.clear();
            self.scratch_meta.reserve(clusters.gpu_clusters.len());
            for desc in &clusters.gpu_clusters {
                let hx = u32::from(simd::f32_to_f16_ceil(desc.half[0]));
                let hy = u32::from(simd::f32_to_f16_ceil(desc.half[1]));
                let hz = u32::from(simd::f32_to_f16_ceil(desc.half[2]));
                let tris = desc.tri_count.min(128);
                self.scratch_meta.push(GpuClusterMeta {
                    center_radius: [desc.center[0], desc.center[1], desc.center[2], desc.radius],
                    half_xy_f16: hx | (hy << 16),
                    half_z_tris_flags: hz | (tris << 16),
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

        let mut slot = Slot {
            owner: Arc::downgrade(&g.0),
            base_vertex: base_vertex as u32,
            first_index: first_index as u32,
            vertex_count: v_len as u32,
            index_count: i_len as u32,
            cluster_offset: c_off,
            cluster_count: c_cnt,
            cluster_vert_offset: cv_off,
            cluster_vert_count: cv_cnt,
            cluster_tri_offset: ct_off,
            cluster_tri_count: ct_cnt,
            dag_tile_offset: 0,
            dag_tile_count: 0,
            dag_group_offset: 0,
            dag_group_count: 0,
            residency_offset: 0,
            root_cluster_global: 0,
            dag_leaf_clusters: 0,
            dag_leaf_tris: 0,
        };
        if let Some(clusters) = g.clusters()
            && let Some(dag) = &clusters.dag
        {
            self.upload_dag_for_slot(device, queue, g, dag, &mut slot)?;
        }
        self.slots.insert(g.key(), slot);
        Ok(())
    }

    /// Compact all live geometries from offset 0, growing any buffer whose capacity is exceeded.
    pub fn repack(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        extra: [u64; 5],
    ) -> Result<(), BufferTooLarge> {
        let live: Vec<Geometry> = self
            .slots
            .values()
            .filter_map(|slot| slot.owner.upgrade().map(Geometry))
            .collect();
        let mut need = extra;
        for g in &live {
            need[0] += g.vertices().len() as u64;
            need[1] += g.indices().len() as u64;
            if let Some(c) = g.clusters()
                && c.dag.is_none()
            {
                need[2] += c.gpu_clusters.len() as u64;
                need[3] += c.local_verts.len() as u64;
                need[4] += c.local_tris.len() as u64;
            }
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
        if need[0] > self.vertex_capacity {
            self.vertex_capacity = grow(need[0], Self::VERTEX_BYTES);
            self.vertices = Self::vertex_buffer(device, self.vertex_capacity);
        }
        if need[1] > self.index_capacity {
            self.index_capacity = grow(need[1], 4);
            self.indices = Self::index_buffer(device, self.index_capacity);
        }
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
        self.slots.clear();
        self.free_vertices.clear();
        self.free_indices.clear();
        self.free_clusters.clear();
        self.free_cluster_verts.clear();
        self.free_cluster_tris.clear();
        self.free_dag_vec4s.clear();
        self.free_residency.clear();
        self.streamer.clear();
        self.vertex_len = 0;
        self.index_len = 0;
        self.cluster_len = 0;
        self.cluster_vert_len = 0;
        self.cluster_tri_len = 0;
        self.dag_vec4_len = 0;
        self.residency_len = 0;
        self.generation += 1;
        for g in &live {
            self.write(device, queue, g)?;
        }
        Ok(())
    }
}

/// Rows between two dirty runs that are cheaper to rewrite than to split into another `write_buffer`.
pub const MERGE_GAP: u32 = 64;

/// Maximum disjoint `write_buffer` calls per frame before coalescing to one spanning upload.
pub const MAX_UPLOAD_RUNS: usize = 24;

/// GPU mirror of [`InstanceTable::instances`]: record `i` is the [`Instance`] of
/// mesh row `i`. Draw streams carry rows, not instances; a frame uploads only the
/// rows the table rewrote since the previous upload.
pub struct InstanceBuffer {
    pub buffer: w::Buffer,
    /// Capacity in records.
    pub capacity: u64,
    /// Incremented whenever `buffer` is replaced: rebuild bind groups that hold it.
    pub generation: u64,
    /// Identity and state of the table at the last upload.
    pub table_id: u32,
    pub scene_id: u32,
    pub version: u64,
    pub rebuilds: u64,
    /// Bytes written by the last upload.
    pub uploaded_bytes: u64,
    /// Sorted dirty rows and coalesced runs: upload scratch.
    pub rows: Vec<u32>,
    pub runs: Vec<(u32, u32)>,
}

impl InstanceBuffer {
    pub const BYTES: u64 = size_of::<Instance>() as u64;

    pub fn new(device: &w::Device) -> Self {
        Self {
            buffer: Self::storage(device, 1024),
            capacity: 1024,
            generation: 0,
            table_id: 0,
            scene_id: 0,
            version: 0,
            rebuilds: 0,
            uploaded_bytes: 0,
            rows: Vec::with_capacity(1024),
            runs: Vec::with_capacity(MAX_UPLOAD_RUNS + 1),
        }
    }

    pub fn storage(device: &w::Device, capacity: u64) -> w::Buffer {
        device.create_buffer(&w::BufferDescriptor {
            label: Some("vela instances"),
            size: capacity * Self::BYTES,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Bring the buffer up to date with `table`.
    pub fn upload(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        table: &InstanceTable,
    ) -> Result<(), BufferTooLarge> {
        let rows = table.instances.len() as u64;
        let mut full = self.table_id != table.id
            || self.scene_id != table.scene_id
            || self.rebuilds != table.rebuilds
            || table.version.wrapping_sub(self.version) > 1;
        if rows > self.capacity {
            let limit = GeometryPool::storage_limit(device);
            if rows * Self::BYTES > limit {
                return Err(BufferTooLarge {
                    required: rows * Self::BYTES,
                    limit,
                });
            }
            self.capacity = rows
                .checked_next_power_of_two()
                .unwrap_or(limit / Self::BYTES)
                .min(limit / Self::BYTES);
            self.buffer = Self::storage(device, self.capacity);
            self.generation += 1;
            full = true;
        }
        self.uploaded_bytes = 0;
        if full || table.dirty.len() * 2 > table.instances.len() {
            self.write(queue, table, 0, table.instances.len());
        } else if table.version != self.version && !table.dirty.is_empty() {
            self.rows.clear();
            self.rows.extend_from_slice(&table.dirty);
            self.rows.sort_unstable();
            self.runs.clear();
            let mut cur: Option<(u32, u32)> = None;
            let mut too_many = false;
            for &row in &self.rows {
                cur = match cur {
                    Some((first, last)) if row <= last.saturating_add(MERGE_GAP) => {
                        Some((first, last.max(row)))
                    }
                    Some(span) => {
                        self.runs.push(span);
                        if self.runs.len() >= MAX_UPLOAD_RUNS {
                            too_many = true;
                            break;
                        }
                        Some((row, row))
                    }
                    None => Some((row, row)),
                };
            }
            if too_many {
                if let (Some(&first), Some(&last)) = (self.rows.first(), self.rows.last()) {
                    self.write(queue, table, first as usize, last as usize + 1);
                }
            } else {
                if let Some(span) = cur {
                    self.runs.push(span);
                }
                for idx in 0..self.runs.len() {
                    let (first, last) = self.runs[idx];
                    self.write(queue, table, first as usize, last as usize + 1);
                }
            }
        }
        (self.table_id, self.scene_id) = (table.id, table.scene_id);
        (self.version, self.rebuilds) = (table.version, table.rebuilds);
        Ok(())
    }

    /// Write the records `first..end`, clamped to the table.
    pub fn write(&mut self, queue: &w::Queue, table: &InstanceTable, first: usize, end: usize) {
        let end = end.min(table.instances.len());
        let Some(records) = table.instances.get(first..end) else {
            return;
        };
        let bytes: &[u8] = bytemuck::cast_slice(records);
        queue.write_buffer(&self.buffer, first as u64 * Self::BYTES, bytes);
        self.uploaded_bytes += bytes.len() as u64;
    }
}

/// Shared GPU resource owner uniting [`GeometryPool`] and [`InstanceBuffer`] so
/// `gpu::Renderer` and `lighting::LightingPipeline` upload geometry and instances once.
pub struct GpuScene {
    pub pool: GeometryPool,
    pub instances: InstanceBuffer,
}

impl GpuScene {
    pub fn new(device: &w::Device) -> Self {
        Self {
            pool: GeometryPool::new(device),
            instances: InstanceBuffer::new(device),
        }
    }

    pub fn shared(device: &w::Device) -> SharedGpuScene {
        Arc::new(Mutex::new(Self::new(device)))
    }
}

/// Thread-safe handle to a [`GpuScene`] shared across renderers.
pub type SharedGpuScene = Arc<Mutex<GpuScene>>;

/// Acquire a [`GpuScene`] lock without panicking on poisoned mutex state.
#[inline]
pub fn lock_scene(scene: &SharedGpuScene) -> MutexGuard<'_, GpuScene> {
    scene
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Optional features actively used by Vela when the adapter offers them:
/// GPU pass timing and indirect `first_instance` batching.
pub const OPTIONAL_FEATURES: w::Features =
    w::Features::TIMESTAMP_QUERY.union(w::Features::INDIRECT_FIRST_INSTANCE);

/// A device descriptor for Vela: every [`OPTIONAL_FEATURES`] the adapter offers,
/// and the adapter's own buffer and storage-binding size limits instead of the
/// 256 MiB and 128 MiB defaults, so large geometry pools and instance buffers fit.
pub fn device_descriptor(adapter: &w::Adapter) -> w::DeviceDescriptor<'static> {
    let offered = adapter.limits();
    w::DeviceDescriptor {
        label: Some("vela device"),
        required_features: adapter.features() & OPTIONAL_FEATURES,
        required_limits: w::Limits {
            max_buffer_size: offered.max_buffer_size,
            max_storage_buffer_binding_size: offered.max_storage_buffer_binding_size,
            ..w::Limits::default()
        },
        ..Default::default()
    }
}

/// Request a device with [`device_descriptor`].
pub async fn request_device(
    adapter: &w::Adapter,
) -> Result<(w::Device, w::Queue), w::RequestDeviceError> {
    adapter.request_device(&device_descriptor(adapter)).await
}
