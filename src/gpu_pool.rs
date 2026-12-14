//! Shared GPU buffers of the mesh path: one vertex and one index pool for every
//! geometry, and the persistent instance buffer that mirrors an [`InstanceTable`].
//! All three are also `STORAGE` buffers, so compute and vertex shaders can read them.
use super::{BufferTooLarge, w};
use crate::{
    geometry::{Data, Geometry, Vertex},
    store::KeyMap,
    view::{Instance, InstanceTable},
};
use std::sync::{Arc, Weak};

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
}

/// Every uploaded geometry in two buffers. A draw is a range of `indices` plus a
/// base vertex, so a pass binds the pool once. `vertices` holds [`Vertex`] records
/// (six `f32`: position, normal); `indices` holds `u32` relative to the base vertex.
pub struct GeometryPool {
    pub vertices: w::Buffer,
    pub indices: w::Buffer,
    /// Capacities and bump cursors, in vertices and indices.
    pub vertex_capacity: u64,
    pub index_capacity: u64,
    pub vertex_len: u64,
    pub index_len: u64,
    /// By [`Geometry::key`].
    pub slots: KeyMap<Slot>,
    /// Incremented whenever the buffers are replaced or the slots move.
    pub generation: u64,
}
impl GeometryPool {
    pub const VERTEX_BYTES: u64 = size_of::<Vertex>() as u64;
    pub fn new(device: &w::Device) -> Self {
        Self::with_capacity(device, 4096, 16_384)
    }
    pub fn with_capacity(device: &w::Device, vertices: u64, indices: u64) -> Self {
        let (vertex_capacity, index_capacity) = (vertices.max(1), indices.max(1));
        Self {
            vertices: Self::vertex_buffer(device, vertex_capacity),
            indices: Self::index_buffer(device, index_capacity),
            vertex_capacity,
            index_capacity,
            vertex_len: 0,
            index_len: 0,
            slots: KeyMap::default(),
            generation: 0,
        }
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
    /// The slot of a live pooled geometry.
    pub fn slot(&self, key: usize) -> Option<&Slot> {
        self.slots.get(&key)
    }
    /// Forget geometries whose last owner is gone. Their space returns on the next repack.
    pub fn release_dead(&mut self) {
        self.slots.retain(|_, slot| slot.owner.strong_count() > 0);
    }
    /// Upload a geometry once. Repacks the pool, growing it if needed, when the
    /// free tail is too short; that moves other slots and increments `generation`.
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
        let (vertices, indices) = (g.vertices().len() as u64, g.indices().len() as u64);
        if self.vertex_len + vertices > self.vertex_capacity
            || self.index_len + indices > self.index_capacity
        {
            self.repack(device, queue, vertices, indices)?;
        }
        self.write(queue, g);
        Ok(())
    }
    /// Append at the bump cursors. The caller has made room.
    pub fn write(&mut self, queue: &w::Queue, g: &Geometry) {
        queue.write_buffer(
            &self.vertices,
            self.vertex_len * Self::VERTEX_BYTES,
            bytemuck::cast_slice(g.vertices()),
        );
        queue.write_buffer(
            &self.indices,
            self.index_len * 4,
            bytemuck::cast_slice(g.indices()),
        );
        self.slots.insert(
            g.key(),
            Slot {
                owner: Arc::downgrade(&g.0),
                base_vertex: self.vertex_len as u32,
                first_index: self.index_len as u32,
                vertex_count: g.vertices().len() as u32,
                index_count: g.indices().len() as u32,
            },
        );
        self.vertex_len += g.vertices().len() as u64;
        self.index_len += g.indices().len() as u64;
    }
    /// Rewrite every live geometry from the start, leaving room for `vertices`
    /// and `indices` more. Buffers are replaced only when that needs more capacity.
    pub fn repack(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        vertices: u64,
        indices: u64,
    ) -> Result<(), BufferTooLarge> {
        let live: Vec<Geometry> = self
            .slots
            .values()
            .filter_map(|slot| slot.owner.upgrade().map(Geometry))
            .collect();
        let need_vertices = vertices + live.iter().map(|g| g.vertices().len() as u64).sum::<u64>();
        let need_indices = indices + live.iter().map(|g| g.indices().len() as u64).sum::<u64>();
        let limit = device.limits().max_buffer_size;
        for required in [need_vertices * Self::VERTEX_BYTES, need_indices * 4] {
            if required > limit || need_vertices > u64::from(u32::MAX) {
                return Err(BufferTooLarge { required, limit });
            }
        }
        if need_vertices > self.vertex_capacity {
            self.vertex_capacity = need_vertices
                .next_power_of_two()
                .min(limit / Self::VERTEX_BYTES);
            self.vertices = Self::vertex_buffer(device, self.vertex_capacity);
        }
        if need_indices > self.index_capacity {
            self.index_capacity = need_indices.next_power_of_two().min(limit / 4);
            self.indices = Self::index_buffer(device, self.index_capacity);
        }
        self.slots.clear();
        (self.vertex_len, self.index_len) = (0, 0);
        self.generation += 1;
        for g in &live {
            self.write(queue, g);
        }
        Ok(())
    }
}

/// Rows between two dirty runs that are cheaper to rewrite than to split the upload.
pub const MERGE_GAP: u32 = 32;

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
    /// Sorted dirty rows: upload scratch.
    pub rows: Vec<u32>,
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
            rows: Vec::new(),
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
            let limits = device.limits();
            let limit = limits
                .max_buffer_size
                .min(limits.max_storage_buffer_binding_size);
            if rows * Self::BYTES > limit {
                return Err(BufferTooLarge {
                    required: rows * Self::BYTES,
                    limit,
                });
            }
            self.capacity = rows.next_power_of_two().min(limit / Self::BYTES);
            self.buffer = Self::storage(device, self.capacity);
            self.generation += 1;
            full = true;
        }
        self.uploaded_bytes = 0;
        if full || table.dirty.len() * 2 > table.instances.len() {
            self.write(queue, table, 0, table.instances.len());
        } else if table.version != self.version {
            self.rows.clear();
            self.rows.extend_from_slice(&table.dirty);
            self.rows.sort_unstable();
            let mut run: Option<(u32, u32)> = None;
            for i in 0..self.rows.len() {
                let row = self.rows[i];
                run = match run {
                    Some((first, last)) if row <= last + MERGE_GAP => Some((first, last.max(row))),
                    Some((first, last)) => {
                        self.write(queue, table, first as usize, last as usize + 1);
                        Some((row, row))
                    }
                    None => Some((row, row)),
                };
            }
            if let Some((first, last)) = run {
                self.write(queue, table, first as usize, last as usize + 1);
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

/// Optional features Vela uses when the adapter has them: pass timing today,
/// indirect draws and 64-bit visibility atomics for GPU-driven geometry.
pub const OPTIONAL_FEATURES: w::Features = w::Features::TIMESTAMP_QUERY
    .union(w::Features::INDIRECT_FIRST_INSTANCE)
    .union(w::Features::MULTI_DRAW_INDIRECT_COUNT)
    .union(w::Features::SHADER_INT64)
    .union(w::Features::SHADER_INT64_ATOMIC_MIN_MAX);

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
