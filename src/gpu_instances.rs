//! Persistent GPU instance storage buffer mirroring [`InstanceTable`], shared
//! [`GpuScene`] resource owner, and device creation helpers.

use super::{BufferTooLarge, GeometryPool, w};
use crate::view::{Instance, InstanceTable};
use std::sync::{Arc, Mutex, MutexGuard};

/// Rows between two dirty runs that are cheaper to rewrite than to split into another `write_buffer`.
pub const MERGE_GAP: u32 = 64;

/// Legacy threshold constant kept public for compatibility; sparse uploads now decide
/// coalescing by write-amplification ratio rather than a fixed 24-run cliff.
pub const MAX_UPLOAD_RUNS: usize = 24;

/// Sparse run count above which a 4x write-amplification collapse is preferred over
/// thousands of individual `queue.write_buffer` submissions.
pub const MAX_SPARSE_RUNS: usize = 1024;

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
            runs: Vec::with_capacity(64),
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
            self.rows.dedup();
            self.runs.clear();
            let mut cur: Option<(u32, u32)> = None;
            let mut run_rows = 0u64;
            for &row in &self.rows {
                cur = match cur {
                    Some((first, last)) if row <= last.saturating_add(MERGE_GAP) => {
                        Some((first, last.max(row)))
                    }
                    Some((first, last)) => {
                        run_rows += u64::from(last - first) + 1;
                        self.runs.push((first, last));
                        Some((row, row))
                    }
                    None => Some((row, row)),
                };
            }
            if let Some((first, last)) = cur {
                run_rows += u64::from(last - first) + 1;
                self.runs.push((first, last));
            }
            if let (Some(&(first, _)), Some(&(_, last))) = (self.runs.first(), self.runs.last()) {
                let span_rows = u64::from(last - first) + 1;
                let coalesce_all = self.runs.len() > 1
                    && (run_rows.saturating_mul(2) >= span_rows
                        || (self.runs.len() > MAX_SPARSE_RUNS
                            && run_rows.saturating_mul(4) >= span_rows));
                if coalesce_all {
                    self.write(queue, table, first as usize, last as usize + 1);
                } else {
                    for idx in 0..self.runs.len() {
                        let (a, b) = self.runs[idx];
                        self.write(queue, table, a as usize, b as usize + 1);
                    }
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
