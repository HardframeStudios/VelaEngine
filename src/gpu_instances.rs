//! Persistent GPU instance storage buffer mirroring [`InstanceTable`], hybrid
//! contiguous-blit + GPU compute scatter uploader for sparse edits, shared
//! [`GpuScene`] resource owner, and device creation helpers.

use super::{BufferTooLarge, GeometryPool, w};
use crate::view::{Instance, InstanceTable};
use std::sync::{Arc, Mutex, MutexGuard};

/// Compiled WESL compute shader scattering sparse `Instance` updates on the GPU.
pub const INSTANCE_SCATTER_SHADER: &str =
    include_str!(concat!(env!("OUT_DIR"), "/instance_scatter.wgsl"));

/// Rows between two dirty runs that are cheaper to rewrite than to split into another `write_buffer`.
pub const MERGE_GAP: u32 = 64;

/// Maximum disjoint `queue.write_buffer` calls per frame before switching to GPU scatter
/// (in [`InstanceBuffer::upload_scattered`]) or spanning coalesce (in [`InstanceBuffer::upload`]).
pub const MAX_UPLOAD_RUNS: usize = 24;

/// Minimum contiguous run length written directly via `queue.write_buffer` during hybrid scatter.
pub const LARGE_RUN_ROWS: u32 = 64;

/// One 96-byte (6 x `vec4u`) GPU scatter record: destination row index plus packed [`Instance`].
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuScatterItem {
    pub header: [u32; 4],
    pub instance: Instance,
}

const _: () = assert!(size_of::<GpuScatterItem>() == 96);

/// Lazy GPU compute state for scattering > [`MAX_UPLOAD_RUNS`] sparse instance updates
/// in a single staging `queue.write_buffer` + single compute dispatch.
pub struct InstanceScatterState {
    pub pipeline: w::ComputePipeline,
    pub bgl: w::BindGroupLayout,
    pub staging: w::Buffer,
    /// Capacity in [`GpuScatterItem`] records (excluding the 16-byte header).
    pub staging_capacity: u32,
    pub bg: Option<w::BindGroup>,
    pub bound_dst_gen: u64,
    pub scratch: Vec<u8>,
    pub pending_count: u32,
}

impl InstanceScatterState {
    pub const HEADER_BYTES: u64 = 16;
    pub const ITEM_BYTES: u64 = size_of::<GpuScatterItem>() as u64;

    pub fn new(device: &w::Device) -> Self {
        let module = device.create_shader_module(w::ShaderModuleDescriptor {
            label: Some("vela instance scatter"),
            source: w::ShaderSource::Wgsl(INSTANCE_SCATTER_SHADER.into()),
        });
        let bgl = device.create_bind_group_layout(&w::BindGroupLayoutDescriptor {
            label: Some("vela instance scatter bgl"),
            entries: &[
                w::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: w::ShaderStages::COMPUTE,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                w::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: w::ShaderStages::COMPUTE,
                    ty: w::BindingType::Buffer {
                        ty: w::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&w::PipelineLayoutDescriptor {
            label: Some("vela instance scatter layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&w::ComputePipelineDescriptor {
            label: Some("vela instance scatter pipeline"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("scatter"),
            compilation_options: Default::default(),
            cache: None,
        });
        let initial_cap = 256u32;
        let staging = Self::create_staging(device, initial_cap);
        Self {
            pipeline,
            bgl,
            staging,
            staging_capacity: initial_cap,
            bg: None,
            bound_dst_gen: u64::MAX,
            scratch: Vec::with_capacity(
                Self::HEADER_BYTES as usize + initial_cap as usize * Self::ITEM_BYTES as usize,
            ),
            pending_count: 0,
        }
    }

    pub fn create_staging(device: &w::Device, capacity: u32) -> w::Buffer {
        device.create_buffer(&w::BufferDescriptor {
            label: Some("vela instance scatter staging"),
            size: Self::HEADER_BYTES + u64::from(capacity.max(1)) * Self::ITEM_BYTES,
            usage: w::BufferUsages::STORAGE | w::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }
}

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
    /// Lazy GPU scatter state used by [`InstanceBuffer::upload_scattered`] + [`InstanceBuffer::flush_scatter`].
    pub scatter: Option<InstanceScatterState>,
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
            scatter: None,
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

    /// Bring the buffer up to date with `table` using direct `queue.write_buffer` calls only
    /// (safe for callers that open their own `RenderPass` without calling [`Self::flush_scatter`]).
    pub fn upload(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        table: &InstanceTable,
    ) -> Result<(), BufferTooLarge> {
        self.upload_impl(device, queue, table, false)
    }

    /// Bring the buffer up to date with `table`, using hybrid contiguous `queue.write_buffer`
    /// plus a single GPU compute scatter pass when > [`MAX_UPLOAD_RUNS`] sparse runs are dirty.
    /// The caller MUST invoke [`Self::flush_scatter`] on its command encoder before reading `buffer`.
    pub fn upload_scattered(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        table: &InstanceTable,
    ) -> Result<(), BufferTooLarge> {
        self.upload_impl(device, queue, table, true)
    }

    /// Encode any pending GPU scatter compute pass queued by [`Self::upload_scattered`].
    pub fn flush_scatter(&mut self, encoder: &mut w::CommandEncoder) {
        let Some(scatter) = self.scatter.as_mut() else {
            return;
        };
        if scatter.pending_count == 0 {
            return;
        }
        if let Some(bg) = &scatter.bg {
            let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                label: Some("vela instance scatter"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&scatter.pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(scatter.pending_count.div_ceil(64), 1, 1);
        }
        scatter.pending_count = 0;
    }

    pub fn upload_impl(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        table: &InstanceTable,
        allow_scatter: bool,
    ) -> Result<(), BufferTooLarge> {
        if let Some(scatter) = self.scatter.as_mut() {
            scatter.pending_count = 0;
        }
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
            #[cfg(feature = "audit-alloc")]
            let _p26 = crate::audit_probe::span(26);
            self.rows.clear();
            self.rows.extend_from_slice(&table.dirty);
            self.rows.sort_unstable();
            self.rows.dedup();
            #[cfg(feature = "audit-alloc")]
            drop(_p26);
            #[cfg(feature = "audit-alloc")]
            let _p27 = crate::audit_probe::span(27);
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
            #[cfg(feature = "audit-alloc")]
            drop(_p27);
            if let (Some(&(first, _)), Some(&(_, last))) = (self.runs.first(), self.runs.last()) {
                let span_rows = u64::from(last - first) + 1;
                if self.runs.len() <= MAX_UPLOAD_RUNS {
                    for idx in 0..self.runs.len() {
                        let (a, b) = self.runs[idx];
                        self.write(queue, table, a as usize, b as usize + 1);
                    }
                } else if !allow_scatter || run_rows.saturating_mul(2) >= span_rows {
                    self.write(queue, table, first as usize, last as usize + 1);
                } else {
                    self.upload_hybrid_scatter(device, queue, table)?;
                }
            }
        }
        (self.table_id, self.scene_id) = (table.id, table.scene_id);
        (self.version, self.rebuilds) = (table.version, table.rebuilds);
        Ok(())
    }

    /// Hybrid upload for > [`MAX_UPLOAD_RUNS`] sparse runs: contiguous runs >= [`LARGE_RUN_ROWS`]
    /// go through direct `queue.write_buffer`, while remaining scattered dirty rows are packed
    /// into one staging buffer and scattered via one GPU compute dispatch.
    pub fn upload_hybrid_scatter(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        table: &InstanceTable,
    ) -> Result<(), BufferTooLarge> {
        #[cfg(feature = "audit-alloc")]
        let _p28 = crate::audit_probe::span(28);
        #[cfg(feature = "audit-alloc")]
        if crate::audit_probe::direct_scatter() {
            return self.upload_hybrid_scatter_direct(device, queue, table);
        }
        let mut large_count = 0usize;
        let mut scatter_rows = 0u32;
        let mut row_cursor = 0usize;
        let n_rows = self.rows.len();

        let scatter = self
            .scatter
            .get_or_insert_with(|| InstanceScatterState::new(device));
        scatter.scratch.clear();
        // Reserve 16-byte header `[scatter_count, 0, 0, 0]`, patched once all items are packed.
        scatter.scratch.extend_from_slice(&[0u8; 16]);

        for idx in 0..self.runs.len() {
            let (a, b) = self.runs[idx];
            let len = b.saturating_sub(a) + 1;
            if len >= LARGE_RUN_ROWS && large_count < MAX_UPLOAD_RUNS {
                large_count += 1;
                // Advance row_cursor past rows covered by this large contiguous run.
                while row_cursor < n_rows && self.rows[row_cursor] <= b {
                    row_cursor += 1;
                }
                let end = (b as usize + 1).min(table.instances.len());
                if let Some(records) = table.instances.get(a as usize..end) {
                    let bytes: &[u8] = bytemuck::cast_slice(records);
                    queue.write_buffer(&self.buffer, u64::from(a) * Self::BYTES, bytes);
                    self.uploaded_bytes += bytes.len() as u64;
                }
            } else {
                while row_cursor < n_rows && self.rows[row_cursor] <= b {
                    let row = self.rows[row_cursor];
                    row_cursor += 1;
                    if let Some(&inst) = table.instances.get(row as usize) {
                        let item = GpuScatterItem {
                            header: [row, 0, 0, 0],
                            instance: inst,
                        };
                        scatter.scratch.extend_from_slice(bytemuck::bytes_of(&item));
                        scatter_rows += 1;
                    }
                }
            }
        }

        if scatter_rows == 0 {
            return Ok(());
        }

        let header = [scatter_rows, 0, 0, 0];
        scatter.scratch[..16].copy_from_slice(bytemuck::bytes_of(&header));

        let limit = GeometryPool::storage_limit(device);
        let needed_bytes = InstanceScatterState::HEADER_BYTES
            + u64::from(scatter_rows) * InstanceScatterState::ITEM_BYTES;
        if needed_bytes > limit {
            return Err(BufferTooLarge {
                required: needed_bytes,
                limit,
            });
        }
        let max_items = ((limit - InstanceScatterState::HEADER_BYTES)
            / InstanceScatterState::ITEM_BYTES) as u32;
        if scatter_rows > scatter.staging_capacity {
            scatter.staging_capacity = scatter_rows
                .checked_next_power_of_two()
                .unwrap_or(max_items)
                .min(max_items);
            scatter.staging =
                InstanceScatterState::create_staging(device, scatter.staging_capacity);
            scatter.bg = None;
        }
        if scatter.bg.is_none() || scatter.bound_dst_gen != self.generation {
            scatter.bg = Some(device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela instance scatter bg"),
                layout: &scatter.bgl,
                entries: &[
                    w::BindGroupEntry {
                        binding: 0,
                        resource: scatter.staging.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 1,
                        resource: self.buffer.as_entire_binding(),
                    },
                ],
            }));
            scatter.bound_dst_gen = self.generation;
        }
        #[cfg(feature = "audit-alloc")]
        drop(_p28);
        #[cfg(feature = "audit-alloc")]
        let _p29 = crate::audit_probe::span(29);
        queue.write_buffer(&scatter.staging, 0, &scatter.scratch);
        self.uploaded_bytes += scatter.scratch.len() as u64;
        scatter.pending_count = scatter_rows;
        Ok(())
    }

    /// Audit PoC (`VELA_AUDIT_DIRECT_SCATTER=1`): same output as
    /// [`Self::upload_hybrid_scatter`], but scattered items are written straight into the
    /// queue's mapped staging memory with `write_buffer_with`, skipping the `scratch` copy.
    #[cfg(feature = "audit-alloc")]
    pub fn upload_hybrid_scatter_direct(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        table: &InstanceTable,
    ) -> Result<(), BufferTooLarge> {
        let _p28 = crate::audit_probe::span(28);
        let n_rows = self.rows.len();
        // Pass 1: large runs go out directly; count the rows left for the scatter.
        let (mut large_count, mut scatter_rows, mut row_cursor) = (0usize, 0u32, 0usize);
        for idx in 0..self.runs.len() {
            let (a, b) = self.runs[idx];
            let len = b.saturating_sub(a) + 1;
            if len >= LARGE_RUN_ROWS && large_count < MAX_UPLOAD_RUNS {
                large_count += 1;
                while row_cursor < n_rows && self.rows[row_cursor] <= b {
                    row_cursor += 1;
                }
                let end = (b as usize + 1).min(table.instances.len());
                if let Some(records) = table.instances.get(a as usize..end) {
                    let bytes: &[u8] = bytemuck::cast_slice(records);
                    queue.write_buffer(&self.buffer, u64::from(a) * Self::BYTES, bytes);
                    self.uploaded_bytes += bytes.len() as u64;
                }
            } else {
                while row_cursor < n_rows && self.rows[row_cursor] <= b {
                    if (self.rows[row_cursor] as usize) < table.instances.len() {
                        scatter_rows += 1;
                    }
                    row_cursor += 1;
                }
            }
        }
        if scatter_rows == 0 {
            return Ok(());
        }
        let scatter = self
            .scatter
            .get_or_insert_with(|| InstanceScatterState::new(device));
        let limit = GeometryPool::storage_limit(device);
        let needed_bytes = InstanceScatterState::HEADER_BYTES
            + u64::from(scatter_rows) * InstanceScatterState::ITEM_BYTES;
        if needed_bytes > limit {
            return Err(BufferTooLarge {
                required: needed_bytes,
                limit,
            });
        }
        let max_items = ((limit - InstanceScatterState::HEADER_BYTES)
            / InstanceScatterState::ITEM_BYTES) as u32;
        if scatter_rows > scatter.staging_capacity {
            scatter.staging_capacity = scatter_rows
                .checked_next_power_of_two()
                .unwrap_or(max_items)
                .min(max_items);
            scatter.staging =
                InstanceScatterState::create_staging(device, scatter.staging_capacity);
            scatter.bg = None;
        }
        if scatter.bg.is_none() || scatter.bound_dst_gen != self.generation {
            scatter.bg = Some(device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela instance scatter bg"),
                layout: &scatter.bgl,
                entries: &[
                    w::BindGroupEntry {
                        binding: 0,
                        resource: scatter.staging.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 1,
                        resource: self.buffer.as_entire_binding(),
                    },
                ],
            }));
            scatter.bound_dst_gen = self.generation;
        }
        let Some(size) = w::BufferSize::new(needed_bytes) else {
            return Ok(());
        };
        let Some(mut view) = queue.write_buffer_with(&scatter.staging, 0, size) else {
            return Ok(());
        };
        view.slice(..16)
            .copy_from_slice(bytemuck::bytes_of(&[scatter_rows, 0u32, 0, 0]));
        // Pass 2: the same walk, writing each scattered item into mapped memory.
        let item_bytes = InstanceScatterState::ITEM_BYTES as usize;
        let (mut large_count, mut row_cursor, mut off) = (0usize, 0usize, 16usize);
        for idx in 0..self.runs.len() {
            let (a, b) = self.runs[idx];
            let len = b.saturating_sub(a) + 1;
            if len >= LARGE_RUN_ROWS && large_count < MAX_UPLOAD_RUNS {
                large_count += 1;
                while row_cursor < n_rows && self.rows[row_cursor] <= b {
                    row_cursor += 1;
                }
            } else {
                while row_cursor < n_rows && self.rows[row_cursor] <= b {
                    let row = self.rows[row_cursor];
                    row_cursor += 1;
                    if let Some(&inst) = table.instances.get(row as usize) {
                        let item = GpuScatterItem {
                            header: [row, 0, 0, 0],
                            instance: inst,
                        };
                        view.slice(off..off + item_bytes)
                            .copy_from_slice(bytemuck::bytes_of(&item));
                        off += item_bytes;
                    }
                }
            }
        }
        drop(_p28);
        let _p29 = crate::audit_probe::span(29);
        drop(view);
        self.uploaded_bytes += needed_bytes;
        scatter.pending_count = scatter_rows;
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
