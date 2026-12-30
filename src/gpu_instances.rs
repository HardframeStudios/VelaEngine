//! Persistent GPU instance storage buffer mirroring [`InstanceTable`], hybrid
//! contiguous-blit + GPU compute scatter uploader for sparse edits, shared
//! [`GpuScene`] resource owner, and device creation helpers.

#[path = "gpu_instances_stage.rs"]
pub mod stage;
pub use stage::*;

use super::{BufferTooLarge, GeometryPool, w};
use crate::{
    shader::{
        FAST_PIPELINE_OPTIONS, ShaderFeatures, StageResources, create_trusted_shader_module,
        gpu_bridge::{LazyCompute, LazyPipeline},
    },
    view::{Instance, InstanceTable},
};
use std::sync::{Arc, Mutex, MutexGuard, atomic::Ordering};

/// Compiled GLSL compute shader scattering sparse `Instance` updates on the GPU.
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

/// The compute pass of [`InstanceScatterState`]. Created with the instance buffer, so that a
/// browser can compile it before the first sparse edit.
#[derive(Clone)]
pub struct ScatterPipeline {
    pub bgl: w::BindGroupLayout,
    pub pipeline: LazyCompute,
}

impl ScatterPipeline {
    /// Whether sparse edits may go this way. A browser compiles the pipeline behind the first
    /// frame, and until then the edits are written as one range.
    pub fn ready(&self) -> bool {
        cfg!(not(target_arch = "wasm32")) || self.pipeline.is_built()
    }

    pub fn new(device: &w::Device) -> Self {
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
        let pipeline = LazyPipeline::new(device, move |device| {
            // SAFETY: Build-time Naga-validated `instance_scatter.glsl` matching `instance_scatter_contract()`.
            let module = unsafe {
                create_trusted_shader_module(
                    device,
                    Some("vela instance scatter"),
                    INSTANCE_SCATTER_SHADER,
                )
            };
            device.create_compute_pipeline(&w::ComputePipelineDescriptor {
                label: Some("vela instance scatter pipeline"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some("scatter"),
                compilation_options: FAST_PIPELINE_OPTIONS,
                cache: vela_shader::pipeline_cache!(device),
            })
        });
        Self { bgl, pipeline }
    }
}

/// Lazy GPU compute state for scattering > [`MAX_UPLOAD_RUNS`] sparse instance updates
/// in a single staging `queue.write_buffer` + single compute dispatch.
pub struct InstanceScatterState {
    pub pipeline: ScatterPipeline,
    pub staging: w::Buffer,
    /// Capacity in [`GpuScatterItem`] records (excluding the 16-byte header).
    pub staging_capacity: u32,
    pub bg: Option<w::BindGroup>,
    pub bound_dst_gen: u64,
    pub scratch: Vec<u8>,
    pub pending_count: u32,
    /// Frames on their way that scatter rows.
    pub frames: Journal<()>,
}

impl InstanceScatterState {
    pub const HEADER_BYTES: u64 = 16;
    pub const ITEM_BYTES: u64 = size_of::<GpuScatterItem>() as u64;

    /// Exact 16-byte-aligned SoA staging byte size for `count` scattered instances:
    /// `16 B header + align16(4 * count) row indices + 80 * count instances`.
    #[inline]
    pub fn staged_bytes(count: u32) -> u64 {
        let row_vec4s = u64::from(count).div_ceil(4);
        Self::HEADER_BYTES + row_vec4s * 16 + u64::from(count) * size_of::<Instance>() as u64
    }

    pub fn new(device: &w::Device, pipeline: ScatterPipeline) -> Self {
        let initial_cap = 256u32;
        let staging = Self::create_staging(device, initial_cap);
        Self {
            pipeline,
            staging,
            staging_capacity: initial_cap,
            bg: None,
            bound_dst_gen: u64::MAX,
            scratch: Vec::with_capacity(Self::staged_bytes(initial_cap) as usize),
            pending_count: 0,
            frames: Journal::default(),
        }
    }

    pub fn create_staging(device: &w::Device, capacity: u32) -> w::Buffer {
        device.create_buffer(&w::BufferDescriptor {
            label: Some("vela instance scatter staging"),
            size: Self::staged_bytes(capacity.max(1)),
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
    /// Shared lease pinned by prepared renderers so another camera cannot overwrite `buffer` in place.
    pub lease: crate::gpu::GpuRef<()>,
    /// In-flight encoder upload tracker for `buffer` (shared with `on_submitted_work_done` guards).
    pub flight: Arc<BufferFlight>,
    /// Detached buffers reused once free and dropped once idle.
    pub spare: Vec<SpareInstanceBuffer>,
    /// Identity and state of the table at the last upload.
    pub table_id: u32,
    pub scene_id: u32,
    /// Scene snapshot shared by independently captured render lists.
    pub scene_epochs: [u64; 3],
    pub row_count: u64,
    pub version: u64,
    pub rebuilds: u64,
    /// Bytes written by the last upload.
    pub uploaded_bytes: u64,
    /// Sorted dirty rows and coalesced runs: upload scratch.
    pub rows: Vec<u32>,
    pub runs: Vec<(u32, u32)>,
    /// Retained `(start_idx, end_idx)` ranges into `self.rows` scheduled for GPU scatter.
    pub scatter_ranges: Vec<(usize, usize)>,
    /// Scratch run ranges for staged copy uploads.
    pub copy_runs: Vec<(usize, usize)>,
    /// Lazy GPU scatter state kept for explicit prewarm via [`InstanceBuffer::prepare_scatter`].
    pub scatter: Option<InstanceScatterState>,
    /// Encoder-ordered staging slots and pending uploads for [`Self::upload_scattered`].
    pub staged: InstanceStager,
    pub scatter_pipeline: ScatterPipeline,
    /// Takes `buffer` when a larger one replaces it, see [`GeometryPool::retired`].
    pub retired: Retired,
}

impl InstanceBuffer {
    pub const BYTES: u64 = size_of::<Instance>() as u64;

    pub fn new(device: &w::Device) -> Self {
        Self {
            buffer: Self::storage(device, 1024),
            capacity: 1024,
            generation: 0,
            lease: crate::gpu::GpuRef::new(()),
            flight: Arc::new(BufferFlight::default()),
            spare: Vec::new(),
            table_id: 0,
            scene_id: 0,
            scene_epochs: [0; 3],
            row_count: 0,
            version: 0,
            rebuilds: 0,
            uploaded_bytes: 0,
            rows: Vec::with_capacity(1024),
            runs: Vec::with_capacity(64),
            scatter_ranges: Vec::with_capacity(64),
            copy_runs: Vec::with_capacity(MAX_UPLOAD_RUNS),
            scatter: None,
            staged: InstanceStager::default(),
            scatter_pipeline: ScatterPipeline::new(device),
            retired: Retired::default(),
        }
    }

    /// How many rows the device can hold. [`Self::upload`] refuses a longer table as a whole;
    /// [`RenderList::fit_device`](crate::view::RenderList::fit_device) keeps it short enough.
    pub fn max_rows(device: &w::Device) -> usize {
        let bytes = GeometryPool::storage_limit(device) / Self::BYTES;
        bytes.min(1 << crate::view::lod::ROW_BITS) as usize
    }

    /// Have the way for sparse edits ready before the first of them.
    pub fn prepare_scatter(&mut self, device: &w::Device) -> &mut InstanceScatterState {
        self.scatter_pipeline.pipeline.build();
        self.scatter
            .get_or_insert_with(|| InstanceScatterState::new(device, self.scatter_pipeline.clone()))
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

    /// Bring the buffer up to date with `table`, staging in-place copies and GPU compute scatter
    /// passes to run inside each camera's command encoder.
    /// The caller MUST invoke [`Self::flush_scatter`] or [`Self::flush_scatter_for`] on its command
    /// encoder before reading `buffer`, and submit encoders of a shared `GpuScene` in `encode` order.
    pub fn upload_scattered(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        table: &InstanceTable,
    ) -> Result<(), BufferTooLarge> {
        self.upload_impl(device, queue, table, true)
    }

    /// Pin the currently active instance buffer for a prepared frame so another camera's
    /// subsequent upload switches to a separate buffer instead of overwriting this one.
    pub fn pin(&self) -> (w::Buffer, u64, crate::gpu::GpuRef<()>) {
        (self.buffer.clone(), self.generation, self.lease.clone())
    }

    /// Reclaim unpinned spare and staging buffers that have remained idle.
    /// Costs a single empty check when no spare or staging buffers exist.
    #[inline]
    pub fn retire_idle_spares(&mut self) {
        self.staged.retire_idle();
        if self.spare.is_empty() {
            return;
        }
        self.spare.retain_mut(|slot| {
            if !slot.is_free() {
                slot.idle_frames = 0;
                return true;
            }
            slot.idle_frames = slot.idle_frames.saturating_add(1);
            slot.idle_frames < SPARE_IDLE_UPLOADS
        });
    }

    /// Switch away from a buffer pinned by another prepared renderer, reusing a free spare
    /// buffer when available so no GPU allocation occurs after warmup. When `require_idle_gpu` is
    /// `true` (direct `queue.write_buffer` uploads), skips spares with in-flight encoder work.
    /// Returns `true` when a brand-new buffer was allocated.
    pub fn switch_pinned_buffer(
        &mut self,
        device: &w::Device,
        rows: u64,
        require_idle_gpu: bool,
    ) -> Result<bool, BufferTooLarge> {
        self.spare
            .retain(|slot| slot.capacity >= rows || !slot.is_free());
        let reused = self
            .spare
            .iter()
            .position(|slot| {
                slot.capacity >= rows
                    && slot.lease.strong_count() == 0
                    && (!require_idle_gpu || slot.flight.in_flight.load(Ordering::Acquire) == 0)
            })
            .map(|idx| self.spare.swap_remove(idx));
        let brand_new = reused.is_none();
        let (next_buf, next_cap, next_flight) = match reused {
            Some(slot) => {
                slot.flight.lost.store(false, Ordering::Release);
                (slot.buffer, slot.capacity, slot.flight)
            }
            None => {
                let limit = GeometryPool::storage_limit(device)
                    .min((1u64 << crate::view::lod::ROW_BITS) * Self::BYTES);
                if rows * Self::BYTES > limit {
                    return Err(BufferTooLarge {
                        required: rows * Self::BYTES,
                        limit,
                    });
                }
                let cap = self
                    .capacity
                    .max(rows)
                    .checked_next_power_of_two()
                    .unwrap_or(limit / Self::BYTES)
                    .min(limit / Self::BYTES)
                    .max(rows.max(1));
                (
                    Self::storage(device, cap),
                    cap,
                    Arc::new(BufferFlight::default()),
                )
            }
        };
        let old_buf = std::mem::replace(&mut self.buffer, next_buf);
        let old_cap = std::mem::replace(&mut self.capacity, next_cap);
        let old_lease = std::mem::replace(&mut self.lease, crate::gpu::GpuRef::new(()));
        let old_weak = crate::gpu::GpuRef::downgrade(&old_lease);
        drop(old_lease);
        let old_flight = std::mem::replace(&mut self.flight, next_flight);
        if self.spare.len() >= MAX_SPARE_BUFFERS
            && let Some(idx) = self.spare.iter().position(SpareInstanceBuffer::is_free)
        {
            self.spare.swap_remove(idx);
        }
        if self.spare.len() < MAX_SPARE_BUFFERS {
            self.spare.push(SpareInstanceBuffer {
                buffer: old_buf,
                capacity: old_cap,
                lease: old_weak,
                flight: old_flight,
                idle_frames: 0,
            });
        }
        self.generation += 1;
        self.staged.prune_orphans(self.generation);
        Ok(brand_new)
    }

    /// Encode any pending staged copies and GPU scatter compute passes queued by
    /// [`Self::upload_scattered`] for the current buffer generation.
    /// Command encoders targeting a shared `GpuScene` must be submitted in `encode` order.
    pub fn flush_scatter(&mut self, encoder: &mut w::CommandEncoder) {
        self.staged
            .flush_for(encoder, self.generation, &self.scatter_pipeline);
    }

    /// Like [`Self::flush_scatter`], but only flushes pending staged updates targeting `generation`.
    /// Command encoders targeting a shared `GpuScene` must be submitted in `encode` order.
    pub fn flush_scatter_for(&mut self, encoder: &mut w::CommandEncoder, generation: u64) {
        self.staged
            .flush_for(encoder, generation, &self.scatter_pipeline);
    }

    pub fn upload_impl(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        table: &InstanceTable,
        allow_scatter: bool,
    ) -> Result<(), BufferTooLarge> {
        self.staged.prune_orphans(self.generation);
        let rows = table.instances.len() as u64;
        let epochs = [table.mesh_epoch, table.graph_epoch, table.instanced_epoch];
        let lost = self.flight.lost.load(Ordering::Acquire);
        let direct_conflict = !allow_scatter && self.flight.in_flight.load(Ordering::Acquire) > 0;
        let pending_here = self.staged.has_pending_for(self.generation);
        // Independently synced tables use the same column order. A match can
        // switch the delta baseline, but never discharge a pending or unsubmitted staged upload.
        if self.table_id != table.id
            && table.scene_id != 0
            && self.scene_id == table.scene_id
            && self.scene_epochs == epochs
            && self.row_count == rows
            && !table.force_rebuild
            && !pending_here
            && !lost
            && !direct_conflict
        {
            self.table_id = table.id;
            self.version = table.version;
            self.rebuilds = table.rebuilds;
            self.uploaded_bytes = 0;
            self.retire_idle_spares();
            return Ok(());
        }
        let mut full = lost
            || self.table_id != table.id
            || self.scene_id != table.scene_id
            || self.rebuilds != table.rebuilds
            || table.version.wrapping_sub(self.version) > 1;
        let mut switched = false;
        let mut brand_new = false;
        if rows > self.capacity {
            let limit = Self::max_rows(device) as u64 * Self::BYTES;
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
            // Another renderer of the scene can have prepared a frame with it.
            self.retired.retire_after_next(&self.buffer);
            self.buffer = Self::storage(device, self.capacity);
            self.lease = crate::gpu::GpuRef::new(());
            self.flight = Arc::new(BufferFlight::default());
            self.spare.retain(|slot| !slot.is_free());
            self.generation += 1;
            self.staged.prune_orphans(self.generation);
            full = true;
            switched = true;
            brand_new = true;
        }
        self.uploaded_bytes = 0;
        let pinned = crate::gpu::GpuRef::strong_count(&self.lease) > 1;
        // The delta survives camera-only syncs for readers one version behind.
        // Do not replay it or cancel a staged update still awaiting this frame's encoder.
        if !full && table.version == self.version && allow_scatter && !(pending_here && pinned) {
            self.retire_idle_spares();
            return Ok(());
        }
        let will_write = full
            || direct_conflict
            || (table.version != self.version && !table.dirty.is_empty())
            || pending_here;
        if !switched && will_write && (pinned || direct_conflict) {
            brand_new = self.switch_pinned_buffer(device, rows, !allow_scatter)?;
            full = true;
            switched = true;
        }
        if lost {
            self.flight.lost.store(false, Ordering::Release);
        }
        if !switched && self.staged.drop_pending_for(self.generation) {
            full = true;
        }
        // Only direct-write via queue.write_buffer when the caller does not flush on an encoder
        // (`!allow_scatter`) or when `self.buffer` was just allocated (`brand_new`).
        let stage_writes = allow_scatter && !brand_new;
        if full || (table.version != self.version && table.dirty.len() * 2 > table.instances.len())
        {
            if stage_writes {
                self.stage_write(device, queue, table, &[(0, table.instances.len())]);
            } else {
                self.write(queue, table, 0, table.instances.len());
            }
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
                    if stage_writes {
                        self.copy_runs.clear();
                        for &(a, b) in &self.runs {
                            self.copy_runs.push((a as usize, b as usize + 1));
                        }
                        let runs = std::mem::take(&mut self.copy_runs);
                        self.stage_write(device, queue, table, &runs);
                        self.copy_runs = runs;
                    } else {
                        for idx in 0..self.runs.len() {
                            let (a, b) = self.runs[idx];
                            self.write(queue, table, a as usize, b as usize + 1);
                        }
                    }
                } else if !allow_scatter
                    || !self.scatter_pipeline.ready()
                    || run_rows.saturating_mul(2) >= span_rows
                {
                    if stage_writes {
                        self.stage_write(
                            device,
                            queue,
                            table,
                            &[(first as usize, last as usize + 1)],
                        );
                    } else {
                        self.write(queue, table, first as usize, last as usize + 1);
                    }
                } else {
                    self.upload_hybrid_scatter(device, queue, table, stage_writes)?;
                }
            }
        }
        if !switched {
            self.retire_idle_spares();
        }
        self.scene_epochs = epochs;
        self.row_count = rows;
        (self.table_id, self.scene_id) = (table.id, table.scene_id);
        (self.version, self.rebuilds) = (table.version, table.rebuilds);
        Ok(())
    }

    /// Pack SoA scatter staging payload directly into a write-only mapped `wgpu` staging view.
    pub fn write_scatter_payload_view(
        view: &mut w::QueueWriteBufferView,
        rows: &[u32],
        scatter_ranges: &[(usize, usize)],
        instances: &[Instance],
        scatter_rows: u32,
    ) {
        let row_vec4s = scatter_rows.div_ceil(4);
        let inst_vec4_offset = 1u32 + row_vec4s;
        let row_bytes_padded = row_vec4s as usize * 16;
        let inst_byte_offset = 16 + row_bytes_padded;
        let header = [scatter_rows, inst_vec4_offset, 0, 0];
        view.slice(..16)
            .copy_from_slice(bytemuck::bytes_of(&header));
        let used_row_bytes = scatter_rows as usize * 4;
        if used_row_bytes < row_bytes_padded {
            let zeros = [0u8; 16];
            let pad = row_bytes_padded - used_row_bytes;
            view.slice(16 + used_row_bytes..inst_byte_offset)
                .copy_from_slice(&zeros[..pad]);
        }
        let mut row_dst = 16usize;
        let mut inst_dst = inst_byte_offset;
        for &(r0, r1) in scatter_ranges {
            for &row in &rows[r0..r1] {
                if let Some(inst) = instances.get(row as usize) {
                    view.slice(row_dst..row_dst + 4)
                        .copy_from_slice(&row.to_ne_bytes());
                    row_dst += 4;
                    view.slice(inst_dst..inst_dst + 80)
                        .copy_from_slice(bytemuck::bytes_of(inst));
                    inst_dst += 80;
                }
            }
        }
    }

    /// Pack SoA scatter staging payload (`header`, `row` indices, `Instance` records) into `dst`.
    pub fn write_scatter_payload(
        dst: &mut [u8],
        rows: &[u32],
        scatter_ranges: &[(usize, usize)],
        instances: &[Instance],
        scatter_rows: u32,
    ) {
        let row_vec4s = scatter_rows.div_ceil(4);
        let inst_vec4_offset = 1u32 + row_vec4s;
        let row_bytes_padded = row_vec4s as usize * 16;
        let inst_byte_offset = 16 + row_bytes_padded;
        let header = [scatter_rows, inst_vec4_offset, 0, 0];
        dst[..16].copy_from_slice(bytemuck::bytes_of(&header));
        // Zero any 0..3 trailing padding lanes at the end of the packed `u32` row section.
        let used_row_bytes = scatter_rows as usize * 4;
        if used_row_bytes < row_bytes_padded {
            dst[16 + used_row_bytes..inst_byte_offset].fill(0);
        }
        let mut row_dst = 16usize;
        let mut inst_dst = inst_byte_offset;
        for &(r0, r1) in scatter_ranges {
            for &row in &rows[r0..r1] {
                if let Some(inst) = instances.get(row as usize) {
                    dst[row_dst..row_dst + 4].copy_from_slice(&row.to_ne_bytes());
                    row_dst += 4;
                    dst[inst_dst..inst_dst + 80].copy_from_slice(bytemuck::bytes_of(inst));
                    inst_dst += 80;
                }
            }
        }
    }

    /// Stage contiguous runs into a free staging slot and queue an encoder-side copy.
    pub fn stage_write(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        table: &InstanceTable,
        runs: &[(usize, usize)],
    ) {
        self.uploaded_bytes += self.staged.stage_runs(
            device,
            queue,
            table,
            runs,
            (
                &self.buffer,
                self.generation,
                crate::gpu::GpuRef::downgrade(&self.lease),
                &self.flight,
            ),
        );
    }

    /// Hybrid upload for > [`MAX_UPLOAD_RUNS`] sparse runs: contiguous runs >= [`LARGE_RUN_ROWS`]
    /// go through copy staging (or direct `queue.write_buffer` on a brand-new buffer), while
    /// remaining scattered dirty rows are written in compact 84 B/row SoA layout into a free
    /// scatter staging slot and dispatched on the camera's encoder.
    pub fn upload_hybrid_scatter(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        table: &InstanceTable,
        stage_copies: bool,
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
        self.scatter_ranges.clear();
        self.copy_runs.clear();

        for idx in 0..self.runs.len() {
            let (a, b) = self.runs[idx];
            let len = b.saturating_sub(a) + 1;
            if len >= LARGE_RUN_ROWS && large_count < MAX_UPLOAD_RUNS {
                large_count += 1;
                while row_cursor < n_rows && self.rows[row_cursor] <= b {
                    row_cursor += 1;
                }
                self.copy_runs.push((a as usize, b as usize + 1));
            } else {
                let start = row_cursor;
                while row_cursor < n_rows && self.rows[row_cursor] <= b {
                    let row = self.rows[row_cursor];
                    row_cursor += 1;
                    if (row as usize) < table.instances.len() {
                        scatter_rows += 1;
                    }
                }
                if row_cursor > start {
                    self.scatter_ranges.push((start, row_cursor));
                }
            }
        }

        let limit = GeometryPool::storage_limit(device);
        let needed_bytes = if scatter_rows == 0 {
            0
        } else {
            let bytes = InstanceScatterState::staged_bytes(scatter_rows);
            if bytes > limit {
                return Err(BufferTooLarge {
                    required: bytes,
                    limit,
                });
            }
            bytes
        };

        if !self.copy_runs.is_empty() {
            if stage_copies {
                self.uploaded_bytes += self.staged.stage_runs(
                    device,
                    queue,
                    table,
                    &self.copy_runs,
                    (
                        &self.buffer,
                        self.generation,
                        crate::gpu::GpuRef::downgrade(&self.lease),
                        &self.flight,
                    ),
                );
            } else {
                for idx in 0..self.copy_runs.len() {
                    let (a, end) = self.copy_runs[idx];
                    self.write(queue, table, a, end);
                }
            }
        }

        if scatter_rows != 0 {
            self.uploaded_bytes += self.staged.stage_scatter(
                device,
                queue,
                &self.scatter_pipeline,
                (
                    &self.buffer,
                    self.generation,
                    crate::gpu::GpuRef::downgrade(&self.lease),
                    &self.flight,
                ),
                (&self.rows, &self.scatter_ranges, &table.instances),
                (scatter_rows, needed_bytes),
            );
        }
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
    /// Destroy every buffer that a larger one replaces, once no frame uses it. For renderers
    /// that hold [`GeometryPool::retired`] for whatever they record.
    pub fn free_replaced(&mut self) {
        if !self.pool.retired.is_on() {
            self.pool.retired = Retired::on();
            self.instances.retired = self.pool.retired.clone();
        }
    }
}

impl GpuScene {
    pub fn new(device: &w::Device) -> Self {
        Self {
            pool: GeometryPool::new(device),
            instances: InstanceBuffer::new(device),
        }
    }

    pub fn shared(device: &w::Device) -> SharedGpuScene {
        crate::gpu::GpuRef::new(Mutex::new(Self::new(device)))
    }
}

/// Handle to a [`GpuScene`] shared across renderers (thread-local on WebAssembly).
pub type SharedGpuScene = crate::gpu::GpuRef<Mutex<GpuScene>>;

/// Acquire a [`GpuScene`] lock without panicking on poisoned mutex state.
#[inline]
pub fn lock_scene(scene: &SharedGpuScene) -> MutexGuard<'_, GpuScene> {
    scene
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(feature = "textures")]
pub const TEXTURE_FEATURES: w::Features = vela_texture::formats::DEVICE_FEATURES;
#[cfg(not(feature = "textures"))]
pub const TEXTURE_FEATURES: w::Features = w::Features::empty();

/// Optional features actively used by Vela when the adapter offers them:
/// GPU pass timing, indirect `first_instance` batching and optional packed bloom.
pub const OPTIONAL_FEATURES: w::Features = w::Features::TIMESTAMP_QUERY
    .union(w::Features::INDIRECT_FIRST_INSTANCE)
    .union(TEXTURE_FEATURES)
    .union(if cfg!(feature = "gpu-driven") {
        w::Features::MULTI_DRAW_INDIRECT_COUNT
    } else {
        w::Features::empty()
    })
    .union(if cfg!(feature = "pipeline-cache") {
        w::Features::PIPELINE_CACHE
    } else {
        w::Features::empty()
    })
    .union(if cfg!(feature = "post") {
        w::Features::RG11B10UFLOAT_RENDERABLE
    } else {
        w::Features::empty()
    });

// A shader compiled with the default features must run on the device of [`device_descriptor`],
// and what that device has must be in the default. If Vela starts to ask for a feature that
// shaders depend on, this fails: add it to the default if every device has it.
// 16-bit textures are for sampling, contracts have no such storage format.
const _: () = assert!(
    ShaderFeatures::DEFAULT.contains(ShaderFeatures::from_wgpu(
        OPTIONAL_FEATURES.difference(TEXTURE_FEATURES)
    )),
    "OPTIONAL_FEATURES has a feature for shaders that ShaderFeatures::DEFAULT lacks"
);

/// Instance flags for Vela: wgpu's defaults for the build, minus its re-validation
/// of indirect draw and dispatch arguments in release builds. That check runs
/// an extra compute dispatch on the GPU for every indirect call, and the cull
/// shaders already clamp every argument they write. Debug builds keep it, and
/// so does Windows, where Direct3D 12 needs it to report `instance_index`.
/// The `WGPU_*` environment variables still override each flag, for example
/// `WGPU_VALIDATION_INDIRECT_CALL=1`.
pub fn instance_flags() -> w::InstanceFlags {
    let flags = w::InstanceFlags::from_build_config();
    if cfg!(any(debug_assertions, target_os = "windows")) {
        flags
    } else {
        flags.difference(w::InstanceFlags::VALIDATION_INDIRECT_CALL)
    }
    .with_env()
}

/// An instance descriptor with [`instance_flags`] for rendering without a window.
/// With one, set `flags` on `InstanceDescriptor::new_with_display_handle`.
pub fn instance_descriptor() -> w::InstanceDescriptor {
    let mut descriptor = w::InstanceDescriptor::new_without_display_handle();
    descriptor.flags = instance_flags();
    descriptor
}

/// Sampled textures per stage to ask for where the adapter has them: room for the maps
/// that an application's own shaders add to those of the engine.
pub const WANTED_SAMPLED_TEXTURES: u32 = 32;

/// What the passes of the enabled Cargo features bind to one shader stage at most.
pub fn required_resources() -> StageResources {
    #[cfg(any(feature = "csm", feature = "hdr"))]
    return vela_lighting::passes::required_resources();
    #[cfg(not(any(feature = "csm", feature = "hdr")))]
    StageResources::default()
}

/// Limits for Vela on an adapter that offers `offered`: its own buffer and storage-binding
/// sizes instead of the 256 MiB and 128 MiB defaults, so large geometry pools and instance
/// buffers fit, and all of [`required_resources`], even beyond `offered`: the request then
/// fails and names the limit, instead of a pipeline failing later.
pub fn device_limits(offered: &w::Limits) -> w::Limits {
    let (need, least) = (required_resources(), w::Limits::default());
    w::Limits {
        max_buffer_size: offered.max_buffer_size,
        max_texture_dimension_2d: offered.max_texture_dimension_2d.min(16384),
        max_texture_array_layers: offered.max_texture_array_layers.min(2048),
        max_sampled_textures_per_shader_stage: need.sampled_textures.max(
            offered
                .max_sampled_textures_per_shader_stage
                .min(WANTED_SAMPLED_TEXTURES),
        ),
        max_samplers_per_shader_stage: need.samplers.max(least.max_samplers_per_shader_stage),
        max_storage_buffers_per_shader_stage: need
            .storage_buffers
            .max(least.max_storage_buffers_per_shader_stage),
        max_storage_textures_per_shader_stage: need
            .storage_textures
            .max(least.max_storage_textures_per_shader_stage),
        max_uniform_buffers_per_shader_stage: need
            .uniform_buffers
            .max(least.max_uniform_buffers_per_shader_stage),
        max_storage_buffer_binding_size: offered.max_storage_buffer_binding_size,
        ..least
    }
}

/// A device descriptor for Vela: every [`OPTIONAL_FEATURES`] the adapter offers
/// and [`device_limits`].
pub fn device_descriptor(adapter: &w::Adapter) -> w::DeviceDescriptor<'static> {
    w::DeviceDescriptor {
        label: Some("vela device"),
        required_features: adapter.features() & OPTIONAL_FEATURES,
        memory_hints: w::MemoryHints::Manual {
            suballocated_device_memory_block_size: 16 << 20..64 << 20,
        },
        required_limits: device_limits(&adapter.limits()),
        ..Default::default()
    }
}

/// Request a device with [`device_descriptor`]. What the adapter lacks of the needs of the
/// engine is a warning here, see [`check_adapter`](crate::gpu::check_adapter), and no error. Take
/// the adapter from [`request_adapter`](crate::gpu::request_adapter), which refuses one that Vela
/// cannot draw with.
pub async fn request_device(
    adapter: &w::Adapter,
) -> Result<(w::Device, w::Queue), w::RequestDeviceError> {
    crate::gpu::warn_adapter(adapter);
    adapter.request_device(&device_descriptor(adapter)).await
}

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

    /// Return a batch of `[start, len)` intervals, sorting and coalescing in one linear pass.
    pub fn free_batch(&mut self, spans: &[[u64; 2]]) {
        if spans.is_empty() {
            return;
        }
        self.ranges.reserve(spans.len());
        self.ranges
            .extend(spans.iter().copied().filter(|r| r[1] != 0));
        if self.ranges.len() <= 1 {
            return;
        }
        self.ranges.sort_unstable_by_key(|r| r[0]);
        let mut write = 0usize;
        for read in 1..self.ranges.len() {
            let [cur_s, cur_l] = self.ranges[read];
            let [prev_s, prev_l] = self.ranges[write];
            if prev_s + prev_l == cur_s {
                self.ranges[write][1] = prev_l + cur_l;
            } else {
                write += 1;
                self.ranges[write] = [cur_s, cur_l];
            }
        }
        self.ranges.truncate(write + 1);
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
