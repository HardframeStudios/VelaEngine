//! Persistent GPU instance storage buffer mirroring [`InstanceTable`], hybrid
//! contiguous-blit + GPU compute scatter uploader for sparse edits, shared
//! [`GpuScene`] resource owner, and device creation helpers.

use super::{BufferTooLarge, GeometryPool, w};
use crate::{
    shader::{
        FAST_PIPELINE_OPTIONS, ShaderFeatures, StageResources, create_trusted_shader_module,
        gpu_bridge::{LazyCompute, LazyPipeline},
    },
    view::{Instance, InstanceTable},
};
use std::sync::{Mutex, MutexGuard};
use vela_shader::Retired;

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
    /// Lazy GPU scatter state used by [`InstanceBuffer::upload_scattered`] + [`InstanceBuffer::flush_scatter`].
    pub scatter: Option<InstanceScatterState>,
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
            generation: vela_shader::first_generation(),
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
            scatter: None,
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
            pass.set_pipeline(&scatter.pipeline.pipeline);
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
        let rows = table.instances.len() as u64;
        let epochs = [table.mesh_epoch, table.graph_epoch, table.instanced_epoch];
        // Independently synced tables use the same column order. A match can
        // switch the delta baseline, but never discharge a pending scatter.
        if self.table_id != table.id
            && table.scene_id != 0
            && self.scene_id == table.scene_id
            && self.scene_epochs == epochs
            && self.row_count == rows
            && !table.force_rebuild
            && self.scatter.as_ref().is_none_or(|s| s.pending_count == 0)
        {
            self.table_id = table.id;
            self.version = table.version;
            self.rebuilds = table.rebuilds;
            self.uploaded_bytes = 0;
            return Ok(());
        }
        let mut full = self.table_id != table.id
            || self.scene_id != table.scene_id
            || self.rebuilds != table.rebuilds
            || table.version.wrapping_sub(self.version) > 1;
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
            self.generation += 1;
            full = true;
        }
        self.uploaded_bytes = 0;
        // The delta survives camera-only syncs for readers one version behind.
        // Do not replay it or cancel a scatter still awaiting this frame's encoder.
        if !full && table.version == self.version && allow_scatter {
            return Ok(());
        }
        if let Some(scatter) = self.scatter.as_mut() {
            full |= scatter.pending_count != 0;
            scatter.pending_count = 0;
        }
        if full || (table.version != self.version && table.dirty.len() * 2 > table.instances.len())
        {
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
                if self.runs.len() <= MAX_UPLOAD_RUNS {
                    for idx in 0..self.runs.len() {
                        let (a, b) = self.runs[idx];
                        self.write(queue, table, a as usize, b as usize + 1);
                    }
                } else if !allow_scatter
                    || !self.scatter_pipeline.ready()
                    || run_rows.saturating_mul(2) >= span_rows
                {
                    self.write(queue, table, first as usize, last as usize + 1);
                } else {
                    self.upload_hybrid_scatter(device, queue, table)?;
                }
            }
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

    /// Hybrid upload for > [`MAX_UPLOAD_RUNS`] sparse runs: contiguous runs >= [`LARGE_RUN_ROWS`]
    /// go through direct `queue.write_buffer`, while remaining scattered dirty rows are written
    /// directly into the staging belt via `queue.write_buffer_with` (falling back to `scratch`)
    /// in compact 84 B/row SoA layout and scattered via one GPU compute dispatch.
    pub fn upload_hybrid_scatter(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        table: &InstanceTable,
    ) -> Result<(), BufferTooLarge> {
        let mut large_count = 0usize;
        let mut scatter_rows = 0u32;
        let mut row_cursor = 0usize;
        let n_rows = self.rows.len();
        self.scatter_ranges.clear();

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

        if scatter_rows == 0 {
            return Ok(());
        }

        let limit = GeometryPool::storage_limit(device);
        let needed_bytes = InstanceScatterState::staged_bytes(scatter_rows);
        if needed_bytes > limit {
            return Err(BufferTooLarge {
                required: needed_bytes,
                limit,
            });
        }

        let scatter = self.scatter.get_or_insert_with(|| {
            InstanceScatterState::new(device, self.scatter_pipeline.clone())
        });
        let max_items = ((limit.saturating_sub(InstanceScatterState::HEADER_BYTES + 16))
            / (Self::BYTES + 4)) as u32;
        if scatter_rows > scatter.staging_capacity {
            scatter.staging_capacity = scatter_rows
                .checked_next_power_of_two()
                .unwrap_or(max_items)
                .min(max_items)
                .max(scatter_rows);
            self.retired.retire(&scatter.staging);
            scatter.staging =
                InstanceScatterState::create_staging(device, scatter.staging_capacity);
            scatter.bg = None;
        }
        if scatter.bg.is_none() || scatter.bound_dst_gen != self.generation {
            scatter.bg = Some(device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela instance scatter bg"),
                layout: &scatter.pipeline.bgl,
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
        if let Some(size) = w::BufferSize::new(needed_bytes)
            && let Some(mut view) = queue.write_buffer_with(&scatter.staging, 0, size)
        {
            Self::write_scatter_payload_view(
                &mut view,
                &self.rows,
                &self.scatter_ranges,
                &table.instances,
                scatter_rows,
            );
        } else {
            let len = needed_bytes as usize;
            scatter.scratch.resize(len, 0);
            Self::write_scatter_payload(
                &mut scatter.scratch[..len],
                &self.rows,
                &self.scatter_ranges,
                &table.instances,
                scatter_rows,
            );
            queue.write_buffer(&scatter.staging, 0, &scatter.scratch[..len]);
        }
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
/// engine is a warning here, see [`check_adapter`](crate::gpu::check_adapter), and no error.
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
