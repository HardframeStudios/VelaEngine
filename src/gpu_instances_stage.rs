//! Encoder-ordered staging for in-place [`super::InstanceBuffer`] updates.
//!
//! Writes on the encoder-flushed path stage into pooled `COPY_SRC | STORAGE | COPY_DST` buffers
//! and execute inside the camera's [`w::CommandEncoder`]. Each slot stays pinned until
//! `on_submitted_work_done` completes; dropping an unsubmitted encoder or command buffer flips
//! [`BufferFlight::lost`] so the next upload writes the full table.

use super::{GeometryPool, InstanceBuffer, ScatterPipeline, w};
use crate::view::{Instance, InstanceTable};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

/// Maximum number of staging buffers kept warm per [`super::InstanceBuffer`].
pub const MAX_STAGING_SLOTS: usize = 8;

/// Uploads without use before an unpinned staging buffer is dropped to reclaim VRAM.
pub const STAGE_IDLE_UPLOADS: u32 = 16;

/// Per-buffer tracker shared with `CommandEncoder::on_submitted_work_done` guards.
#[derive(Default)]
pub struct BufferFlight {
    pub in_flight: AtomicUsize,
    pub next_seq: AtomicU64,
    pub last_done_seq: AtomicU64,
    pub lost: AtomicBool,
}

/// Guard held by `on_submitted_work_done` to release a staging slot and flag dropped or
/// out-of-order encoders.
pub struct StagedUploadGuard {
    pub lease: Arc<()>,
    pub flight: Arc<BufferFlight>,
    pub seq: u64,
    pub done: bool,
}

impl Drop for StagedUploadGuard {
    fn drop(&mut self) {
        self.flight.in_flight.fetch_sub(1, Ordering::AcqRel);
        let prev = if self.done {
            self.flight
                .last_done_seq
                .fetch_max(self.seq, Ordering::AcqRel)
        } else {
            u64::MAX
        };
        if prev > self.seq {
            self.flight.lost.store(true, Ordering::Release);
        }
    }
}

/// Reusable `COPY_SRC | STORAGE | COPY_DST` staging buffer with an optional cached scatter group.
pub struct StagingSlot {
    pub buffer: w::Buffer,
    pub capacity: u64,
    pub scatter_bg: Option<(u64, w::BindGroup)>,
    pub lease: Arc<()>,
    pub idle_frames: u32,
}

/// Staged GPU operation awaiting a camera's [`w::CommandEncoder`].
pub enum StagedOp {
    Copy {
        src: w::Buffer,
        dst: w::Buffer,
        ops: Vec<[u64; 3]>,
    },
    Scatter {
        bg: w::BindGroup,
        count: u32,
    },
}

/// One prepared update targeting `dst_gen`, applied at the start of `encode`.
pub struct PendingInstanceUpload {
    pub dst_gen: u64,
    /// Weak handle to the pinned generation lease; once its strong count hits 0 on a detached
    /// generation, no renderer can flush this entry and [`InstanceStager::prune_orphans`] drops it.
    pub pin_lease: crate::gpu::GpuWeak<()>,
    pub lease: Arc<()>,
    pub flight: Arc<BufferFlight>,
    pub op: StagedOp,
}

/// Pool of staging buffers and pending encoder-side uploads for [`InstanceBuffer`].
#[derive(Default)]
pub struct InstanceStager {
    pub slots: Vec<StagingSlot>,
    pub pending: Vec<PendingInstanceUpload>,
    pub ops_scratch: Vec<[u64; 3]>,
    pub scratch: Vec<u8>,
}

impl InstanceStager {
    pub fn has_pending_for(&self, dst_gen: u64) -> bool {
        self.pending.iter().any(|p| p.dst_gen == dst_gen)
    }

    pub fn drop_pending_for(&mut self, dst_gen: u64) -> bool {
        let before = self.pending.len();
        self.pending.retain(|p| p.dst_gen != dst_gen);
        self.pending.len() != before
    }

    /// Drop pending uploads for detached generations whose last prepared camera released its pin.
    #[inline]
    pub fn prune_orphans(&mut self, current_gen: u64) {
        if !self.pending.is_empty() {
            self.pending
                .retain(|p| p.dst_gen == current_gen || p.pin_lease.strong_count() > 0);
        }
    }

    #[inline]
    pub fn retire_idle(&mut self) {
        if self.slots.is_empty() {
            return;
        }
        self.slots.retain_mut(|slot| {
            if Arc::strong_count(&slot.lease) > 1 {
                slot.idle_frames = 0;
                return true;
            }
            slot.idle_frames = slot.idle_frames.saturating_add(1);
            slot.idle_frames < STAGE_IDLE_UPLOADS
        });
    }

    pub fn acquire_slot(
        &mut self,
        device: &w::Device,
        bytes: u64,
        scatter: Option<(&ScatterPipeline, &w::Buffer, u64)>,
    ) -> (w::Buffer, Option<w::BindGroup>, Arc<()>) {
        let oversized = |slot_cap: u64| slot_cap > 256 * 1024 && bytes.saturating_mul(8) < slot_cap;
        if let Some(s) = self.slots.iter_mut().find(|s| {
            s.capacity >= bytes
                && !oversized(s.capacity)
                && Arc::strong_count(&s.lease) == 1
                && scatter.is_none_or(|(_, _, dst_gen)| {
                    s.scatter_bg.as_ref().is_some_and(|(g, _)| *g == dst_gen)
                })
        }) {
            s.idle_frames = 0;
            let bg = scatter.and_then(|_| s.scatter_bg.as_ref().map(|(_, bg)| bg.clone()));
            return (s.buffer.clone(), bg, Arc::clone(&s.lease));
        }
        let make_buf = |size: u64| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some("vela instance staging"),
                size,
                usage: w::BufferUsages::COPY_SRC
                    | w::BufferUsages::STORAGE
                    | w::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let make_bg = |staging: &w::Buffer, pipe: &ScatterPipeline, dst: &w::Buffer| {
            device.create_bind_group(&w::BindGroupDescriptor {
                label: Some("vela instance scatter bg"),
                layout: &pipe.bgl,
                entries: &[
                    w::BindGroupEntry {
                        binding: 0,
                        resource: staging.as_entire_binding(),
                    },
                    w::BindGroupEntry {
                        binding: 1,
                        resource: dst.as_entire_binding(),
                    },
                ],
            })
        };
        let limit = GeometryPool::storage_limit(device);
        let cap = bytes
            .checked_next_power_of_two()
            .unwrap_or(limit)
            .min(limit)
            .max(bytes.max(4096));
        let pool_full = self.slots.len() >= MAX_STAGING_SLOTS;
        if let Some(s) = self
            .slots
            .iter_mut()
            .find(|s| Arc::strong_count(&s.lease) == 1 && (!oversized(s.capacity) || pool_full))
        {
            if bytes > s.capacity || oversized(s.capacity) {
                (s.buffer, s.capacity, s.scatter_bg) = (make_buf(cap), cap, None);
            }
            let bg = scatter.map(|(p, dst, g)| {
                let bg = make_bg(&s.buffer, p, dst);
                s.scatter_bg = Some((g, bg.clone()));
                bg
            });
            s.idle_frames = 0;
            return (s.buffer.clone(), bg, Arc::clone(&s.lease));
        }
        let buffer = make_buf(cap);
        let scatter_bg = scatter.map(|(p, dst, g)| (g, make_bg(&buffer, p, dst)));
        let bg = scatter_bg.as_ref().map(|(_, bg)| bg.clone());
        let lease = Arc::new(());
        let out = (buffer.clone(), bg, Arc::clone(&lease));
        if self.slots.len() < MAX_STAGING_SLOTS {
            self.slots.push(StagingSlot {
                buffer,
                capacity: cap,
                scatter_bg,
                lease,
                idle_frames: 0,
            });
        }
        out
    }

    pub fn stage_runs(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        table: &InstanceTable,
        runs: &[(usize, usize)],
        (dst, dst_gen, pin_lease, flight): (
            &w::Buffer,
            u64,
            crate::gpu::GpuWeak<()>,
            &Arc<BufferFlight>,
        ),
    ) -> u64 {
        let len = table.instances.len();
        let total_bytes: u64 = runs
            .iter()
            .map(|&(a, b)| b.min(len).saturating_sub(a) as u64 * InstanceBuffer::BYTES)
            .sum();
        if total_bytes == 0 {
            return 0;
        }
        let (src, _, lease) = self.acquire_slot(device, total_bytes, None);
        let mut ops = std::mem::take(&mut self.ops_scratch);
        ops.clear();
        let mut view =
            w::BufferSize::new(total_bytes).and_then(|s| queue.write_buffer_with(&src, 0, s));
        let mut src_off = 0u64;
        for &(first, end) in runs {
            let Some(records) = table
                .instances
                .get(first..end.min(len))
                .filter(|r| !r.is_empty())
            else {
                continue;
            };
            let bytes: &[u8] = bytemuck::cast_slice(records);
            if let Some(v) = view.as_mut() {
                v.slice(src_off as usize..src_off as usize + bytes.len())
                    .copy_from_slice(bytes);
            } else {
                queue.write_buffer(&src, src_off, bytes);
            }
            ops.push([
                src_off,
                first as u64 * InstanceBuffer::BYTES,
                bytes.len() as u64,
            ]);
            src_off += bytes.len() as u64;
        }
        self.pending.push(PendingInstanceUpload {
            dst_gen,
            pin_lease,
            lease,
            flight: Arc::clone(flight),
            op: StagedOp::Copy {
                src,
                dst: dst.clone(),
                ops,
            },
        });
        total_bytes
    }

    pub fn stage_scatter(
        &mut self,
        device: &w::Device,
        queue: &w::Queue,
        pipeline: &ScatterPipeline,
        (dst_buf, dst_gen, pin_lease, flight): (
            &w::Buffer,
            u64,
            crate::gpu::GpuWeak<()>,
            &Arc<BufferFlight>,
        ),
        (rows, scatter_ranges, instances): (&[u32], &[(usize, usize)], &[Instance]),
        (scatter_rows, needed_bytes): (u32, u64),
    ) -> u64 {
        let (staging, Some(bg), lease) =
            self.acquire_slot(device, needed_bytes, Some((pipeline, dst_buf, dst_gen)))
        else {
            return 0;
        };
        if let Some(size) = w::BufferSize::new(needed_bytes)
            && let Some(mut view) = queue.write_buffer_with(&staging, 0, size)
        {
            InstanceBuffer::write_scatter_payload_view(
                &mut view,
                rows,
                scatter_ranges,
                instances,
                scatter_rows,
            );
        } else {
            let len = needed_bytes as usize;
            self.scratch.resize(len, 0);
            InstanceBuffer::write_scatter_payload(
                &mut self.scratch[..len],
                rows,
                scatter_ranges,
                instances,
                scatter_rows,
            );
            queue.write_buffer(&staging, 0, &self.scratch[..len]);
        }
        self.pending.push(PendingInstanceUpload {
            dst_gen,
            pin_lease,
            lease,
            flight: Arc::clone(flight),
            op: StagedOp::Scatter {
                bg,
                count: scatter_rows,
            },
        });
        needed_bytes
    }

    pub fn flush_for(
        &mut self,
        encoder: &mut w::CommandEncoder,
        dst_gen: u64,
        pipeline: &ScatterPipeline,
    ) {
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].dst_gen != dst_gen {
                i += 1;
                continue;
            }
            let item = self.pending.remove(i);
            match item.op {
                StagedOp::Copy { src, dst, mut ops } => {
                    for &[src_off, dst_off, byte_len] in &ops {
                        encoder.copy_buffer_to_buffer(&src, src_off, &dst, dst_off, byte_len);
                    }
                    ops.clear();
                    if ops.capacity() >= self.ops_scratch.capacity() {
                        self.ops_scratch = ops;
                    }
                }
                StagedOp::Scatter { bg, count } => {
                    let mut pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
                        label: Some("vela instance scatter"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipeline.pipeline);
                    pass.set_bind_group(0, &bg, &[]);
                    vela_shader::dispatch::dispatch_threads(&mut pass, count);
                }
            }
            let seq = item.flight.next_seq.fetch_add(1, Ordering::Relaxed) + 1;
            item.flight.in_flight.fetch_add(1, Ordering::AcqRel);
            let mut guard = StagedUploadGuard {
                lease: item.lease,
                flight: item.flight,
                seq,
                done: false,
            };
            encoder.on_submitted_work_done(move || {
                guard.done = true;
                drop(guard);
            });
        }
    }
}

/// Maximum number of detached instance buffers kept for reuse between overlapping cameras.
pub const MAX_SPARE_BUFFERS: usize = 4;

/// Uploads without switching before an unpinned spare instance buffer is dropped to reclaim VRAM.
pub const SPARE_IDLE_UPLOADS: u32 = 16;

/// Detached instance buffer retained briefly for reuse when overlapping cameras split the table.
pub struct SpareInstanceBuffer {
    pub buffer: w::Buffer,
    pub capacity: u64,
    pub lease: crate::gpu::GpuWeak<()>,
    pub flight: Arc<BufferFlight>,
    pub idle_frames: u32,
}

impl SpareInstanceBuffer {
    #[inline]
    pub fn is_free(&self) -> bool {
        self.lease.strong_count() == 0 && self.flight.in_flight.load(Ordering::Acquire) == 0
    }
}
