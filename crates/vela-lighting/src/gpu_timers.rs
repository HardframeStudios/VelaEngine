//! Non-blocking multi-stage GPU timestamp profiler with per-pass span summing.
//! Never polls the device or stalls submission, and isolates inter-pass copy or
//! shared-GPU scheduler gaps by timing individual passes and summing per stage.

use crate::PassTimings;
use std::sync::mpsc::{self, Receiver, SyncSender};
use wgpu as w;

pub const STAGE_SLOTS: usize = 13 + cfg!(feature = "frame-timing") as usize;
#[cfg(feature = "frame-timing")]
pub const SLOT_COMPOSITE: usize = 13;
pub const MAX_TIMER_SPANS: usize = 32;

/// Union length and elapsed span of valid timestamp pairs in hardware ticks.
pub fn scene_intervals(intervals: &mut [(u64, u64)]) -> Option<(u64, u64)> {
    intervals.sort_unstable();
    let &(first, mut end) = intervals.first()?;
    let mut active = end.saturating_sub(first);
    for &(left, right) in &intervals[1..] {
        active += right.saturating_sub(end.max(left));
        end = end.max(right);
    }
    Some((active, end.saturating_sub(first)))
}
pub const QUERY_COUNT: u32 = (MAX_TIMER_SPANS * 2) as u32;
pub const BUFFER_BYTES: u64 = (QUERY_COUNT as u64) * 8;
pub const INVALID_SPAN: u8 = u8::MAX;

pub const SLOT_SHADOWS: usize = 0;
pub const SLOT_PREPASS: usize = 1;
pub const SLOT_LIGHT_GRID: usize = 2;
pub const SLOT_GTAO: usize = 3;
pub const SLOT_CONTACT: usize = 4;
pub const SLOT_LIGHTING: usize = 5;
pub const SLOT_TONEMAP: usize = 6;
pub const SLOT_OCCLUSION_EARLY: usize = 7;
pub const SLOT_PYRAMID: usize = 8;
pub const SLOT_OCCLUSION_LATE: usize = 9;
pub const SLOT_PREPASS_LATE: usize = 10;
pub const SLOT_GOD_RAYS: usize = 11;
pub const SLOT_FROXEL_FOG: usize = 12;

pub struct StageTimers {
    #[cfg(feature = "frame-timing")]
    pub defer_finish: bool,
    #[cfg(feature = "frame-timing")]
    pub resolve_next_frame: bool,
    /// One-shot GPU interval, first valid scene pass through display composite.
    #[cfg(feature = "frame-timing")]
    pub frame_ms: Option<f32>,
    pub queries: w::QuerySet,
    pub resolve: w::Buffer,
    pub staging: w::Buffer,
    pub tx: SyncSender<bool>,
    pub rx: Receiver<bool>,
    pub pending: bool,
    pub inflight_mask: u16,
    pub frame_mask: u16,
    pub span_slots: [u8; MAX_TIMER_SPANS],
    pub span_count: usize,
    pub inflight_slots: [u8; MAX_TIMER_SPANS],
    pub inflight_count: usize,
    pub open_spans: [u8; STAGE_SLOTS],
    pub ms_per_tick: f64,
    pub sample_seq: u64,
    pub latest: PassTimings,
}

impl StageTimers {
    pub fn new(device: &w::Device, queue: &w::Queue) -> Option<Self> {
        if !device.features().contains(w::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let queries = device.create_query_set(&w::QuerySetDescriptor {
            label: Some("vela-lighting stage timestamps"),
            ty: w::QueryType::Timestamp,
            count: QUERY_COUNT,
        });
        let make_buf = |label, usage| {
            device.create_buffer(&w::BufferDescriptor {
                label: Some(label),
                size: BUFFER_BYTES,
                usage,
                mapped_at_creation: false,
            })
        };
        let (tx, rx) = mpsc::sync_channel(1);
        Some(Self {
            #[cfg(feature = "frame-timing")]
            defer_finish: false,
            #[cfg(feature = "frame-timing")]
            resolve_next_frame: false,
            #[cfg(feature = "frame-timing")]
            frame_ms: None,
            queries,
            resolve: make_buf(
                "vela-lighting ts resolve",
                w::BufferUsages::QUERY_RESOLVE | w::BufferUsages::COPY_SRC,
            ),
            staging: make_buf(
                "vela-lighting ts staging",
                w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
            ),
            tx,
            rx,
            pending: false,
            inflight_mask: 0,
            frame_mask: 0,
            span_slots: [INVALID_SPAN; MAX_TIMER_SPANS],
            span_count: 0,
            inflight_slots: [INVALID_SPAN; MAX_TIMER_SPANS],
            inflight_count: 0,
            open_spans: [INVALID_SPAN; STAGE_SLOTS],
            ms_per_tick: f64::from(queue.get_timestamp_period()) * 1e-6,
            sample_seq: 0,
            latest: PassTimings::default(),
        })
    }

    /// Allocate one query pair for `slot` if capacity remains in the current frame.
    #[inline]
    pub fn alloc_span(&mut self, slot: usize) -> Option<u32> {
        if self.pending || slot >= STAGE_SLOTS || self.span_count >= MAX_TIMER_SPANS {
            return None;
        }
        #[cfg(feature = "frame-timing")]
        if self.defer_finish && slot != SLOT_COMPOSITE && self.span_count == MAX_TIMER_SPANS - 1 {
            return None;
        }
        let idx = self.span_count;
        self.span_slots[idx] = slot as u8;
        self.span_count += 1;
        Some((idx * 2) as u32)
    }

    /// Consume any completed async GPU readback before beginning a new frame's passes.
    pub fn poll(&mut self) -> PassTimings {
        if let Ok(mapped) = self.rx.try_recv() {
            self.pending = false;
            if mapped {
                if let Ok(bytes) = self.staging.get_mapped_range(..) {
                    let ticks = bytemuck::pod_read_unaligned::<[u64; MAX_TIMER_SPANS * 2]>(&bytes);
                    #[cfg(feature = "frame-timing")]
                    let mut first = u64::MAX;
                    let mut intervals = [(0, 0); MAX_TIMER_SPANS];
                    let mut count = 0;
                    let mut sums = [0.0f64; STAGE_SLOTS];
                    let mut valid = [false; STAGE_SLOTS];
                    for (span_idx, &slot_u8) in self.inflight_slots[..self.inflight_count]
                        .iter()
                        .enumerate()
                    {
                        let slot = slot_u8 as usize;
                        if slot >= STAGE_SLOTS || (self.inflight_mask & (1u16 << slot)) == 0 {
                            continue;
                        }
                        let start = ticks[span_idx * 2];
                        let end = ticks[span_idx * 2 + 1];
                        if start == 0 || end == 0 || end == u64::MAX {
                            continue;
                        }
                        if let Some(delta) = end.checked_sub(start) {
                            sums[slot] += delta as f64 * self.ms_per_tick;
                            valid[slot] = true;
                            #[cfg(feature = "frame-timing")]
                            if slot == SLOT_COMPOSITE {
                                self.frame_ms = end
                                    .checked_sub(first)
                                    .map(|dt| (dt as f64 * self.ms_per_tick) as f32);
                                continue;
                            }
                            #[cfg(feature = "frame-timing")]
                            {
                                first = first.min(start);
                            }
                            intervals[count] = (start, end);
                            count += 1;
                        }
                    }
                    let slot_ms =
                        |slot: usize| -> Option<f64> { valid[slot].then_some(sums[slot]) };
                    self.sample_seq = self.sample_seq.wrapping_add(1);
                    let totals = scene_intervals(&mut intervals[..count]);
                    self.latest = PassTimings {
                        active_ms: totals.map(|(dt, _)| dt as f64 * self.ms_per_tick),
                        elapsed_ms: totals.map(|(_, dt)| dt as f64 * self.ms_per_tick),
                        sample_seq: self.sample_seq,
                        shadows_ms: slot_ms(SLOT_SHADOWS),
                        occlusion_early_ms: slot_ms(SLOT_OCCLUSION_EARLY),
                        prepass_ms: slot_ms(SLOT_PREPASS),
                        pyramid_ms: slot_ms(SLOT_PYRAMID),
                        occlusion_late_ms: slot_ms(SLOT_OCCLUSION_LATE),
                        prepass_late_ms: slot_ms(SLOT_PREPASS_LATE),
                        light_grid_ms: slot_ms(SLOT_LIGHT_GRID),
                        gtao_ms: slot_ms(SLOT_GTAO),
                        contact_ms: slot_ms(SLOT_CONTACT),
                        god_rays_ms: slot_ms(SLOT_GOD_RAYS),
                        froxel_fog_ms: slot_ms(SLOT_FROXEL_FOG),
                        lighting_ms: slot_ms(SLOT_LIGHTING),
                        tonemap_ms: slot_ms(SLOT_TONEMAP),
                    };
                }
                self.staging.unmap();
            }
        }
        self.frame_mask = 0;
        self.span_count = 0;
        self.open_spans = [INVALID_SPAN; STAGE_SLOTS];
        self.latest
    }

    pub fn render_writes(&mut self, slot: usize) -> Option<w::RenderPassTimestampWrites<'_>> {
        let base = self.alloc_span(slot)?;
        self.frame_mask |= 1u16 << slot;
        Some(w::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: Some(base + 1),
        })
    }

    pub fn compute_writes(&mut self, slot: usize) -> Option<w::ComputePassTimestampWrites<'_>> {
        let base = self.alloc_span(slot)?;
        self.frame_mask |= 1u16 << slot;
        Some(w::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: Some(base + 1),
        })
    }

    /// Mark start timestamp for multi-pass groups.
    pub fn render_begin_only(&mut self, slot: usize) -> Option<w::RenderPassTimestampWrites<'_>> {
        let base = self.alloc_span(slot)?;
        self.open_spans[slot] = (base / 2) as u8;
        Some(w::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: None,
        })
    }

    /// Mark end timestamp for multi-pass groups opened by [`Self::render_begin_only`].
    pub fn render_end_only(&mut self, slot: usize) -> Option<w::RenderPassTimestampWrites<'_>> {
        if self.pending || slot >= STAGE_SLOTS {
            return None;
        }
        let span = self.open_spans[slot];
        if span == INVALID_SPAN {
            return None;
        }
        self.open_spans[slot] = INVALID_SPAN;
        self.frame_mask |= 1u16 << slot;
        let base = u32::from(span) * 2;
        Some(w::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(base + 1),
        })
    }

    /// Mark start timestamp for multi-pass compute groups.
    pub fn compute_begin_only(&mut self, slot: usize) -> Option<w::ComputePassTimestampWrites<'_>> {
        let base = self.alloc_span(slot)?;
        self.open_spans[slot] = (base / 2) as u8;
        Some(w::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: None,
        })
    }

    /// Mark end timestamp for multi-pass compute groups opened by [`Self::compute_begin_only`].
    pub fn compute_end_only(&mut self, slot: usize) -> Option<w::ComputePassTimestampWrites<'_>> {
        if self.pending || slot >= STAGE_SLOTS {
            return None;
        }
        let span = self.open_spans[slot];
        if span == INVALID_SPAN {
            return None;
        }
        self.open_spans[slot] = INVALID_SPAN;
        self.frame_mask |= 1u16 << slot;
        let base = u32::from(span) * 2;
        Some(w::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(base + 1),
        })
    }

    /// Resolve all recorded timestamp pairs and schedule non-blocking readback on submission.
    pub fn finish(&mut self, encoder: &mut w::CommandEncoder) {
        #[cfg(feature = "frame-timing")]
        if self.defer_finish {
            return;
        }
        if self.pending || self.frame_mask == 0 || self.span_count == 0 {
            return;
        }
        self.inflight_mask = self.frame_mask;
        self.inflight_slots = self.span_slots;
        self.inflight_count = self.span_count;
        self.pending = true;
        #[cfg(feature = "frame-timing")]
        if self.frame_mask & (1 << SLOT_COMPOSITE) != 0 {
            // The last fragment timestamp may still be stale when Metal
            // resolves counters in the same submission. Keep queries reserved
            // and copy them in the next submission without waiting on the CPU.
            self.resolve_next_frame = true;
            return;
        }
        self.resolve_inflight(encoder);
    }

    pub fn resolve_inflight(&mut self, encoder: &mut w::CommandEncoder) {
        let queries_used = (self.inflight_count * 2) as u32;
        encoder.resolve_query_set(&self.queries, 0..queries_used, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.staging, 0, BUFFER_BYTES);
        let tx = self.tx.clone();
        encoder.map_buffer_on_submit(&self.staging, w::MapMode::Read, .., move |r| {
            let _ = tx.try_send(r.is_ok());
        });
    }
}
