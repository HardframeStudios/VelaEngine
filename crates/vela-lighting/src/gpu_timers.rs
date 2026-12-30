//! Non-blocking multi-stage GPU timestamp profiler with a ring of [`TIMER_RING`] slots.
//! Never polls the device or stalls submission, isolates inter-pass scheduler gaps,
//! and keeps 100% per-frame telemetry cadence even when Metal defers composite
//! query resolution to the next command submission.

use crate::PassTimings;
use vela_shader::{Readback, Submission};
use wgpu as w;

pub const TIMER_RING: usize = 4;
pub const STAGE_SLOTS: usize = 17 + cfg!(feature = "frame-timing") as usize;
#[cfg(feature = "frame-timing")]
pub const SLOT_COMPOSITE: usize = 17;
pub const MAX_TIMER_SPANS: usize = 64;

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
pub const SLOT_LOCAL_SHADOWS: usize = 13;
pub const SLOT_MIP_BLUR: usize = 14;
pub const SLOT_OPTICS: usize = 15;
pub const SLOT_POST: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    Idle,
    DeferredWait,
    DeferredResolve,
    Mapping,
}

pub struct TimerSlot {
    pub queries: w::QuerySet,
    pub resolve: w::Buffer,
    pub staging: w::Buffer,
    pub readback: Readback,
    /// Of the frame that wrote the queries, while the state is one of the deferred ones.
    pub submission: Submission,
    pub state: SlotState,
    pub inflight_mask: u32,
    pub inflight_slots: [u8; MAX_TIMER_SPANS],
    pub inflight_count: usize,
    pub extent: [u32; 2],
    #[cfg(feature = "frame-timing")]
    pub view: u32,
    pub reallocated: bool,
}

impl TimerSlot {
    fn new(device: &w::Device) -> Self {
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
        Self {
            queries,
            resolve: make_buf(
                "vela-lighting ts resolve",
                w::BufferUsages::QUERY_RESOLVE | w::BufferUsages::COPY_SRC,
            ),
            staging: make_buf(
                "vela-lighting ts staging",
                w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
            ),
            readback: Readback::default(),
            submission: Submission::default(),
            state: SlotState::Idle,
            inflight_mask: 0,
            inflight_slots: [INVALID_SPAN; MAX_TIMER_SPANS],
            inflight_count: 0,
            extent: [0, 0],
            #[cfg(feature = "frame-timing")]
            view: 0,
            reallocated: false,
        }
    }

    fn resolve_and_map(&mut self, encoder: &mut w::CommandEncoder) {
        let queries_used = (self.inflight_count * 2) as u32;
        encoder.resolve_query_set(&self.queries, 0..queries_used, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.staging, 0, BUFFER_BYTES);
        self.state = SlotState::Mapping;
        self.readback.map(encoder, &self.staging, ..);
    }
}

pub struct StageTimers {
    pub defer_finish: bool,
    /// One-shot GPU interval, first valid scene pass through display composite.
    #[cfg(feature = "frame-timing")]
    pub frame_ms: Option<f32>,
    /// [`Self::frame_view`] of the frame that [`Self::frame_ms`] measured, some frames ago.
    #[cfg(feature = "frame-timing")]
    pub frame_ms_view: u32,
    /// Number of the view being recorded. Raise it when the window or the budget changes, to
    /// tell the intervals of the new view from those still in flight.
    #[cfg(feature = "frame-timing")]
    pub frame_view: u32,
    pub ring: [TimerSlot; TIMER_RING],
    pub write_cursor: usize,
    pub read_cursor: usize,
    pub active_slot: Option<usize>,
    pub frame_mask: u32,
    pub span_slots: [u8; MAX_TIMER_SPANS],
    pub span_count: usize,
    pub open_spans: [u8; STAGE_SLOTS],
    pub frame_extent: [u32; 2],
    pub frame_reallocated: bool,
    pub ms_per_tick: f64,
    pub sample_seq: u64,
    pub latest: PassTimings,
}

impl StageTimers {
    pub fn new(device: &w::Device, queue: &w::Queue) -> Option<Self> {
        if !device.features().contains(w::Features::TIMESTAMP_QUERY) {
            return None;
        }
        let ring = std::array::from_fn(|_| TimerSlot::new(device));
        Some(Self {
            defer_finish: false,
            #[cfg(feature = "frame-timing")]
            frame_ms: None,
            #[cfg(feature = "frame-timing")]
            frame_ms_view: 0,
            #[cfg(feature = "frame-timing")]
            frame_view: 0,
            ring,
            write_cursor: 0,
            read_cursor: 0,
            active_slot: Some(0),
            frame_mask: 0,
            span_slots: [INVALID_SPAN; MAX_TIMER_SPANS],
            span_count: 0,
            open_spans: [INVALID_SPAN; STAGE_SLOTS],
            frame_extent: [0, 0],
            frame_reallocated: false,
            ms_per_tick: f64::from(queue.get_timestamp_period()) * 1e-6,
            sample_seq: 0,
            latest: PassTimings::default(),
        })
    }

    fn ensure_active_slot(&mut self) -> Option<usize> {
        if let Some(idx) = self.active_slot {
            if self.ring[idx].state == SlotState::Idle {
                return Some(idx);
            }
            self.active_slot = None;
        }
        for offset in 0..TIMER_RING {
            let idx = (self.write_cursor + offset) % TIMER_RING;
            if self.ring[idx].state == SlotState::Idle {
                self.active_slot = Some(idx);
                self.write_cursor = idx;
                return Some(idx);
            }
        }
        None
    }

    /// Active query set for the frame currently being recorded, if a ring slot is free.
    #[inline]
    pub fn active_queries(&mut self) -> Option<&w::QuerySet> {
        let idx = self.ensure_active_slot()?;
        Some(&self.ring[idx].queries)
    }

    /// Allocate one query pair for `slot` if capacity remains in the current frame.
    #[inline]
    pub fn alloc_span(&mut self, slot: usize) -> Option<u32> {
        if slot >= STAGE_SLOTS || self.span_count >= MAX_TIMER_SPANS {
            return None;
        }
        self.ensure_active_slot()?;
        if self.defer_finish && slot != SLOT_POST && self.span_count == MAX_TIMER_SPANS - 1 {
            return None;
        }
        let idx = self.span_count;
        self.span_slots[idx] = slot as u8;
        self.span_count += 1;
        Some((idx * 2) as u32)
    }

    /// Record the current frame's scene extent and whether targets reallocated so
    /// asynchronous GPU readback timings carry matching resolution/reallocation metadata.
    pub fn set_frame_meta(&mut self, extent: [u32; 2], reallocated: bool) {
        self.frame_extent = extent;
        self.frame_reallocated |= reallocated;
    }

    /// Consume any completed async GPU readbacks in FIFO ring order before recording passes.
    pub fn poll(&mut self) -> PassTimings {
        for _ in 0..TIMER_RING {
            let idx = self.read_cursor;
            if self.ring[idx].state != SlotState::Mapping {
                if self.ring[idx].state == SlotState::Idle {
                    let any_mapping = self.ring.iter().any(|s| s.state == SlotState::Mapping);
                    if any_mapping {
                        self.read_cursor = (self.read_cursor + 1) % TIMER_RING;
                        continue;
                    }
                }
                break;
            }
            let Some(mapped) = self.ring[idx].readback.take() else {
                break;
            };
            let slot_ref = &mut self.ring[idx];
            slot_ref.state = SlotState::Idle;
            if mapped {
                if let Ok(bytes) = slot_ref.staging.get_mapped_range(..) {
                    let ticks = bytemuck::pod_read_unaligned::<[u64; MAX_TIMER_SPANS * 2]>(&bytes);
                    let mut first = u64::MAX;
                    let mut last_scene_end = 0u64;
                    let mut last_frame_end = 0u64;
                    let mut frame_ms_opt = None;
                    let mut intervals = [(0, 0); MAX_TIMER_SPANS];
                    let mut count = 0;
                    let mut sums = [0.0f64; STAGE_SLOTS];
                    let mut valid = [false; STAGE_SLOTS];
                    let inflight = &slot_ref.inflight_slots[..slot_ref.inflight_count];
                    let is_tail_slot = |slot: usize| -> bool {
                        #[cfg(feature = "frame-timing")]
                        {
                            slot == SLOT_POST || slot == SLOT_COMPOSITE
                        }
                        #[cfg(not(feature = "frame-timing"))]
                        {
                            slot == SLOT_POST
                        }
                    };
                    // Pass 1: record all scene passes and establish `first` and `last_scene_end`.
                    for (span_idx, &slot_u8) in inflight.iter().enumerate() {
                        let slot = slot_u8 as usize;
                        if slot >= STAGE_SLOTS
                            || is_tail_slot(slot)
                            || (slot_ref.inflight_mask & (1u32 << slot)) == 0
                        {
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
                            first = first.min(start);
                            last_scene_end = last_scene_end.max(end);
                            last_frame_end = last_frame_end.max(end);
                            intervals[count] = (start, end);
                            count += 1;
                        }
                    }
                    // Pass 2: record post/composite spans. On TBDR GPUs (Apple Silicon Metal),
                    // fullscreen post passes have no vertex-stage texture inputs so `startOfVertex`
                    // can run concurrently with the preceding lighting/mip-blur fragment pass while
                    // post fragments wait on `hdr_view`. Clamping effective start to `last_scene_end`
                    // isolates actual post-processing GPU time without affecting non-overlapping GPUs.
                    for (span_idx, &slot_u8) in inflight.iter().enumerate() {
                        let slot = slot_u8 as usize;
                        if slot >= STAGE_SLOTS
                            || !is_tail_slot(slot)
                            || (slot_ref.inflight_mask & (1u32 << slot)) == 0
                        {
                            continue;
                        }
                        let start = ticks[span_idx * 2];
                        let end = ticks[span_idx * 2 + 1];
                        if start == 0 || end == 0 || end == u64::MAX {
                            continue;
                        }
                        if end >= start {
                            let eff_start = if last_scene_end > 0 {
                                start.max(last_scene_end)
                            } else {
                                start
                            };
                            if let Some(delta) = end.checked_sub(eff_start) {
                                sums[slot] += delta as f64 * self.ms_per_tick;
                                valid[slot] = true;
                                first = first.min(start);
                                last_frame_end = last_frame_end.max(end);
                                frame_ms_opt = end
                                    .checked_sub(first)
                                    .map(|dt| dt as f64 * self.ms_per_tick);
                                #[cfg(feature = "frame-timing")]
                                {
                                    self.frame_ms = frame_ms_opt.map(|ms| ms as f32);
                                    self.frame_ms_view = slot_ref.view;
                                }
                            }
                        }
                    }
                    #[cfg(feature = "frame-timing")]
                    if let Some(ms) = frame_ms_opt
                        && let Some(earlier) = self.frame_ms.replace(ms as f32)
                    {
                        if self.earlier_ms.len() == TIMER_RING {
                            self.earlier_ms.remove(0);
                        }
                        self.earlier_ms.push(earlier);
                    }
                    let slot_ms =
                        |slot: usize| -> Option<f64> { valid[slot].then_some(sums[slot]) };
                    self.sample_seq = self.sample_seq.wrapping_add(1);
                    let totals = scene_intervals(&mut intervals[..count]);
                    let frame_ms = frame_ms_opt.or_else(|| {
                        (first != u64::MAX)
                            .then(|| last_frame_end.checked_sub(first))
                            .flatten()
                            .map(|dt| dt as f64 * self.ms_per_tick)
                    });
                    #[cfg(feature = "frame-timing")]
                    if frame_ms_opt.is_none()
                        && let Some(ms) = frame_ms
                    {
                        self.frame_ms = Some(ms as f32);
                    }
                    let (slot_extent, slot_realloc) = (slot_ref.extent, slot_ref.reallocated);
                    self.latest = PassTimings {
                        extent: slot_extent,
                        reallocated: slot_realloc,
                        active_ms: totals.map(|(dt, _)| dt as f64 * self.ms_per_tick),
                        elapsed_ms: totals.map(|(_, dt)| dt as f64 * self.ms_per_tick),
                        frame_ms,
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
                        local_shadows_ms: slot_ms(SLOT_LOCAL_SHADOWS),
                        mip_blur_ms: slot_ms(SLOT_MIP_BLUR),
                        optics_ms: slot_ms(SLOT_OPTICS),
                        post_ms: slot_ms(SLOT_POST),
                    };
                }
                slot_ref.staging.unmap();
            }
            self.read_cursor = (self.read_cursor + 1) % TIMER_RING;
        }
        self.frame_mask = 0;
        self.span_count = 0;
        self.open_spans = [INVALID_SPAN; STAGE_SLOTS];
        self.active_slot = None;
        let _ = self.ensure_active_slot();
        self.latest
    }

    pub fn render_writes(&mut self, slot: usize) -> Option<w::RenderPassTimestampWrites<'_>> {
        let base = self.alloc_span(slot)?;
        let active = self.active_slot?;
        self.frame_mask |= 1u32 << slot;
        Some(w::RenderPassTimestampWrites {
            query_set: &self.ring[active].queries,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: Some(base + 1),
        })
    }

    pub fn compute_writes(&mut self, slot: usize) -> Option<w::ComputePassTimestampWrites<'_>> {
        let base = self.alloc_span(slot)?;
        let active = self.active_slot?;
        self.frame_mask |= 1u32 << slot;
        Some(w::ComputePassTimestampWrites {
            query_set: &self.ring[active].queries,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: Some(base + 1),
        })
    }

    /// Mark start timestamp for multi-pass groups.
    pub fn render_begin_only(&mut self, slot: usize) -> Option<w::RenderPassTimestampWrites<'_>> {
        let base = self.alloc_span(slot)?;
        let active = self.active_slot?;
        self.open_spans[slot] = (base / 2) as u8;
        Some(w::RenderPassTimestampWrites {
            query_set: &self.ring[active].queries,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: None,
        })
    }

    /// Mark end timestamp for multi-pass groups opened by [`Self::render_begin_only`].
    pub fn render_end_only(&mut self, slot: usize) -> Option<w::RenderPassTimestampWrites<'_>> {
        if slot >= STAGE_SLOTS {
            return None;
        }
        let active = self.active_slot?;
        let span = self.open_spans[slot];
        if span == INVALID_SPAN {
            return None;
        }
        self.open_spans[slot] = INVALID_SPAN;
        self.frame_mask |= 1u32 << slot;
        let base = u32::from(span) * 2;
        Some(w::RenderPassTimestampWrites {
            query_set: &self.ring[active].queries,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(base + 1),
        })
    }

    /// Mark start timestamp for multi-pass compute groups.
    pub fn compute_begin_only(&mut self, slot: usize) -> Option<w::ComputePassTimestampWrites<'_>> {
        let base = self.alloc_span(slot)?;
        let active = self.active_slot?;
        self.open_spans[slot] = (base / 2) as u8;
        Some(w::ComputePassTimestampWrites {
            query_set: &self.ring[active].queries,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: None,
        })
    }

    /// Mark end timestamp for multi-pass compute groups opened by [`Self::compute_begin_only`].
    pub fn compute_end_only(&mut self, slot: usize) -> Option<w::ComputePassTimestampWrites<'_>> {
        if slot >= STAGE_SLOTS {
            return None;
        }
        let active = self.active_slot?;
        let span = self.open_spans[slot];
        if span == INVALID_SPAN {
            return None;
        }
        self.open_spans[slot] = INVALID_SPAN;
        self.frame_mask |= 1u32 << slot;
        let base = u32::from(span) * 2;
        Some(w::ComputePassTimestampWrites {
            query_set: &self.ring[active].queries,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(base + 1),
        })
    }

    /// Resolve any slots whose Metal post/composite timestamp resolution was deferred to this submission.
    pub fn resolve_deferred(&mut self, encoder: &mut w::CommandEncoder) {
        for slot in &mut self.ring {
            match slot.state {
                // Nobody wrote the queries: a copy of them can wait for ever.
                SlotState::DeferredWait | SlotState::DeferredResolve
                    if slot.submission.is_dropped() =>
                {
                    slot.state = SlotState::Idle;
                }
                SlotState::DeferredResolve => slot.resolve_and_map(encoder),
                SlotState::DeferredWait => slot.state = SlotState::DeferredResolve,
                SlotState::Idle | SlotState::Mapping => {}
            }
        }
    }

    /// Resolve all recorded timestamp pairs for the active ring slot and schedule readback.
    pub fn finish(&mut self, encoder: &mut w::CommandEncoder) {
        if self.defer_finish {
            return;
        }
        if self.frame_mask == 0 || self.span_count == 0 {
            return;
        }
        let Some(active) = self.active_slot.take() else {
            return;
        };
        let slot = &mut self.ring[active];
        if slot.state != SlotState::Idle {
            return;
        }
        slot.inflight_mask = self.frame_mask;
        slot.inflight_slots = self.span_slots;
        slot.inflight_count = self.span_count;
        slot.extent = self.frame_extent;
        #[cfg(feature = "frame-timing")]
        {
            slot.view = self.frame_view;
        }
        slot.reallocated = self.frame_reallocated;
        self.frame_reallocated = false;
        self.write_cursor = (active + 1) % TIMER_RING;
        self.frame_mask = 0;
        self.span_count = 0;
        self.open_spans = [INVALID_SPAN; STAGE_SLOTS];
        let composite_bit = {
            #[cfg(feature = "frame-timing")]
            {
                (1u32 << SLOT_POST) | (1u32 << SLOT_COMPOSITE)
            }
            #[cfg(not(feature = "frame-timing"))]
            {
                1u32 << SLOT_POST
            }
        };
        if slot.inflight_mask & composite_bit != 0 {
            // The final fragment timestamp may still be stale when Metal
            // resolves counters in the same submission. Keep this ring slot
            // reserved and copy it in the next submission while another ring
            // slot records the next frame at full cadence.
            slot.state = SlotState::DeferredWait;
            slot.submission = Submission::of(encoder);
            return;
        }
        slot.resolve_and_map(encoder);
    }
}
