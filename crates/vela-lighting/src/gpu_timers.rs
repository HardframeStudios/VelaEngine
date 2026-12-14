//! Non-blocking multi-stage GPU timestamp profiler (22 queries = 11 pass pairs).
//! Never polls the device or stalls submission.

use crate::PassTimings;
use std::sync::mpsc::{self, Receiver, SyncSender};
use wgpu as w;

pub const STAGE_SLOTS: usize = 41;
pub const QUERY_COUNT: u32 = (STAGE_SLOTS * 2) as u32;
pub const BUFFER_BYTES: u64 = (QUERY_COUNT as u64) * 8;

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
/// Audit slots (`VELA_AUDIT_TIMERS`): empty probe pass before the main early cull.
pub const AUD_PROBE: usize = 11;
pub const AUD_MAIN_CULL: usize = 12;
pub const AUD_MAIN_GROUPS: usize = 13;
pub const AUD_MAIN_COMPACT: usize = 14;
pub const AUD_SHADOW_CULL: usize = 15;
pub const AUD_SHADOW_GROUPS: usize = 16;
pub const AUD_SHADOW_COMPACT: usize = 17;
/// Each shadow raster pass in encode order: `AUD_SHADOW_PASS + k`, `k < 8`.
pub const AUD_SHADOW_PASS: usize = 18;
/// Empty probe pass at the start of the frame (before shadows).
pub const AUD_PROBE_FRAME: usize = 26;
/// Gap probes (`VELA_AUDIT_GAPS`): empty pass after the main early cull -> empty pass after its copies.
pub const AUD_GAP_COPY1: usize = 27;
/// Empty pass after the main DAG group pass -> empty pass after its copy.
pub const AUD_GAP_COPY2: usize = 28;
/// Per-cascade shadow compute (`VELA_AUDIT_TIMERS`): `AUD_SH_CASCADE + 3 * cascade + stage`
/// (stage 0 = cull/tiles, 1 = DAG groups, 2 = compaction).
pub const AUD_SH_CASCADE: usize = 29;

pub struct StageTimers {
    pub queries: w::QuerySet,
    pub resolve: w::Buffer,
    pub staging: w::Buffer,
    pub tx: SyncSender<bool>,
    pub rx: Receiver<bool>,
    pub pending: bool,
    pub inflight_mask: u64,
    pub frame_mask: u64,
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
            ms_per_tick: f64::from(queue.get_timestamp_period()) * 1e-6,
            sample_seq: 0,
            latest: PassTimings::default(),
        })
    }

    /// Consume any completed async GPU readback before beginning a new frame's passes.
    pub fn poll(&mut self) -> PassTimings {
        if let Ok(mapped) = self.rx.try_recv() {
            self.pending = false;
            if mapped {
                if let Ok(bytes) = self.staging.get_mapped_range(..) {
                    let ticks = bytemuck::pod_read_unaligned::<[u64; STAGE_SLOTS * 2]>(&bytes);
                    let mask = self.inflight_mask;
                    let slot_ms = |slot: usize| -> Option<f64> {
                        if (mask & (1u64 << slot)) == 0 {
                            return None;
                        }
                        let start = ticks[slot * 2];
                        let end = ticks[slot * 2 + 1];
                        if start == 0 || end == 0 {
                            return None;
                        }
                        end.checked_sub(start).map(|n| n as f64 * self.ms_per_tick)
                    };
                    if crate::audit_probe::timers_on() || crate::audit_probe::gaps_on() {
                        let mut line = String::with_capacity(512);
                        for slot in 0..STAGE_SLOTS {
                            if let Some(ms) = slot_ms(slot) {
                                line.push_str(&format!(" s{slot}={ms:.4}"));
                            }
                        }
                        eprintln!("audit-ts{line}");
                        let t0 = if ticks[AUD_PROBE_FRAME * 2] != 0
                            && (mask & (1u64 << AUD_PROBE_FRAME)) != 0
                        {
                            ticks[AUD_PROBE_FRAME * 2]
                        } else {
                            ticks[SLOT_SHADOWS * 2]
                        };
                        let mut raw = String::with_capacity(512);
                        for slot in 0..STAGE_SLOTS {
                            if (mask & (1u64 << slot)) != 0 && t0 != 0 {
                                let rel = |t: u64| {
                                    if t == 0 {
                                        -1.0
                                    } else {
                                        (t as f64 - t0 as f64) * self.ms_per_tick
                                    }
                                };
                                raw.push_str(&format!(
                                    " s{slot}=[{:.3},{:.3}]",
                                    rel(ticks[slot * 2]),
                                    rel(ticks[slot * 2 + 1])
                                ));
                            }
                        }
                        eprintln!("audit-raw{raw}");
                    }
                    self.sample_seq = self.sample_seq.wrapping_add(1);
                    self.latest = PassTimings {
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
                        lighting_ms: slot_ms(SLOT_LIGHTING),
                        tonemap_ms: slot_ms(SLOT_TONEMAP),
                    };
                }
                self.staging.unmap();
            }
        }
        self.frame_mask = 0;
        self.latest
    }

    pub fn render_writes(&mut self, slot: usize) -> Option<w::RenderPassTimestampWrites<'_>> {
        if self.pending || slot >= STAGE_SLOTS {
            return None;
        }
        self.frame_mask |= 1u64 << slot;
        let base = (slot * 2) as u32;
        Some(w::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: Some(base + 1),
        })
    }

    pub fn compute_writes(&mut self, slot: usize) -> Option<w::ComputePassTimestampWrites<'_>> {
        if self.pending || slot >= STAGE_SLOTS {
            return None;
        }
        self.frame_mask |= 1u64 << slot;
        let base = (slot * 2) as u32;
        Some(w::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: Some(base + 1),
        })
    }

    /// Mark start timestamp for multi-pass groups (e.g. multiple CSM shadow layers).
    pub fn render_begin_only(&mut self, slot: usize) -> Option<w::RenderPassTimestampWrites<'_>> {
        if self.pending || slot >= STAGE_SLOTS {
            return None;
        }
        let base = (slot * 2) as u32;
        Some(w::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: None,
        })
    }

    /// Mark end timestamp for multi-pass groups.
    pub fn render_end_only(&mut self, slot: usize) -> Option<w::RenderPassTimestampWrites<'_>> {
        if self.pending || slot >= STAGE_SLOTS {
            return None;
        }
        self.frame_mask |= 1u64 << slot;
        let base = (slot * 2) as u32;
        Some(w::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(base + 1),
        })
    }

    /// Mark start timestamp for multi-pass compute groups (e.g. GTAO + bilateral filter).
    pub fn compute_begin_only(&mut self, slot: usize) -> Option<w::ComputePassTimestampWrites<'_>> {
        if self.pending || slot >= STAGE_SLOTS {
            return None;
        }
        let base = (slot * 2) as u32;
        Some(w::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(base),
            end_of_pass_write_index: None,
        })
    }

    /// Mark end timestamp for multi-pass compute groups.
    pub fn compute_end_only(&mut self, slot: usize) -> Option<w::ComputePassTimestampWrites<'_>> {
        if self.pending || slot >= STAGE_SLOTS {
            return None;
        }
        self.frame_mask |= 1u64 << slot;
        let base = (slot * 2) as u32;
        Some(w::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(base + 1),
        })
    }

    /// Resolve all recorded timestamp pairs and schedule non-blocking readback on submission.
    pub fn finish(&mut self, encoder: &mut w::CommandEncoder) {
        if self.pending || self.frame_mask == 0 {
            return;
        }
        encoder.resolve_query_set(&self.queries, 0..QUERY_COUNT, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.staging, 0, BUFFER_BYTES);
        let tx = self.tx.clone();
        encoder.map_buffer_on_submit(&self.staging, w::MapMode::Read, .., move |r| {
            let _ = tx.try_send(r.is_ok());
        });
        self.inflight_mask = self.frame_mask;
        self.pending = true;
    }
}
