//! Audit-only GPU probes (branch `agent/audit-vg-gpu`): extra timestamp slots and a one-shot
//! readback of every cluster slot's 48-word `ctrl` block. Off unless `VELA_AUDIT_TIMERS` /
//! `VELA_AUDIT_COUNTS` is set.

use crate::gpu_cull::ClusterSlotBuffers;
use std::sync::{
    Mutex, OnceLock,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use wgpu as w;

pub fn timers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VELA_AUDIT_TIMERS").is_some())
}

pub fn gaps_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VELA_AUDIT_GAPS").is_some())
}

/// Empty compute pass carrying only a begin or end timestamp of `slot`.
pub fn gap_mark(
    timers: &mut Option<crate::gpu_timers::StageTimers>,
    encoder: &mut w::CommandEncoder,
    slot: usize,
    begin: bool,
) {
    if !gaps_on() {
        return;
    }
    let ts = timers.as_mut().and_then(|t| {
        if begin {
            t.compute_begin_only(slot)
        } else {
            t.compute_end_only(slot)
        }
    });
    let _pass = encoder.begin_compute_pass(&w::ComputePassDescriptor {
        label: Some("vela audit gap mark"),
        timestamp_writes: ts,
    });
}

pub fn counts_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VELA_AUDIT_COUNTS").is_some())
}

/// Frame at which the one-shot `ctrl` readback is captured (after the benchmark warm-up).
pub const CAPTURE_FRAME: u64 = 60;
pub const CTRL_WORDS: usize = 48;

pub struct CountsState {
    pub staging: Option<w::Buffer>,
    pub labels: Vec<String>,
}

static FRAME: AtomicU64 = AtomicU64::new(0);
static READY: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<CountsState> = Mutex::new(CountsState {
    staging: None,
    labels: Vec::new(),
});

/// Call once per frame before encoding: prints a completed readback.
pub fn counts_begin_frame() -> u64 {
    let frame = FRAME.fetch_add(1, Ordering::Relaxed);
    if !READY.swap(false, Ordering::AcqRel) {
        return frame;
    }
    let Ok(mut st) = STATE.lock() else {
        return frame;
    };
    if let Some(buf) = st.staging.take() {
        if let Ok(view) = buf.get_mapped_range(..) {
            let words: &[u32] = bytemuck::cast_slice(&view);
            for (i, label) in st.labels.iter().enumerate() {
                let c = &words[i * CTRL_WORDS..(i + 1) * CTRL_WORDS];
                eprintln!(
                    "audit-ctrl {label} early_vis={} late_vis={} early_idx={} late_idx={} cand_groups={} dag_reject={} tile_reject={} late_groups={} stats[early_drawn,late_drawn,cand,cut]=[{},{},{},{}]",
                    c[14],
                    c[26],
                    c[8],
                    c[20],
                    c[27],
                    c[31],
                    c[35],
                    c[43],
                    c[36],
                    c[37],
                    c[38],
                    c[39]
                );
            }
        }
        buf.unmap();
    }
    st.labels.clear();
    frame
}

/// Copy the `ctrl` block of every active slot into one staging buffer at [`CAPTURE_FRAME`].
pub fn counts_capture(
    device: &w::Device,
    encoder: &mut w::CommandEncoder,
    frame: u64,
    slots: &[(String, &ClusterSlotBuffers)],
) {
    if !counts_on() || frame != CAPTURE_FRAME || slots.is_empty() {
        return;
    }
    let Ok(mut st) = STATE.lock() else {
        return;
    };
    let bytes = (slots.len() * CTRL_WORDS * 4) as u64;
    let staging = device.create_buffer(&w::BufferDescriptor {
        label: Some("vela audit ctrl readback"),
        size: bytes,
        usage: w::BufferUsages::COPY_DST | w::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    st.labels.clear();
    for (i, (label, slot)) in slots.iter().enumerate() {
        encoder.copy_buffer_to_buffer(
            &slot.ctrl_buf,
            0,
            &staging,
            (i * CTRL_WORDS * 4) as u64,
            (CTRL_WORDS * 4) as u64,
        );
        st.labels.push(format!(
            "{label} clusters={} dag_tiles={} dag_jobs={} vis_cap={} indices_cap={}",
            slot.active_clusters,
            slot.active_dag_tiles,
            slot.active_dag_jobs,
            slot.vis_cap,
            slot.indices_cap
        ));
    }
    encoder.map_buffer_on_submit(&staging, w::MapMode::Read, .., |r| {
        READY.store(r.is_ok(), Ordering::Release);
    });
    st.staging = Some(staging);
}
