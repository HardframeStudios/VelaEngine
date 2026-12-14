//! Audit PoC: per-phase CPU timers for one frame (feature `audit-alloc`).
//! `span(i)` adds its lifetime to phase `i` of the current frame; `end_frame`
//! stores the frame and clears the accumulators; `report` prints medians.
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub const PHASES: usize = 32;
pub static NAMES: [&str; PHASES] = [
    "update_world",
    "sun/light from scene",
    "view.extract",
    "sync_shadow_cache",
    "lighting.extract (total)",
    "  refresh_static_revision",
    "  extract_shadows",
    "  extract_local_lights",
    "prepare (total)",
    "  instances.upload_scattered",
    "  color.upload",
    "  cascade stream uploads",
    "  resolve_clusters",
    "  upload_frame",
    "  gpu cull slot prepare",
    "encode",
    "hud build+draw",
    "encoder.finish",
    "queue.submit",
    "status+publish",
    "dt_bridge.poll+stream+step",
    "draw() total",
    "  extract: table.sync",
    "  extract: cull_boxes",
    "  extract: classify",
    "  extract: place rows",
    "    upload: dirty copy+sort+dedup",
    "    upload: runs",
    "    upload: scatter pack",
    "    upload: write_buffer(s)",
    "    stream: pool.ensure (sum)",
    "    stream: rows write_buffer",
];
pub static ACC: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
pub static SAMPLES: Mutex<Vec<[u64; PHASES]>> = Mutex::new(Vec::new());

pub struct Span {
    pub idx: usize,
    pub start: Instant,
}

#[inline]
pub fn span(idx: usize) -> Span {
    Span {
        idx,
        start: Instant::now(),
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        let ns = self.start.elapsed().as_nanos() as u64;
        if let Some(a) = ACC.get(self.idx) {
            a.fetch_add(ns, Ordering::Relaxed);
        }
    }
}

pub fn end_frame(record: bool) {
    let mut row = [0u64; PHASES];
    for (dst, a) in row.iter_mut().zip(&ACC) {
        *dst = a.swap(0, Ordering::Relaxed);
    }
    if record && let Ok(mut s) = SAMPLES.lock() {
        if s.capacity() == 0 {
            s.reserve(1024);
        }
        s.push(row);
    }
}

pub fn report() {
    let Ok(s) = SAMPLES.lock() else {
        return;
    };
    let n = s.len();
    if n == 0 {
        return;
    }
    eprintln!("PHASES frames={n} (median / p10 / p90, microseconds)");
    let mut col: Vec<u64> = Vec::with_capacity(n);
    for (i, name) in NAMES.iter().enumerate() {
        if name.is_empty() {
            continue;
        }
        col.clear();
        col.extend(s.iter().map(|r| r[i]));
        col.sort_unstable();
        if col[n - 1] == 0 {
            continue;
        }
        let q = |p: f64| col[((n - 1) as f64 * p).round() as usize] as f64 / 1000.0;
        eprintln!(
            "  {:<32} {:>9.1} {:>9.1} {:>9.1}",
            name,
            q(0.5),
            q(0.1),
            q(0.9)
        );
    }
}

/// Audit PoC knob: `VELA_AUDIT_SKIP_INSTANCE_COPY=1` skips the per-visible copy of
/// `InstanceTable::instances[row]` into `RenderList::instances` (unused by the GPU path).
pub fn skip_instance_copy() -> bool {
    static SKIP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *SKIP.get_or_init(|| std::env::var("VELA_AUDIT_SKIP_INSTANCE_COPY").is_ok_and(|v| v == "1"))
}

/// Audit PoC knob: `VELA_AUDIT_DIRECT_SCATTER=1` packs scattered instance rows straight
/// into `write_buffer_with` staging memory instead of a CPU scratch `Vec`.
pub fn direct_scatter() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VELA_AUDIT_DIRECT_SCATTER").is_ok_and(|v| v == "1"))
}
