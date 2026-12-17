//! Frame marks and allocation counters for the whole-frame audit (audit branch only).
//! Inactive unless `VELA_AUDIT` is set, then one relaxed load per mark.
use std::{
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering::Relaxed},
    },
    time::Instant,
};

/// Filled by the counting allocator of the examples.
pub static ALLOCS: AtomicU64 = AtomicU64::new(0);
pub static ALLOC_BYTES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug)]
pub struct Mark {
    pub label: &'static str,
    pub at: Instant,
    pub allocs: u64,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Mode {
    pub on: bool,
    /// Replay a deterministic camera path instead of a still view.
    pub moving: bool,
    /// Keep two frames in flight instead of waiting for each one.
    pub pipelined: bool,
}

pub fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let text = std::env::var("VELA_AUDIT").unwrap_or_default();
        Mode {
            on: !text.is_empty(),
            moving: text.contains("move"),
            pipelined: text.contains("pipelined"),
        }
    })
}

pub static MARKS: Mutex<Vec<Mark>> = Mutex::new(Vec::new());

/// Close the interval since the previous mark under `label`.
pub fn mark(label: &'static str) {
    if !mode().on {
        return;
    }
    let mark = Mark {
        label,
        at: Instant::now(),
        allocs: ALLOCS.load(Relaxed),
        bytes: ALLOC_BYTES.load(Relaxed),
    };
    if let Ok(mut marks) = MARKS.lock() {
        if marks.capacity() == 0 {
            marks.reserve(1 << 18);
        }
        marks.push(mark);
    }
}

/// Wait for the frame, or only until at most two are in flight.
#[cfg(feature = "gpu")]
pub fn pace(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), wgpu::PollError> {
    static SENT: AtomicU64 = AtomicU64::new(0);
    static DONE: AtomicU64 = AtomicU64::new(0);
    if !mode().pipelined {
        device.poll(wgpu::PollType::wait_indefinitely())?;
        return Ok(());
    }
    queue.on_submitted_work_done(|| {
        DONE.fetch_add(1, Relaxed);
    });
    let sent = SENT.fetch_add(1, Relaxed) + 1;
    loop {
        device.poll(wgpu::PollType::Poll)?;
        if sent - DONE.load(Relaxed) <= 2 {
            return Ok(());
        }
        std::hint::spin_loop();
    }
}

/// One JSON line: per label, the intervals in microseconds after `warmup` frames.
/// A frame ends at the label `wait`.
pub fn report(warmup: usize) {
    if !mode().on {
        return;
    }
    let Ok(marks) = MARKS.lock() else { return };
    let start = marks
        .iter()
        .enumerate()
        .filter(|(_, m)| m.label == "wait")
        .nth(warmup)
        .map_or(0, |(i, _)| i);
    let mut labels: Vec<&'static str> = Vec::with_capacity(32);
    for mark in &marks[start..] {
        if !labels.contains(&mark.label) {
            labels.push(mark.label);
        }
    }
    let mut out = String::with_capacity(1 << 16);
    out.push_str("AUDIT {");
    for pair in marks[..=start.min(marks.len() - 1)].windows(2) {
        if pair[1].label.starts_with("start:") {
            out.push_str(&format!(
                "\"{}\":{:.1},",
                pair[1].label,
                pair[1].at.duration_since(pair[0].at).as_secs_f64() * 1e6
            ));
        }
    }
    for label in labels {
        let mut us = Vec::with_capacity(1024);
        let (mut allocs, mut bytes) = (0, 0);
        for pair in marks[start..].windows(2).filter(|p| p[1].label == label) {
            us.push(pair[1].at.duration_since(pair[0].at).as_secs_f64() * 1e6);
            allocs += pair[1].allocs - pair[0].allocs;
            bytes += pair[1].bytes - pair[0].bytes;
        }
        if us.is_empty() {
            continue;
        }
        us.sort_by(f64::total_cmp);
        out.push_str(&format!(
            "\"{label}\":{{\"n\":{},\"min\":{:.1},\"p50\":{:.1},\"p90\":{:.1},\"allocs\":{:.1},\"bytes\":{:.0}}},",
            us.len(),
            us[0],
            us[us.len() / 2],
            us[us.len() * 9 / 10],
            allocs as f64 / us.len() as f64,
            bytes as f64 / us.len() as f64
        ));
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for key in ["VmRSS", "VmHWM", "RssAnon", "RssFile", "RssShmem"] {
        if let Some(value) = status
            .lines()
            .find_map(|l| l.strip_prefix(key)?.strip_prefix(':'))
        {
            out.push_str(&format!("\"{key}\":\"{}\",", value.trim()));
        }
    }
    out.pop();
    out.push('}');
    println!("{out}");
}
