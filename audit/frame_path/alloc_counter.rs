//! Audit PoC: counting global allocator for per-frame allocation accounting.
//!
//! Enabled only with the `audit-alloc` feature. A frame is the lifetime of one
//! `Frame` guard (one `draw()` call). Environment:
//! - `VELA_ALLOC_SKIP`   frames to ignore before measuring (default 40)
//! - `VELA_ALLOC_FRAMES` frames to measure (default 60, max 1024)
//! - `VELA_ALLOC_TRACE`  `1` = capture a backtrace per allocation and print
//!   per-call-site totals (slow; counts stay exact because hook allocations
//!   are excluded by a thread-local reentrancy flag).
use std::alloc::{GlobalAlloc, Layout, System};
use std::backtrace::Backtrace;
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

pub struct Counting;

#[global_allocator]
pub static GLOBAL: Counting = Counting;

pub static ARMED: AtomicBool = AtomicBool::new(false);
pub static TRACE: AtomicBool = AtomicBool::new(false);
pub static COUNT: AtomicU64 = AtomicU64::new(0);
pub static BYTES: AtomicU64 = AtomicU64::new(0);
pub static FRAME: AtomicU64 = AtomicU64::new(0);
pub static PER_FRAME: Mutex<[(u64, u64); 1024]> = Mutex::new([(0, 0); 1024]);
pub static TRACES: Mutex<Vec<(Backtrace, usize)>> = Mutex::new(Vec::new());

thread_local! {
    pub static IN_HOOK: Cell<bool> = const { Cell::new(false) };
}

pub fn record(size: usize) {
    if !ARMED.load(Ordering::Relaxed) {
        return;
    }
    let busy = IN_HOOK.try_with(Cell::get).unwrap_or(true);
    if busy {
        return;
    }
    COUNT.fetch_add(1, Ordering::Relaxed);
    BYTES.fetch_add(size as u64, Ordering::Relaxed);
    if TRACE.load(Ordering::Relaxed) {
        let _ = IN_HOOK.try_with(|f| f.set(true));
        let bt = Backtrace::force_capture();
        if let Ok(mut traces) = TRACES.lock() {
            traces.push((bt, size));
        }
        let _ = IN_HOOK.try_with(|f| f.set(false));
    }
}

// SAFETY: every method forwards to `System` with the caller's layout/pointer
// unchanged; the counting side effects never touch the returned memory.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: forwarded contract of GlobalAlloc::alloc.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: forwarded contract of GlobalAlloc::alloc_zeroed.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        // SAFETY: forwarded contract of GlobalAlloc::realloc.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded contract of GlobalAlloc::dealloc.
        unsafe { System.dealloc(ptr, layout) }
    }
}

pub struct Config {
    pub skip: u64,
    pub frames: u64,
    pub trace: bool,
}

pub fn config() -> &'static Config {
    static CFG: OnceLock<Config> = OnceLock::new();
    CFG.get_or_init(|| {
        let num = |k: &str, d: u64| {
            std::env::var(k)
                .ok()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(d)
        };
        Config {
            skip: num("VELA_ALLOC_SKIP", 40),
            frames: num("VELA_ALLOC_FRAMES", 60).clamp(1, 1024),
            trace: std::env::var("VELA_ALLOC_TRACE").is_ok_and(|v| v == "1"),
        }
    })
}

/// RAII frame scope: measures allocations between construction and drop.
pub struct Frame {
    pub index: u64,
    pub measured: bool,
}

impl Frame {
    pub fn begin() -> Self {
        let cfg = config();
        let index = FRAME.fetch_add(1, Ordering::Relaxed);
        let measured = index >= cfg.skip && index < cfg.skip + cfg.frames;
        if measured {
            TRACE.store(cfg.trace, Ordering::Relaxed);
            COUNT.store(0, Ordering::Relaxed);
            BYTES.store(0, Ordering::Relaxed);
            ARMED.store(true, Ordering::SeqCst);
        }
        Self { index, measured }
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        vela::audit_probe::end_frame(self.measured);
        if !self.measured {
            return;
        }
        ARMED.store(false, Ordering::SeqCst);
        let cfg = config();
        let slot = (self.index - cfg.skip) as usize;
        if let Ok(mut pf) = PER_FRAME.lock()
            && let Some(dst) = pf.get_mut(slot)
        {
            *dst = (COUNT.load(Ordering::Relaxed), BYTES.load(Ordering::Relaxed));
        }
        if self.index + 1 == cfg.skip + cfg.frames {
            vela::audit_probe::report();
            report(cfg);
        }
    }
}

pub fn median(v: &mut [u64]) -> u64 {
    v.sort_unstable();
    v.get(v.len() / 2).copied().unwrap_or(0)
}

/// Innermost engine/example frame of a formatted backtrace (by source path),
/// plus what it called: the outermost `wgpu/src/api` frame when present, else
/// the crate of the frame just inside the engine frame.
pub fn site_of(text: &str) -> (String, String) {
    let mut frames: Vec<(String, String)> = Vec::with_capacity(64);
    let mut lines = text.lines().peekable();
    while let Some(line) = lines.next() {
        let t = line.trim_start();
        let Some((num, sym)) = t.split_once(": ") else {
            continue;
        };
        if num.parse::<u32>().is_err() {
            continue;
        }
        let at = lines
            .peek()
            .map(|l| l.trim_start())
            .filter(|l| l.starts_with("at "))
            .map(|l| l.trim_start_matches("at ").to_string())
            .unwrap_or_default();
        frames.push((sym.to_string(), at));
    }
    let crate_of = |at: &str| -> String {
        if let Some((_, r)) = at.split_once("index.crates.io-") {
            return r.split('/').nth(1).unwrap_or("?").to_string();
        }
        if let Some((_, r)) = at.split_once("/library/") {
            return r.split('/').next().unwrap_or("?").to_string();
        }
        at.to_string()
    };
    let mut api: Option<String> = None;
    let mut prev = String::from("?");
    for (sym, at) in &frames {
        let engine = (at.starts_with("./src/")
            || at.starts_with("./crates/")
            || at.starts_with("./examples/"))
            && !at.contains("alloc_counter");
        if engine {
            let short: String = sym.chars().take(60).collect();
            return (format!("{short} @ {at}"), api.unwrap_or(prev));
        }
        if at.contains("/src/api/") && at.contains("/wgpu-") {
            api = Some(format!("wgpu::{sym}"));
        }
        if !at.contains("alloc_counter") {
            prev = format!(
                "{}::{}",
                crate_of(at),
                sym.chars().take(40).collect::<String>()
            );
        }
    }
    (String::from("<no engine frame>"), prev)
}

pub fn report(cfg: &Config) {
    let mut counts = [0u64; 1024];
    let mut bytes = [0u64; 1024];
    let n = cfg.frames as usize;
    if let Ok(pf) = PER_FRAME.lock() {
        for (i, (c, b)) in pf.iter().take(n).enumerate() {
            counts[i] = *c;
            bytes[i] = *b;
        }
    }
    let tot_c: u64 = counts[..n].iter().sum();
    let tot_b: u64 = bytes[..n].iter().sum();
    let (min_c, max_c) = (
        counts[..n].iter().copied().min().unwrap_or(0),
        counts[..n].iter().copied().max().unwrap_or(0),
    );
    let med_c = median(&mut counts[..n]);
    let med_b = median(&mut bytes[..n]);
    eprintln!(
        "ALLOC frames={n} allocs/frame median={med_c} min={min_c} max={max_c} mean={:.1} | bytes/frame median={med_b} mean={:.0}",
        tot_c as f64 / n as f64,
        tot_b as f64 / n as f64
    );
    if !cfg.trace {
        return;
    }
    let traces = match TRACES.lock() {
        Ok(mut t) => std::mem::take(&mut *t),
        Err(_) => return,
    };
    let mut sites: BTreeMap<(String, String), (u64, u64)> = BTreeMap::new();
    let dump = std::env::var("VELA_ALLOC_DUMP")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(0);
    for (i, (bt, size)) in traces.iter().enumerate() {
        let text = format!("{bt}");
        if i < dump {
            eprintln!("--- raw {i} ({size} B)\n{text}");
        }
        let key = site_of(&text);
        let e = sites.entry(key).or_insert((0, 0));
        e.0 += 1;
        e.1 += *size as u64;
    }
    let mut rows: Vec<_> = sites.into_iter().collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1.0));
    eprintln!(
        "ALLOC-SITES (per frame = total / {n}); traced allocations: {}",
        traces.len()
    );
    for ((site, via), (c, b)) in rows {
        eprintln!(
            "  {:>9.2}/f {:>11.0} B/f  {site}  [via {via}]",
            c as f64 / n as f64,
            b as f64 / n as f64
        );
    }
}
