//! Frame size and allocation counter of the whole-frame audit (audit branch only).
//! `VELA_AUDIT_SIZE=2560x1440` replaces the size of a headless run.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{OnceLock, atomic::Ordering::Relaxed},
};
use vela::audit::{ALLOC_BYTES, ALLOCS};

pub struct Counting;

std::thread_local! {
    static INSIDE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `VELA_AUDIT_TRACE=<min bytes>` prints the call site of every allocation that large after
/// `VELA_AUDIT_TRACE_FROM` allocations.
fn trace(bytes: usize) {
    static LIMIT: OnceLock<Option<(usize, u64)>> = OnceLock::new();
    if INSIDE.try_with(|i| i.replace(true)).unwrap_or(true) {
        return;
    }
    let limit = *LIMIT.get_or_init(|| {
        let min = std::env::var("VELA_AUDIT_TRACE").ok()?.parse().ok()?;
        let from = std::env::var("VELA_AUDIT_TRACE_FROM").ok()?.parse().ok()?;
        Some((min, from))
    });
    if let Some((min, from)) = limit
        && bytes >= min
        && ALLOCS.load(Relaxed) > from
    {
        eprintln!(
            "ALLOC {bytes}\n{}",
            std::backtrace::Backtrace::force_capture()
        );
    }
    let _ = INSIDE.try_with(|i| i.set(false));
}
// SAFETY: every call forwards to `System` unchanged; the counters do not allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Relaxed);
        trace(layout.size());
        // SAFETY: the caller's contract is passed on.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract is passed on.
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        ALLOC_BYTES.fetch_add(size as u64, Relaxed);
        // SAFETY: the caller's contract is passed on.
        unsafe { System.realloc(ptr, layout, size) }
    }
}
#[global_allocator]
pub static ALLOCATOR: Counting = Counting;

pub fn size(default: [u32; 2]) -> [u32; 2] {
    static SIZE: OnceLock<[u32; 2]> = OnceLock::new();
    *SIZE.get_or_init(|| {
        std::env::var("VELA_AUDIT_SIZE")
            .ok()
            .and_then(|text| {
                let (w, h) = text.split_once('x')?;
                Some([w.parse().ok()?, h.parse().ok()?])
            })
            .unwrap_or(default)
    })
}
