//! Frame size and allocation counter of the whole-frame audit (audit branch only).
//! `VELA_AUDIT_SIZE=2560x1440` replaces the size of a headless run.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::{OnceLock, atomic::Ordering::Relaxed},
};
use vela::audit::{ALLOC_BYTES, ALLOCS};

pub struct Counting;
// SAFETY: every call forwards to `System` unchanged; the counters do not allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        ALLOC_BYTES.fetch_add(layout.size() as u64, Relaxed);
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
