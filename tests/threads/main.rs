//! Tests of the worker pool and of background loading, one at a time.
//!
//! The process has one pool. A second parallel job started while it is busy
//! runs inline, so beside other tests these would pass without using a thread,
//! and a page read in the background could miss its deadline.
pub mod alloc_trace;
pub mod pool;
pub mod resource_streaming;
#[path = "../shared/scene.rs"]
pub mod scene;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::{Mutex, MutexGuard, PoisonError};

thread_local! {
    static TRACE_DEPTH: Cell<u32> = const { Cell::new(0) };
    static TRACE_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static TRACE_BYTES: Cell<usize> = const { Cell::new(0) };
}

pub struct TracingAlloc;

// SAFETY: delegates all memory management directly to `std::alloc::System` and
// only increments thread-local `Cell<usize>` counters without allocating.
unsafe impl GlobalAlloc for TracingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACE_DEPTH.try_with(|d| {
            if d.get() > 0 {
                let _ = TRACE_ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = TRACE_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        // SAFETY: forwarded to `System::alloc` with caller's layout invariants.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACE_DEPTH.try_with(|d| {
            if d.get() > 0 {
                let _ = TRACE_ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = TRACE_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        // SAFETY: forwarded to `System::alloc_zeroed` with caller's layout invariants.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACE_DEPTH.try_with(|d| {
            if d.get() > 0 {
                let _ = TRACE_ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = TRACE_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        // SAFETY: forwarded to `System::realloc` with caller's invariants.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded to `System::dealloc` with caller's invariants.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: TracingAlloc = TracingAlloc;

/// Measure exact heap `(alloc_count, alloc_bytes)` performed on the current thread inside `f`.
pub fn trace_allocations<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    TRACE_ALLOCS.with(|c| c.set(0));
    TRACE_BYTES.with(|b| b.set(0));
    TRACE_DEPTH.with(|d| d.set(d.get() + 1));
    let out = f();
    TRACE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    let count = TRACE_ALLOCS.with(Cell::get);
    let bytes = TRACE_BYTES.with(Cell::get);
    (out, count, bytes)
}

/// Keep every other test of this binary off the pool until the guard drops.
pub fn exclusive_pool() -> MutexGuard<'static, ()> {
    static POOL: Mutex<()> = Mutex::new(());
    POOL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Device setup and read-back.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
#[path = "../shared/gpu.rs"]
pub mod support;
