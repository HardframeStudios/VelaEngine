//! Tests of the worker pool and of background loading, one at a time.
//!
//! The process has one pool. A second parallel job started while it is busy
//! runs inline, so beside other tests these would pass without using a thread,
//! and a page read in the background could miss its deadline.
pub mod pool;
pub mod resource_streaming;
#[path = "../shared/scene.rs"]
pub mod scene;

use std::sync::{Mutex, MutexGuard, PoisonError};

/// Keep every other test of this binary off the pool until the guard drops.
pub fn exclusive_pool() -> MutexGuard<'static, ()> {
    static POOL: Mutex<()> = Mutex::new(());
    POOL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Device setup and read-back.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
#[path = "../shared/gpu.rs"]
pub mod support;
