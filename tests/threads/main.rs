//! Tests of the worker pool and of background loading, one at a time.
//!
//! The process has one pool, and jobs started side by side share its helpers.
//! Beside other tests these could find no helper free and pass without using a
//! thread, and a page read in the background could miss its deadline.
// One scene drives every subsystem, so the tracer needs all of them compiled in.
#[cfg(all(
    feature = "animation-blending",
    feature = "skinning",
    feature = "audio-occlusion",
    feature = "navigation",
    feature = "character",
    feature = "dynamics",
    feature = "crawlers",
    feature = "voxel-cache",
    feature = "liquid",
    feature = "ripples",
    feature = "droplet",
    feature = "particles",
    feature = "ui",
    feature = "software",
    feature = "hud",
    feature = "local-shadows",
    feature = "events",
))]
pub mod alloc_trace;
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
