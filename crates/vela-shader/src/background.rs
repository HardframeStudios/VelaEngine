//! Build what the driver takes long to make on its own thread.
//!
//! A pipeline whose fragment shader is the whole lighting model costs the driver most
//! of a second, and a renderer makes several of them: one per output format and vertex
//! path. They do not depend on each other, so each compiles on its own thread while the
//! constructor goes on, and [`Background::finish`] collects it where it is first needed.

/// A value under construction, or already built where there are no threads.
pub enum Background<T> {
    Thread(std::thread::JoinHandle<T>),
    Ready(T),
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + 'static> Background<T> {
    /// Start `build` on a new thread, falling back to the current thread if spawning fails.
    /// It sees the [`crate::cache::PipelineLibrary`] that is current on the calling thread,
    /// so its pipelines land in the same cache. A `wgpu` error scope belongs to the thread
    /// that pushed it: one around the caller does not collect what `build` raises.
    pub fn spawn<F: FnOnce() -> T + Send + 'static>(build: F) -> Self {
        #[cfg(feature = "pipeline-cache")]
        let library = crate::cache::CURRENT.with_borrow(Clone::clone);
        let (tx, rx) = std::sync::mpsc::sync_channel::<F>(1);
        let spawned = std::thread::Builder::new().spawn(move || {
            let Ok(build) = rx.recv() else {
                unreachable!("sender delivers the builder before dropping");
            };
            #[cfg(feature = "pipeline-cache")]
            if let Some(library) = library {
                return library.scope(build);
            }
            build()
        });
        match spawned {
            Ok(handle) => match tx.send(build) {
                Ok(()) => Self::Thread(handle),
                Err(err) => Self::Ready((err.0)()),
            },
            Err(_) => Self::Ready(build()),
        }
    }
}

#[cfg(target_arch = "wasm32")]
impl<T> Background<T> {
    /// Without threads the value is built at once. GPU handles need not be `Send` here.
    pub fn spawn(build: impl FnOnce() -> T) -> Self {
        Self::Ready(build())
    }
}

impl<T> Background<T> {
    /// Wait for the value. A panic of the builder continues on this thread.
    pub fn finish(self) -> T {
        match self {
            Self::Thread(handle) => handle
                .join()
                .unwrap_or_else(|payload| std::panic::resume_unwind(payload)),
            Self::Ready(value) => value,
        }
    }
}
