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
    /// Start `build` on a new thread. It sees the [`crate::cache::PipelineLibrary`] that is
    /// current on the calling thread, so its pipelines land in the same cache. A `wgpu`
    /// error scope belongs to the thread that pushed it: one around the caller does not
    /// collect what `build` raises.
    pub fn spawn(build: impl FnOnce() -> T + Send + 'static) -> Self {
        #[cfg(feature = "pipeline-cache")]
        let library = crate::cache::CURRENT.with_borrow(Clone::clone);
        Self::Thread(std::thread::spawn(move || {
            #[cfg(feature = "pipeline-cache")]
            if let Some(library) = library {
                return library.scope(build);
            }
            build()
        }))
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

/// A thread that prepares what may never be asked for, such as a pipeline for a light the scene
/// does not have yet. Whoever owns the result keeps this beside it: dropping it waits for the
/// thread. Left alone, the thread would still be inside the driver when the program ends and
/// unloads it, and the program would crash after its last frame.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Default)]
pub struct Warming(pub std::sync::OnceLock<Option<std::thread::JoinHandle<()>>>);

#[cfg(not(target_arch = "wasm32"))]
impl Warming {
    /// Start `work` on a thread called `name`. Only the first call does anything. Without a free
    /// thread nothing is prepared, and the first use of the result pays for it.
    pub fn start(&self, name: &str, work: impl FnOnce() + Send + 'static) {
        self.0.get_or_init(|| {
            let thread = std::thread::Builder::new().name(name.into());
            thread.spawn(work).ok()
        });
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Drop for Warming {
    fn drop(&mut self) {
        if let Some(thread) = self.0.take().flatten() {
            // A panic was reported by its own thread, and the first use builds again.
            let _ = thread.join();
        }
    }
}
