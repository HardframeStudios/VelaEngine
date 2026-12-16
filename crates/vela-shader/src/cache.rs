//! Scope all Vela pipeline construction on this thread to one device cache.
//! Keep the library across pipeline rebuilds. Backends without native cache
//! support still benefit from prewarming the renderer during scene load.
use std::cell::RefCell;
use wgpu as w;
pub use wgpu::util::pipeline_cache_key;

#[derive(Clone)]
pub struct PipelineLibrary {
    pub device: w::Device,
    pub cache: Option<w::PipelineCache>,
}
thread_local! {pub static CURRENT:RefCell<Option<PipelineLibrary>>=const{RefCell::new(None)};}

impl PipelineLibrary {
    pub fn new(device: &w::Device) -> Self {
        // SAFETY: No external cache bytes are passed to the driver.
        unsafe { Self::from_trusted_data(device, None) }
    }
    /// # Safety
    /// `data` must be unmodified bytes from `PipelineCache::get_data`, never
    /// untrusted file contents. Key persisted data by adapter and engine build.
    pub unsafe fn from_trusted_data(device: &w::Device, data: Option<&[u8]>) -> Self {
        let cache = device
            .features()
            .contains(w::Features::PIPELINE_CACHE)
            .then(|| {
                // SAFETY: Caller guarantees provenance. Fall back on driver changes.
                unsafe {
                    device.create_pipeline_cache(&w::PipelineCacheDescriptor {
                        label: Some("Vela pipelines"),
                        data,
                        fallback: true,
                    })
                }
            });
        Self {
            device: device.clone(),
            cache,
        }
    }
    pub fn data(&self) -> Option<Vec<u8>> {
        self.cache.as_ref()?.get_data()
    }
    pub fn scope<T>(&self, build: impl FnOnce() -> T) -> T {
        let _restore = Restore(CURRENT.replace(Some(self.clone())));
        build()
    }
    pub fn current(device: &w::Device) -> Option<w::PipelineCache> {
        CURRENT.with_borrow(|library| {
            library
                .as_ref()
                .filter(|lib| lib.device == *device)?
                .cache
                .clone()
        })
    }
}
pub struct Restore(pub Option<PipelineLibrary>);
impl Drop for Restore {
    fn drop(&mut self) {
        CURRENT.set(self.0.take());
    }
}
