//! What a [`LightingPipeline`] shares: its [`GpuScene`] with other renderers, and its buffers
//! and textures with frames that are still on their way.
//!
//! With [`LightingPipeline::frees_replaced`], on by default in a browser, everything that the
//! pipeline replaces is destroyed after the last frame that uses it. Frames count from
//! `prepare` until the encoder that `encode` recorded into is finished or dropped. A program
//! that reads the same resources in an encoder of its own submits that before the next
//! `prepare`, or puts holds of `pool.retired` and `renderer.retired` into it. It makes its
//! bind groups anew whenever a generation changes.
use super::LightingPipeline;
use crate::gpu::{GeometryPool, GpuScene, SharedGpuScene, wgpu as w};
use vela_shader::{Hold, Submission};

/// Of the geometry pool, and of the renderer.
pub type Holds = [Option<Hold>; 2];

impl LightingPipeline {
    /// Attach an externally owned [`SharedGpuScene`] so geometry and instances upload once.
    pub fn share_gpu_scene(&mut self, scene_gpu: SharedGpuScene) {
        self.scene_gpu = scene_gpu;
        self.bound_instances = u64::MAX;
    }

    /// True when the GPU device supports GPU-driven cluster culling and whole-instance occlusion.
    pub fn supports_gpu_cull(&self) -> bool {
        self.renderer.supports_gpu_cull
    }

    /// Bind a custom `D2Array` texture view of spotlight cookie/gobo projection maps.
    #[cfg(feature = "spot-cookies")]
    pub fn set_spot_cookies(&mut self, view: Option<w::TextureView>) {
        self.renderer.set_spot_cookies(view);
    }

    /// Turn destruction on if it is wanted, and destroy what no frame uses any longer.
    pub fn begin_holds(&mut self, gpu: &mut GpuScene) {
        if self.frees_replaced {
            gpu.free_replaced();
            if !self.renderer.retired.is_on() {
                self.renderer.free_replaced();
            }
            #[cfg(feature = "baked-light")]
            if !self.baked.retired.is_on() {
                self.baked.free_replaced(&self.renderer.retired);
            }
        }
        self.prepared = Default::default();
        gpu.pool.retired.collect();
        self.renderer.retired.collect();
    }

    /// Keep what a frame uses now. Another renderer can make the shared pool grow between
    /// `prepare` and `encode`.
    pub fn holds(&self, pool: &GeometryPool) -> Holds {
        [pool.retired.hold(), self.renderer.retired.hold()]
    }

    /// Hand the holds of the prepared frame to the encoder that draws it, and watch what
    /// becomes of it. One callback does both: each costs a promise in a browser.
    pub fn end_holds(&mut self, pool: &GeometryPool, encoder: &w::CommandEncoder) -> Submission {
        let mut holds = std::mem::take(&mut self.prepared);
        if holds.iter().all(Option::is_none) {
            holds = self.holds(pool);
        }
        let (submission, done) = Submission::watch();
        encoder.on_submitted_work_done(move || {
            done();
            drop(holds);
        });
        submission
    }
}
