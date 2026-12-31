//! Feed Garden's asynchronous scene timings to the spatial resolution controller.
use vela::lighting::PassTimings;
use vela_post::{DynamicResolution, ResolutionController, scaled_extent};

pub struct Budget {
    pub config: DynamicResolution,
    pub controller: ResolutionController,
    pub last_sample: Option<u64>,
    /// Leave room to downscale even when the window starts at or below 720p.
    pub max_floor_scale: f32,
    pub timed_window: bool,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            config: DynamicResolution {
                // Leave room in a 60 Hz frame for the resolve, HUD and presentation.
                target_ms: 13.5,
                ..Default::default()
            },
            controller: ResolutionController::default(),
            last_sample: None,
            max_floor_scale: 0.75,
            timed_window: false,
        }
    }
}

impl Budget {
    pub fn extent(&self, display: [u32; 2]) -> [u32; 2] {
        let scale = self.controller.scale;
        if let Some((size, config)) = self.controller.view
            && size == display
            && config.min_scale < 0.5
        {
            // The controller operates over [0.5, 1]. On high-DPI screens map that
            // interval to [scene floor, native] instead of pinning a 4K view at 1080p.
            let floor = config.min_scale;
            let actual = floor + (1. - floor) * (2. * scale - 1.);
            return display.map(|axis| ((axis as f32 * actual).round() as u32).max(1));
        }
        scaled_extent(display, scale)
    }

    pub fn resize(&mut self, display: [u32; 2], min_height: u32) -> DynamicResolution {
        let mut config = self.config;
        let initial = min_height as f32 / display[1].max(1) as f32;
        config.min_scale = if self.timed_window {
            initial.min(self.max_floor_scale)
        } else {
            config.min_scale.max(initial)
        };
        if self.timed_window && self.controller.view.is_none_or(|(size, _)| size != display) {
            // Avoid allocating multiple high-DPI targets while stepping down from native.
            self.controller.update(display, config, None);
            // Start small windows at native resolution. Reduce only on measured overload.
            self.controller.scale = config.clamp(initial);
            self.controller.reset_stats();
        }
        config
    }

    pub fn update(&mut self, display: [u32; 2], min_height: u32, gpu: &PassTimings) {
        let config = self.resize(display, min_height);
        // Readback can repeat, or refer to a frame from before a resize. Don't
        // mistake those samples or the allocation itself for steady GPU cost.
        let fresh = self.last_sample.replace(gpu.sample_seq) != Some(gpu.sample_seq);
        let ms = if fresh && !gpu.reallocated && gpu.extent == self.extent(display) {
            gpu.total_ms().map(|time| time as f32)
        } else {
            None
        };
        self.controller.update(display, config, ms);
    }
}
