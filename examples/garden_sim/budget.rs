//! Feed Garden's asynchronous scene timings to the spatial resolution controller.
use vela::lighting::PassTimings;
use vela_post::{DynamicResolution, ResolutionController, scaled_extent};

pub struct Budget {
    pub config: DynamicResolution,
    pub controller: ResolutionController,
    pub last_sample: Option<u64>,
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
        }
    }
}

impl Budget {
    pub fn extent(&self, display: [u32; 2]) -> [u32; 2] {
        scaled_extent(display, self.controller.scale)
    }

    pub fn update(&mut self, display: [u32; 2], min_height: u32, gpu: &PassTimings) {
        let mut config = self.config;
        config.min_scale = config
            .min_scale
            .max(min_height as f32 / display[1].max(1) as f32);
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
