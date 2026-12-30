//! Shadow layers that recorded frames have drawn. They are valid as soon as they are recorded,
//! and not any longer if the encoder of the frame is then dropped.
use super::{LightingPipeline, SceneLightingExtractor, csm};
use vela_shader::Submission;

/// The kept layers that one frame draws, one bit each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrawnShadows {
    pub cascades: u8,
    pub lamps: u32,
}

impl SceneLightingExtractor {
    /// Remember the layers of the last plan until the frame is submitted. If it is dropped
    /// instead, the next [`Self::extract`] plans them again.
    pub fn follow_shadows(&mut self, submission: &Submission) {
        #[cfg(feature = "shadow-cache")]
        let cascades = if self.cache_plan.caching_active {
            self.cache_plan.rebuild_static_mask
        } else {
            0
        };
        #[cfg(not(feature = "shadow-cache"))]
        let cascades = 0;
        #[cfg(feature = "local-shadows")]
        let lamps = self.local_shadows.dirty_mask;
        #[cfg(not(feature = "local-shadows"))]
        let lamps = 0;
        let drawn = DrawnShadows { cascades, lamps };
        if drawn != DrawnShadows::default() {
            // What this frame draws anew does not depend on the frames before. A lamp whose
            // movable casters alone are drawn still copies the static layer of one of them.
            #[cfg(feature = "local-shadows")]
            let whole = self.local_shadows.static_dirty_mask;
            #[cfg(not(feature = "local-shadows"))]
            let whole = 0;
            for (_, before) in &mut self.shadow_frames.0 {
                before.cascades &= !drawn.cascades;
                before.lamps &= !whole;
            }
            self.shadow_frames.note(submission, drawn);
        }
    }

    /// Forget the layers of frames that were dropped after they had been confirmed.
    pub fn forget_dropped_shadows(&mut self) {
        while let Some(_lost) = self.shadow_frames.take_dropped() {
            #[cfg(feature = "shadow-cache")]
            self.shadow_cache.forget(_lost.cascades);
            #[cfg(feature = "local-shadows")]
            {
                self.local_shadows.unconfirmed |= _lost.lamps;
            }
        }
    }
}

impl LightingPipeline {
    /// The shadow passes of the prepared frame are recorded: count their layers as drawn.
    pub fn confirm_layers(
        &mut self,
        extracted: &mut SceneLightingExtractor,
        submission: &Submission,
    ) {
        let target_gen = self.renderer.shadow_targets.generation;
        self.movable_target_gen = target_gen;
        let count = extracted
            .cascades
            .map_or(0, |c| c.count.min(csm::MAX_CASCADES));
        for i in 0..count {
            if (self.movable_update_mask & (1u8 << i)) != 0 {
                self.movable_layer_valid[i] = true;
            }
        }
        extracted.confirm_shadows_rendered(target_gen);
        extracted.follow_shadows(submission);
        if self.movable_update_mask != 0 {
            self.movable_frames
                .note(submission, self.movable_update_mask);
        }
    }

    pub fn forget_dropped_layers(&mut self) {
        while let Some(lost) = self.movable_frames.take_dropped() {
            for (i, valid) in self.movable_layer_valid.iter_mut().enumerate() {
                *valid &= lost & (1 << i) == 0;
            }
        }
    }
}
