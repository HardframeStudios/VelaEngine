//! Shadow layers in which nothing but the pose of a deformable mesh can have changed. The compute
//! hook of a frame writes the poses after its shadow streams are planned, so these layers are
//! planned like changed ones and dropped here, before their passes, when the pose was held.
use crate::lighting::{LightingPipeline, SceneLightingExtractor};
use crate::{gpu::GeometryPool, view::Batch};

/// The poses that `batches` draw, in one number. `None` when a pose is not known.
pub fn pose_digest(pool: &GeometryPool, batches: &[Batch]) -> Option<u64> {
    #[cfg(feature = "gpu-skinning")]
    {
        (batches.iter())
            .filter(|batch| batch.geometry.deformable())
            .try_fold(0xCBF29CE484222325u64, |digest, batch| {
                let pose = pool.slot(batch.geometry.key())?.pose.get();
                (pose != 0).then_some((digest ^ pose).wrapping_mul(0x100000001B3))
            })
    }
    #[cfg(not(feature = "gpu-skinning"))]
    {
        let _ = (pool, batches);
        None
    }
}

impl LightingPipeline {
    /// Keep the layers whose poses are the ones drawn, and note the poses of the others.
    pub fn settle_poses(&mut self, extracted: &mut SceneLightingExtractor, pool: &GeometryPool) {
        for (i, list) in extracted.movable_lists.iter().enumerate() {
            let bit = 1u8 << i;
            if self.movable_update_mask & bit == 0 {
                continue;
            }
            let pose = pose_digest(pool, &list.batches);
            match extracted.pose_checks[i].take() {
                Some(drawn) if pose.is_some() && drawn.pose == pose => {
                    self.movable_layers[i] = drawn;
                    self.movable_update_mask &= !bit;
                }
                _ => self.movable_layers[i].pose = pose,
            }
        }
        #[cfg(feature = "local-shadows")]
        {
            let lamps = &mut extracted.local_shadows;
            let checks = std::mem::take(&mut lamps.pose_checks);
            for (slot, list) in lamps.movable_lists.iter().enumerate() {
                let bit = 1u32 << slot;
                if lamps.movable_dirty_mask & bit == 0 {
                    continue;
                }
                let pose = pose_digest(pool, &list.batches);
                let Some(drawn) = &mut lamps.slot_cache[slot] else {
                    continue;
                };
                if checks & bit != 0 && pose.is_some() && drawn.pose == pose {
                    lamps.movable_dirty_mask &= !bit;
                    lamps.copy_static_mask &= !bit;
                    lamps.dirty_mask &= !bit;
                    lamps.unconfirmed &= !bit;
                    extracted.telemetry.local_shadow_renders -= 1;
                    extracted.telemetry.local_shadow_cache_hits += 1;
                }
                drawn.pose = pose;
            }
        }
    }
}
