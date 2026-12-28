//! The froxel history of a scene whose origin moves.

use crate::gpu_volumetric::VolumetricGpuState;
use glam::{Mat4, Vec3};
use std::num::NonZeroU32;

impl VolumetricGpuState {
    /// Take the froxel history along when the origin of `scene` has moved since the last frame.
    /// The froxels hang on the camera, so only the coordinates of the old view change: what is
    /// at `p` now was at `p + shift`. Call before [`LitRenderer::upload_volumetrics`].
    ///
    /// [`LitRenderer::upload_volumetrics`]: crate::gpu::LitRenderer::upload_volumetrics
    pub fn follow_origin(&mut self, scene: NonZeroU32, origin: [f64; 3]) {
        let Some((id, old)) = self.history_origin.replace((scene, origin)) else {
            return;
        };
        if id != scene || old == origin {
            return;
        }
        let shift = Vec3::from_array(std::array::from_fn(|i| (origin[i] - old[i]) as f32));
        self.prev_clip *= Mat4::from_translation(shift);
        if let Some(key) = &mut self.history_key {
            key.camera.eye -= shift;
        }
    }
}
