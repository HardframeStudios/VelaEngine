//! The froxel history of a scene whose origin moves.

use crate::{
    gpu_volumetric::{FroxelHistoryKey, VolumetricGpuState},
    volumetric::FogSettings,
};
use glam::{Mat4, Vec3};
use std::num::NonZeroU32;

/// More than rounding turns a sun by when its place and its target get new coordinates, for
/// a target at least four metres away and a kilometre from the origin. The disk is 90 times wider.
pub const SHIFTED_SUN_SLACK: f32 = 1e-4;

impl FroxelHistoryKey {
    /// Whether the sun of the history shines from `next`.
    pub fn same_sun(&self, next: Vec3) -> bool {
        let old = self.sun.direction;
        old == next || self.sun_slack > 0. && old.distance(next) <= self.sun_slack
    }

    /// Whether the history holds the same fog as `next`.
    pub fn same_fog(&self, next: &FogSettings) -> bool {
        let mut fog = self.fog;
        for (old, new) in fog.layers.iter_mut().zip(&next.layers) {
            if (old.height - new.height).abs() <= self.height_slack {
                old.height = new.height;
            }
        }
        fog == *next
    }
}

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
            key.sun_slack = SHIFTED_SUN_SLACK;
            for layer in &mut key.fog.layers {
                let old = layer.height;
                layer.height -= shift.y;
                let rounding = 4. * f32::EPSILON * old.abs().max(layer.height.abs());
                key.height_slack = key.height_slack.max(rounding);
            }
        }
    }
}
