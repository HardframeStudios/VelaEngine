//! Opt-in reuse of a local pose at an individually certified pair of phases.
//! No asset-supplied speed or sampled compression statistic authorizes a skip.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    /// Time of the last fully evaluated pose in clip seconds.
    pub from: f64,
    /// Elapsed real seconds since that evaluation. Split on seek, rate change or wrap.
    pub elapsed: f64,
    pub rate: f64,
}
impl Step {
    pub fn to(self, duration: f64) -> Option<f64> {
        let target = self.from + self.elapsed * self.rate;
        (duration.is_finite()
            && self.elapsed.is_finite()
            && self.elapsed >= 0.
            && self.rate.is_finite()
            && (0.0..duration).contains(&self.from)
            && (0.0..duration).contains(&target))
        .then_some(target)
    }
}

/// Supplied by trusted offline validation of this exact asset and phase pair.
/// Retain only for the same skinning implementation, surface and playback path.
#[derive(Clone, Copy, Debug)]
pub struct PhaseProof {
    pub surface: Id,
    pub directory_crc: u32,
    pub clip: u32,
    pub from: f64,
    pub to: f64,
    /// Max radius about the model origin over both poses and the reference.
    pub radius_m: f64,
    /// Max vertex distance between decoded poses.
    pub displacement_m: f64,
    /// Max distance at target from the supplied samples' interpolation.
    pub codec_m: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct View {
    /// Positive view depth and distance to the optical axis of the model origin.
    pub depth_m: f64,
    pub off_axis_m: f64,
    pub near_m: f64,
    /// Upper bound on the model-to-view linear operator norm.
    pub scale: f64,
    /// Larger focal length in pixels for a perspective projection without skew.
    pub focal_px: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Reuse {
    pub enabled: bool,
    pub surface: Id,
    pub blended: bool,
    pub ik: bool,
    /// Includes unverified LOD, displacement and external morph overrides.
    pub modified: bool,
    pub view: View,
    pub tolerance_px: f64,
}
impl PhaseProof {
    /// The sphere bounds depth and off-axis distance along the entire
    /// displacement segment. Reject intersection with the near plane.
    pub fn error_px(&self, v: View) -> Option<f64> {
        if ![
            self.radius_m,
            self.codec_m,
            self.displacement_m,
            v.off_axis_m,
        ]
        .iter()
        .all(|&x| x.is_finite() && x >= 0.)
            || ![v.depth_m, v.near_m, v.focal_px, v.scale]
                .iter()
                .all(|&x| x.is_finite() && x > 0.)
        {
            return None;
        }
        let radius = (v.scale * self.radius_m).next_up();
        let depth = (v.depth_m - radius).next_down();
        if depth <= v.near_m {
            return None;
        }
        let slope = ((v.off_axis_m + radius).next_up() / depth).next_up();
        let factor = (1. + (slope * slope).next_up()).next_up().sqrt().next_up();
        let jacobian = ((v.focal_px / depth).next_up() * factor).next_up();
        let metres = ((self.codec_m + self.displacement_m).next_up() * v.scale).next_up();
        let px = (metres * jacobian).next_up();
        px.is_finite().then_some(px)
    }
}

impl BoundClip {
    /// Only call with a retained complete pose at step.from. Never advance
    /// that phase on a skip. The caller still advances the playback clock.
    pub fn can_hold(&self, step: Step, proof: &PhaseProof, policy: Reuse) -> bool {
        if !policy.enabled
            || policy.blended
            || policy.ik
            || policy.modified
            || policy.surface == [0; 32]
            || policy.surface != self.rig.surface
            || proof.surface != policy.surface
            || proof.clip != self.clip.id
            || proof.directory_crc != self.directory_crc
            || proof.from != step.from
            || !policy.tolerance_px.is_finite()
            || policy.tolerance_px <= 0.
            || self.clip.metrics.and_then(|m| m.bound).is_none()
        {
            return false;
        }
        let Ok(grid) = self.clip.grid() else {
            return false;
        };
        step.to(grid.duration()) == Some(proof.to)
            && proof
                .error_px(policy.view)
                .is_some_and(|px| px <= policy.tolerance_px)
    }
}
