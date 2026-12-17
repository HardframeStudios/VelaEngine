//! Right-handed listener space, local -Z forward. Velocities are world m/s.
use crate::Frame;
use glam::{Quat, Vec3};
#[derive(Clone, Copy, Debug)]
pub struct Listener {
    pub position: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
    pub sound_speed: f32,
}
impl Default for Listener {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            velocity: Vec3::ZERO,
            sound_speed: 343.,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Emitter {
    pub position: Vec3,
    pub velocity: Vec3,
    pub reference_distance: f32,
    pub rolloff: f32,
    pub doppler_factor: f32,
}
impl Default for Emitter {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            reference_distance: 1.,
            rolloff: 1.,
            doppler_factor: 1.,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Field {
    pub direction: Vec3,
    pub pan: Frame,
    pub attenuation: f32,
    pub doppler: f32,
}
impl Listener {
    pub fn field(&self, source: Emitter) -> Field {
        let delta = source.position - self.position;
        let axis = delta.normalize_or_zero();
        let direction = self.rotation.conjugate() * axis;
        let x = direction.x.clamp(-1., 1.);
        let pan = [((1. - x) * 0.5).sqrt(), ((1. + x) * 0.5).sqrt()];
        let near = source.reference_distance.max(0.001);
        let attenuation = near / (near + source.rolloff.max(0.) * (delta.length() - near).max(0.));
        let c = self.sound_speed.max(1.);
        let radial =
            |v: Vec3| (axis.dot(v) * source.doppler_factor.max(0.)).clamp(-0.95 * c, 0.95 * c);
        let doppler = ((c + radial(self.velocity)) / (c + radial(source.velocity))).clamp(0.25, 4.);
        Field {
            direction,
            pan,
            attenuation,
            doppler,
        }
    }
}
