//! Right-handed listener space, local -Z forward. Velocities are world m/s.
use crate::Frame;
use glam::{Quat, Vec3};
#[derive(Clone, Copy, Debug, PartialEq)]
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
#[derive(Clone, Copy, Debug, PartialEq)]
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
        self.try_field(source).unwrap_or(Field {
            direction: Vec3::ZERO,
            pan: [0.; 2],
            attenuation: 0.,
            doppler: 1.,
        })
    }

    /// Invalid spatial controls pause a voice, unlike a valid but distant
    /// source whose attenuation rounds to zero and whose clock keeps running.
    #[inline]
    pub fn try_field(&self, source: Emitter) -> Option<Field> {
        if !source.position.is_finite()
            || !self.position.is_finite()
            || !self.rotation.is_normalized()
            || !source.velocity.is_finite()
            || !self.velocity.is_finite()
            || !self.sound_speed.is_finite()
            || !source.reference_distance.is_finite()
            || !source.rolloff.is_finite()
            || !source.doppler_factor.is_finite()
        {
            return None;
        }
        // Widen before subtracting: even two finite f32 positions can be
        // farther apart than f32::MAX. Only the unit direction goes back to f32.
        let delta: [f64; 3] =
            std::array::from_fn(|i| f64::from(source.position[i]) - f64::from(self.position[i]));
        let distance = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
        let axis = if distance > 0. {
            let inverse = distance.recip();
            delta.map(|x| x * inverse)
        } else {
            [0.; 3]
        };
        let direction = self.rotation.conjugate() * Vec3::from_array(axis.map(|x| x as f32));
        let x = direction.x.clamp(-1., 1.);
        let pan = [((1. - x) * 0.5).sqrt(), ((1. + x) * 0.5).sqrt()];
        let near = f64::from(source.reference_distance.max(0.001));
        let attenuation = if source.rolloff > 0. && distance > near {
            (near / (near + f64::from(source.rolloff) * (distance - near))) as f32
        } else {
            1.
        };
        let doppler = if source.doppler_factor > 0. {
            // Keep the projection, scaling and ratio wide until after clamping.
            let c = f64::from(self.sound_speed.max(1.));
            let radial = |v: Vec3| {
                let speed = axis
                    .into_iter()
                    .zip(v.to_array())
                    .map(|(n, u)| n * f64::from(u))
                    .sum::<f64>();
                (speed * f64::from(source.doppler_factor)).clamp(-0.95 * c, 0.95 * c)
            };
            ((c + radial(self.velocity)) / (c + radial(source.velocity))).clamp(0.25, 4.) as f32
        } else {
            1.
        };
        Some(Field {
            direction,
            pan,
            attenuation,
            doppler,
        })
    }
}
