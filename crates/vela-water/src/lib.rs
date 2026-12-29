//! Y-up water surfaces. Positions, wavelengths and optical paths are in metres.
use glam::{Vec2, Vec3};
use std::f32::consts::TAU;
#[cfg(feature = "droplet")]
pub mod droplet;
#[cfg(feature = "droplet")]
pub use droplet::Droplet;
#[cfg(feature = "ripples")]
pub mod ripples;
#[cfg(feature = "ripples")]
pub use ripples::Ripples;

pub const MAX_WAVES: usize = 8;
#[derive(Clone, Copy, Debug, Default)]
pub struct Wave {
    pub direction: Vec2,
    pub k: f32,
    pub amplitude: f32,
    pub horizontal: f32,
    pub omega: f32,
    pub phase: f32,
}
#[derive(Clone, Copy, Debug)]
pub struct Surface {
    pub position: Vec3,
    pub normal: Vec3,
    pub velocity: Vec3,
    pub depth: f32,
    /// Local horizontal area ratio. Small values indicate breaking crests.
    pub jacobian: f32,
}
#[derive(Clone, Debug)]
pub struct Water {
    pub level: f32,
    pub depth: f32,
    pub current: Vec2,
    pub waves: Vec<Wave>,
    pub absorption: Vec3,
    pub scatter: Vec3,
    pub roughness: f32,
}
impl Water {
    pub fn still(depth: f32) -> Self {
        Self {
            level: 0.,
            depth: depth.max(0.001),
            current: Vec2::ZERO,
            waves: Vec::with_capacity(MAX_WAVES),
            absorption: Vec3::new(0.65, 0.16, 0.09),
            scatter: Vec3::new(0.006, 0.11, 0.19),
            roughness: 0.04,
        }
    }
    /// Finite-depth gravity waves. Bound the sum of horizontal steepnesses
    /// below one so the Lagrangian map remains invertible.
    pub fn add_wave(
        &mut self,
        direction: Vec2,
        wavelength: f32,
        amplitude: f32,
        steepness: f32,
        phase: f32,
    ) -> bool {
        let Some(direction) = direction.try_normalize() else {
            return false;
        };
        if self.waves.len() >= MAX_WAVES
            || !wavelength.is_finite()
            || wavelength <= 0.
            || !amplitude.is_finite()
            || amplitude <= 0.
            || !phase.is_finite()
            || !(0. ..=0.9).contains(&steepness)
        {
            return false;
        }
        let used = self.waves.iter().map(|w| w.k * w.horizontal).sum::<f32>();
        let k = TAU / wavelength;
        if used + steepness > 0.9 || !(k * 9.81).is_finite() {
            return false;
        }
        self.waves.push(Wave {
            direction,
            k,
            amplitude,
            horizontal: steepness / k,
            omega: (9.81 * k * (k * self.depth).tanh()).sqrt(),
            phase,
        });
        true
    }
    pub fn ocean() -> Self {
        let mut w = Self::still(12.);
        w.absorption = Vec3::new(0.58, 0.21, 0.095);
        w.scatter = Vec3::new(0.003, 0.065, 0.155);
        w.roughness = 0.24;
        for (angle, length, height, steep, phase) in [
            (0.18, 5.3, 0.29, 0.31, 0.),
            (0.83, 3.1, 0.142, 0.19, 1.8),
            (-0.39, 1.82, 0.058, 0.125, 2.7),
            (1.48, 1.16, 0.031, 0.09, 5.),
            (-0.67, 0.72, 0.018, 0.055, 0.9),
            (0.44, 0.47, 0.009, 0.04, 3.6),
        ] {
            w.add_wave(Vec2::from_angle(angle), length, height, steep, phase);
        }
        w
    }
    pub fn lake() -> Self {
        let mut w = Self::still(2.);
        w.add_wave(Vec2::X, 2.8, 0.038, 0.045, 0.);
        w.add_wave(Vec2::new(0.3, 1.), 1.35, 0.018, 0.031, 1.);
        w.add_wave(Vec2::new(1., -0.8), 0.59, 0.006, 0.022, 4.);
        w
    }
    pub fn river(current: Vec2) -> Self {
        let mut w = Self::still(0.84);
        w.current = current;
        w.absorption = Vec3::new(1.3, 0.41, 0.59);
        w.scatter = Vec3::new(0.014, 0.18, 0.12);
        w.roughness = 0.16;
        let dir = current.try_normalize().unwrap_or(Vec2::X);
        for (angle, length, amplitude, steep) in [
            (0.1, 1.52, 0.079, 0.18),
            (-0.6, 0.95, 0.046, 0.15),
            (0.97, 0.63, 0.028, 0.12),
            (2.4, 0.4, 0.014, 0.06),
        ] {
            w.add_wave(
                Vec2::from_angle(angle).rotate(-dir),
                length,
                amplitude,
                steep,
                length,
            );
        }
        w
    }
    /// Move the surface by `by` together with its waves: the same water in new coordinates.
    /// After `Scene::rebase_origin` that is the old origin less the new one.
    pub fn shift_origin(&mut self, by: Vec3) {
        self.level += by.y;
        let [x, _, z] = by.to_array().map(f64::from);
        for w in &mut self.waves {
            let along = x * f64::from(w.direction.x) + z * f64::from(w.direction.y);
            let phase = f64::from(w.phase) - f64::from(w.k) * along;
            w.phase = phase.rem_euclid(std::f64::consts::TAU) as f32;
        }
    }
    /// Conservative world Y bound for broad-phase collision rejection.
    pub fn crest(&self) -> f32 {
        self.waves
            .iter()
            .fold(self.level, |y, w| y + w.amplitude.abs())
    }
    pub fn transmittance(&self, distance: f32) -> Vec3 {
        (-self.absorption * distance.max(0.)).exp()
    }
    /// Evaluate a mesh vertex at its undisplaced XZ anchor. Velocity follows
    /// the moving parcel, not a stationary height probe.
    pub fn vertex(&self, anchor: Vec2, seconds: f32) -> Surface {
        let mut position = Vec3::new(anchor.x, self.level, anchor.y);
        let mut velocity = Vec3::new(self.current.x, 0., self.current.y);
        let (mut dx, mut dz) = (Vec3::X, Vec3::Z);
        for w in &self.waves {
            let dir = Vec3::new(w.direction.x, 0., w.direction.y);
            let angle = w.k * w.direction.dot(anchor - self.current * seconds) + w.phase
                - w.omega * seconds;
            let (s, c) = angle.sin_cos();
            position += dir * (w.horizontal * c) + Vec3::Y * (w.amplitude * s);
            let derivative = Vec3::Y * (w.amplitude * c) - dir * (w.horizontal * s);
            velocity -= derivative * w.omega;
            dx += derivative * (w.k * w.direction.x);
            dz += derivative * (w.k * w.direction.y);
        }
        let area = dz.cross(dx);
        Surface {
            position,
            velocity,
            normal: area.normalize_or_zero(),
            depth: (position.y - self.level + self.depth).max(0.),
            jacobian: area.y,
        }
    }
    /// Invert horizontal displacement for collisions and buoyancy. Solve the
    /// symmetric 2x2 Jacobian, not just height at the undisplaced coordinate.
    pub fn sample(&self, xz: Vec2, seconds: f32) -> Surface {
        let mut p = xz;
        for _ in 0..5 {
            let mut error = p - xz;
            let mut a = Vec2::X;
            let mut b = Vec2::Y;
            for w in &self.waves {
                let (s, c) = (w.k * w.direction.dot(p - self.current * seconds) + w.phase
                    - w.omega * seconds)
                    .sin_cos();
                error += w.direction * (w.horizontal * c);
                let slope = w.direction * (w.k * w.horizontal * s);
                a -= slope * w.direction.x;
                b -= slope * w.direction.y;
            }
            if error.length_squared() < 1e-12 {
                break;
            }
            p -= Vec2::new(error.perp_dot(b), a.perp_dot(error)) / a.perp_dot(b).max(1e-5);
        }
        self.vertex(p, seconds)
    }
}
