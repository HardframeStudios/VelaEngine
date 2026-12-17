use crate::{Capsule, Filter, SpatialWorld};
use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct Character {
    pub body: Capsule,
    pub filter: Filter,
    pub ground: Option<Vec3>,
    pub vertical_speed: f32,
    pub gravity: f32,
    pub jump_speed: f32,
    /// Maximum climb angle in radians.
    pub slope_limit: f32,
    pub snap: f32,
    pub skin: f32,
}
impl Character {
    pub fn new(body: Capsule) -> Self {
        Self {
            body,
            filter: Default::default(),
            ground: None,
            vertical_speed: 0.,
            gravity: 19.6,
            jump_speed: 6.2,
            slope_limit: 45_f32.to_radians(),
            snap: 0.12,
            skin: 0.001,
        }
    }
    pub fn feet(&self) -> Vec3 {
        self.body.center - Vec3::Y * (self.body.radius + self.body.half_segment)
    }
    /// Consume world-space horizontal *displacement* (e.g. root motion) at a
    /// fixed tick. The controller owns gravity, slope projection and jumping.
    pub fn step(&mut self, world: &SpatialWorld, motion: Vec3, jump: bool, dt: f32) -> Vec3 {
        if !dt.is_finite() || dt <= 0. || !motion.is_finite() || !self.body.valid() {
            return Vec3::ZERO;
        }
        let start = self.body.center;
        let threshold = self.slope_limit.cos();
        let previous = self.ground.take();
        let launched = jump && previous.is_some();
        let mut delta = Vec3::new(motion.x, 0., motion.z);
        if launched {
            self.vertical_speed = self.jump_speed;
        }
        if let Some(n) = previous.filter(|n| !launched && n.y >= threshold && n.y > 0.) {
            delta.y = -delta.dot(n) / n.y;
            self.vertical_speed = 0.;
        } else {
            self.vertical_speed -= self.gravity * dt;
            delta.y = self.vertical_speed * dt;
        }
        for _ in 0..6 {
            let Some((_, hit)) = world.sweep_capsule(self.body, delta, self.filter) else {
                self.body.center += delta;
                break;
            };
            let n = hit.contact.normal;
            self.body.center += delta * hit.fraction + n * hit.contact.depth;
            delta *= 1. - hit.fraction;
            if n.y >= threshold && self.vertical_speed <= 0. {
                // Cancel the impact, but sliding can still carry us off this face.
                self.vertical_speed = 0.;
            }
            if n.y < 0. && self.vertical_speed > 0. {
                self.vertical_speed = 0.;
            }
            if n.y > 0. && n.y < threshold {
                // Remove uphill input before projecting gravity. Gravity can
                // slide down a steep face but forward intent cannot climb it.
                // Maintain clearance horizontally: adding skin along the face
                // normal would lift a character pushing against it every tick.
                let horizontal = Vec3::new(n.x, 0., n.z);
                let length = horizontal.length();
                let wall = horizontal / length;
                self.body.center += wall * (self.skin / length);
                delta -= wall * delta.dot(wall).min(0.);
                if delta.y > 0. && self.vertical_speed <= 0. {
                    delta.y = 0.;
                }
            } else {
                self.body.center += n * self.skin;
            }
            delta -= n * delta.dot(n).min(0.);
        }
        if self.vertical_speed <= 0. && !launched {
            // Only support below the resolved position authorizes a jump.
            // Even with zero skin a nonzero probe distinguishes touching from sliding.
            let probe = (self.skin * 3.).max(1e-5);
            let distance = if previous.is_some() {
                self.snap.max(probe)
            } else {
                probe
            };
            let down = Vec3::NEG_Y * distance;
            // A simultaneous steep contact is not grounds to reject a floor.
            // Still stop the snap at a genuinely earlier blocking surface.
            let mut first = 1_f32;
            let mut support = None;
            world.sweep_capsule_hits(self.body, down, self.filter, |_, hit| {
                first = first.min(hit.fraction);
                let y = hit.contact.normal.y;
                if y > 0.
                    && y >= threshold
                    && support.is_none_or(|old: crate::SweepHit| {
                        (hit.fraction, -y, -hit.contact.depth)
                            < (old.fraction, -old.contact.normal.y, -old.contact.depth)
                    })
                {
                    support = Some(hit);
                }
            });
            if let Some(hit) = support
                && (hit.fraction - first) * distance <= self.body.sweep_tolerance()
            {
                let n = hit.contact.normal;
                self.body.center.y += down.y * hit.fraction + (self.skin + hit.contact.depth) / n.y;
                self.ground = Some(n);
                self.vertical_speed = 0.;
            }
        }
        self.body.center - start
    }
}
