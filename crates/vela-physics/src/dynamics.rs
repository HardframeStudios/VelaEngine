//! Optional translation-only sphere bodies. Static-world CCD, no angular
//! integration, articulated rigs, or general dynamic pair solver.
use crate::{Filter, SpatialWorld, Sphere, solver::Distance};
use glam::Vec3;
#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub sphere: Sphere,
    pub velocity: Vec3,
    /// Zero pins a body, e.g. a rope endpoint.
    pub inverse_mass: f32,
    pub restitution: f32,
    pub friction: f32,
}
impl Body {
    pub fn valid(&self) -> bool {
        crate::Capsule::from(self.sphere).valid()
            && self.velocity.is_finite()
            && self.inverse_mass.is_finite()
            && self.inverse_mass >= 0.
            && self.friction.is_finite()
            && self.restitution.is_finite()
    }
    pub fn impulse(&mut self, impulse: Vec3) {
        let velocity = self.velocity + impulse * self.inverse_mass;
        if self.inverse_mass > 0. && velocity.is_finite() {
            self.velocity = velocity;
        }
    }
    pub fn move_in(&mut self, world: &SpatialWorld, delta: Vec3, filter: Filter) {
        self.sweep_motion(world, delta, filter, true);
    }
    /// Return only travel that can contribute to a constraint velocity.
    /// Skin and depenetration are positional, and travel into a contact
    /// before impact must not reintroduce a blocked velocity afterwards.
    pub fn move_projected(&mut self, world: &SpatialWorld, delta: Vec3, filter: Filter) -> Vec3 {
        self.sweep_motion(world, delta, filter, false)
    }
    /// A positional constraint must not reflect the remaining correction or
    /// apply another friction impulse on every solver iteration.
    pub fn sweep_motion(
        &mut self,
        world: &SpatialWorld,
        delta: Vec3,
        filter: Filter,
        physical: bool,
    ) -> Vec3 {
        self.sweep_integrated(world, delta, filter, physical.then_some(Vec3::ZERO))
    }
    /// `acceleration_step` is the velocity added by forces during this tick.
    /// `None` denotes a positional constraint rather than physical motion.
    pub fn sweep_integrated(
        &mut self,
        world: &SpatialWorld,
        mut delta: Vec3,
        filter: Filter,
        acceleration_step: Option<Vec3>,
    ) -> Vec3 {
        let physical = acceleration_step.is_some();
        let mut force_step = acceleration_step.unwrap_or_default();
        if !self.valid() || !(self.sphere.center + delta).is_finite() {
            return Vec3::ZERO;
        }
        let mut travel = Vec3::ZERO;
        for _ in 0..4 {
            let Some((_, hit)) = world.sweep_capsule(self.sphere.into(), delta, filter) else {
                let before = self.sphere.center;
                self.sphere.center += delta;
                return travel + (self.sphere.center - before);
            };
            let n = hit.contact.normal;
            let step = delta * hit.fraction;
            travel += step;
            travel -= n * travel.dot(n).min(0.);
            // Only acceleration up to impact contributes to restitution. The
            // entire inward velocity still participates in contact and friction.
            force_step *= 1. - hit.fraction;
            let closing = -self.velocity.dot(n);
            let inward = force_step.dot(n).min(0.);
            let impact = closing + inward;
            force_step -= n * inward;
            let bounce = if physical && impact > 0.5 {
                self.restitution.clamp(0., 1.) * (impact / closing)
            } else {
                0.
            };
            let respond = |v: Vec3| {
                let vn = v.dot(n);
                if vn >= 0. {
                    return v;
                }
                let tangent = v - n * vn;
                if !physical {
                    return tangent;
                }
                let drag = (-vn * (1. + bounce) * self.friction.max(0.)).min(tangent.length());
                tangent - tangent.normalize_or_zero() * drag - n * vn * bounce
            };
            self.velocity = respond(self.velocity);
            delta = respond(delta) * (1. - hit.fraction);
            if delta == Vec3::ZERO && hit.contact.depth == 0. {
                self.sphere.center += step;
                break;
            }
            self.sphere.center += step + n * (hit.contact.depth + 1e-4);
        }
        travel
    }
}
#[derive(Default)]
pub struct Dynamics {
    pub bodies: Vec<Body>,
    pub constraints: Vec<Distance>,
    pub filter: Filter,
}
impl Dynamics {
    pub fn step(&mut self, world: &SpatialWorld, gravity: Vec3, dt: f32, iterations: u32) {
        if dt <= 0. || !dt.is_finite() || !gravity.is_finite() {
            return;
        }
        let acceleration_step = gravity * dt;
        for body in &mut self.bodies {
            if body.inverse_mass > 0. && body.valid() {
                let velocity = body.velocity + acceleration_step;
                if (velocity * dt).is_finite() {
                    body.velocity = velocity;
                    body.sweep_integrated(
                        world,
                        velocity * dt,
                        self.filter,
                        Some(acceleration_step),
                    );
                }
            }
        }
        for _ in 0..iterations {
            for constraint in &self.constraints {
                constraint.solve(&mut self.bodies, world, self.filter, dt);
            }
        }
    }
}
