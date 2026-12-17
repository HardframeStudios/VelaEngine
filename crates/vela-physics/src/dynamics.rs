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
    pub fn impulse(&mut self, impulse: Vec3) {
        self.velocity += impulse * self.inverse_mass;
    }
    pub fn move_in(&mut self, world: &SpatialWorld, delta: Vec3, filter: Filter) {
        self.move_projected(world, delta, filter);
    }
    /// Return only travel that can contribute to a constraint velocity.
    /// Skin and depenetration are positional, and travel into a contact
    /// before impact must not reintroduce a blocked velocity afterwards.
    pub fn move_projected(
        &mut self,
        world: &SpatialWorld,
        mut delta: Vec3,
        filter: Filter,
    ) -> Vec3 {
        let mut travel = Vec3::ZERO;
        for _ in 0..4 {
            let Some((_, hit)) = world.sweep_capsule(self.sphere.into(), delta, filter) else {
                let before = self.sphere.center;
                self.sphere.center += delta;
                return travel + (self.sphere.center - before);
            };
            let n = hit.contact.normal;
            let step = delta * hit.fraction;
            self.sphere.center += step + n * (hit.contact.depth + 1e-4);
            travel += step;
            travel -= n * travel.dot(n).min(0.);
            let respond = |v: Vec3| {
                let vn = v.dot(n);
                if vn >= 0. {
                    return v;
                }
                let tangent = v - n * vn;
                let bounce = self.restitution.clamp(0., 1.);
                let drag = (-vn * (1. + bounce) * self.friction.max(0.)).min(tangent.length());
                tangent - tangent.normalize_or_zero() * drag - n * vn * bounce
            };
            self.velocity = respond(self.velocity);
            delta = respond(delta) * (1. - hit.fraction);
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
        for body in &mut self.bodies {
            if body.inverse_mass > 0. {
                body.velocity += gravity * dt;
                body.move_in(world, body.velocity * dt, self.filter);
            }
        }
        for _ in 0..iterations {
            for constraint in &self.constraints {
                constraint.solve(&mut self.bodies, world, self.filter, dt);
            }
        }
    }
}
