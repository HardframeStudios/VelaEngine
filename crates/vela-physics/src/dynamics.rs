//! Optional translation-only sphere bodies. Static-world CCD, no angular
//! integration, articulated rigs, or general dynamic pair solver.
use crate::{Capsule, Collider, Filter, SpatialWorld, Sphere, SweepHit, solver::Distance};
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
        delta: Vec3,
        filter: Filter,
        acceleration_step: Option<Vec3>,
    ) -> Vec3 {
        self.sweep_integrated_with(delta, acceleration_step, |cap, d| {
            world.sweep_capsule(cap, d, filter)
        })
    }
    /// Swept motion using a custom capsule sweep source (e.g. a shared island collider slice).
    pub fn sweep_integrated_with(
        &mut self,
        mut delta: Vec3,
        acceleration_step: Option<Vec3>,
        mut sweep: impl FnMut(Capsule, Vec3) -> Option<(u32, SweepHit)>,
    ) -> Vec3 {
        let physical = acceleration_step.is_some();
        let mut force_step = acceleration_step.unwrap_or_default();
        if !self.valid() || !(self.sphere.center + delta).is_finite() {
            return Vec3::ZERO;
        }
        let mut travel = Vec3::ZERO;
        for _ in 0..4 {
            let Some((_, hit)) = sweep(self.sphere.into(), delta) else {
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
/// Solver options for [`Dynamics::step`].
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "serde-strict", serde(deny_unknown_fields))]
pub struct DynamicsConfig {
    /// Sweep every constraint projection against the world (default `true` for strict wall blocking).
    /// Setting `false` runs fast unswept PBD distance iterations followed by one sweep per moving body.
    pub swept_constraints: bool,
    /// When `swept_constraints` is `false`, skip per-body sweeps if the entire moving island's
    /// swept AABB does not overlap any collider in the world.
    pub island_broadphase: bool,
}
impl Default for DynamicsConfig {
    fn default() -> Self {
        Self {
            swept_constraints: true,
            island_broadphase: true,
        }
    }
}

#[derive(Default)]
pub struct Dynamics {
    pub bodies: Vec<Body>,
    pub constraints: Vec<Distance>,
    pub filter: Filter,
    pub config: DynamicsConfig,
    /// Pre-step sphere centers populated on the unswept fast path (`config.swept_constraints == false`,
    /// zero per-step allocations). Left untouched when `config.swept_constraints == true`.
    pub prev_centers: Vec<Vec3>,
    /// Shared island broadphase collider cache reused across unswept steps.
    pub scratch_colliders: Vec<Collider>,
}
impl Dynamics {
    pub fn step(&mut self, world: &SpatialWorld, gravity: Vec3, dt: f32, iterations: u32) {
        if dt <= 0. || !dt.is_finite() || !gravity.is_finite() {
            return;
        }
        if self.config.swept_constraints {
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
            return;
        }

        // Fast unswept XPBD/PBD path: one AABB broadphase test + at most one sweep per moving node.
        let acceleration_step = gravity * dt;
        self.prev_centers.clear();
        self.prev_centers.reserve(self.bodies.len());
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut any_moving = false;
        for body in &mut self.bodies {
            self.prev_centers.push(body.sphere.center);
            if body.inverse_mass > 0. && body.valid() {
                let velocity = body.velocity + acceleration_step;
                let step = velocity * dt;
                if step.is_finite() {
                    body.velocity = velocity;
                    body.sphere.center += step;
                    let r = Vec3::splat(body.sphere.radius);
                    lo = lo.min(body.sphere.center - r);
                    hi = hi.max(body.sphere.center + r);
                    any_moving = true;
                }
            }
        }
        for _ in 0..iterations {
            for constraint in &self.constraints {
                constraint.solve_unswept(&mut self.bodies);
            }
        }
        if !any_moving {
            return;
        }
        for (body, &prev) in self.bodies.iter().zip(&self.prev_centers) {
            if body.inverse_mass > 0. && body.valid() {
                let r = Vec3::splat(body.sphere.radius);
                lo = lo.min(prev - r).min(body.sphere.center - r);
                hi = hi.max(prev + r).max(body.sphere.center + r);
            }
        }
        const SHARED_SLICE_LIMIT: usize = 64;
        self.scratch_colliders.clear();
        let (island_hit, use_shared) =
            if self.config.island_broadphase && lo.is_finite() && hi.is_finite() {
                let pad = Vec3::splat(1e-3);
                let mut overflow = false;
                world.query_limits([lo - pad, hi + pad], self.filter, |c| {
                    if self.scratch_colliders.len() < SHARED_SLICE_LIMIT {
                        self.scratch_colliders.push(*c);
                    } else {
                        overflow = true;
                    }
                });
                (!self.scratch_colliders.is_empty(), !overflow)
            } else {
                (true, false)
            };
        let inv_dt = 1. / dt;
        for (body, &prev) in self.bodies.iter_mut().zip(&self.prev_centers) {
            if body.inverse_mass <= 0. || !body.valid() {
                continue;
            }
            let target = body.sphere.center;
            let delta = target - prev;
            if island_hit && delta.is_finite() {
                body.sphere.center = prev;
                let travel = if use_shared {
                    body.sweep_integrated_with(delta, Some(acceleration_step), |cap, d| {
                        SpatialWorld::sweep_capsule_slice(&self.scratch_colliders, cap, d)
                    })
                } else {
                    body.sweep_integrated(world, delta, self.filter, Some(acceleration_step))
                };
                let corrected = (travel - (body.velocity * dt)).clamp_length_max(50. * dt) * inv_dt;
                let velocity = body.velocity + corrected;
                if velocity.is_finite() {
                    body.velocity = velocity;
                }
            } else if delta.is_finite() {
                let velocity = (delta * inv_dt).clamp_length_max(50. + body.velocity.length());
                if velocity.is_finite() {
                    body.velocity = velocity;
                }
            }
        }
    }
}
