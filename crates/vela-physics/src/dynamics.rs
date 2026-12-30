//! Optional translation-only sphere bodies. Static-world CCD, no angular
//! integration, articulated rigs, or general dynamic pair solver.
use crate::{Capsule, Collider, Filter, SpatialWorld, Sphere, SweepHit, solver::Distance};
use glam::{Vec3, Vec3A};
#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub sphere: Sphere,
    /// Velocity at the end of the last tick, not the mean over it.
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
        self.sweep_mean_delta(world, delta, filter, physical.then_some(Vec3::ZERO))
    }
    /// One tick of motion by `delta`. `acceleration_step` is the velocity added by forces during
    /// this tick, `velocity` already includes it, and `delta` is the mean velocity times `dt`:
    /// `(velocity - acceleration_step * 0.5) * dt`. With `velocity * dt` a bounce ends too low.
    /// `None` denotes a positional constraint rather than physical motion.
    pub fn sweep_mean_delta(
        &mut self,
        world: &SpatialWorld,
        delta: Vec3,
        filter: Filter,
        acceleration_step: Option<Vec3>,
    ) -> Vec3 {
        self.sweep_mean_delta_with(delta, acceleration_step, |cap, d| {
            world.sweep_capsule(cap, d, filter)
        })
    }
    /// Like [`Self::sweep_mean_delta`], with a custom capsule sweep source.
    pub fn sweep_mean_delta_with(
        &mut self,
        delta: Vec3,
        acceleration_step: Option<Vec3>,
        sweep: impl FnMut(Capsule, Vec3) -> Option<(u32, SweepHit)>,
    ) -> Vec3 {
        if !self.valid() {
            return Vec3::ZERO;
        }
        self.sweep_tick(delta, acceleration_step, self.restitution, 0., sweep)
    }
    /// One tick of motion under constant acceleration. On entry `velocity` already
    /// includes `acceleration_step`, and `delta` is the mean velocity times `dt`.
    /// A contact splits the tick at the moment of touch, so a bounce neither gains nor
    /// loses speed with the tick length. With `dt == 0` the path after a contact ignores
    /// the acceleration still to come; the velocity does not. The body must be `valid`.
    #[doc(hidden)]
    #[inline]
    pub fn sweep_tick(
        &mut self,
        delta: Vec3,
        acceleration_step: Option<Vec3>,
        restitution: f32,
        dt: f32,
        sweep: impl FnMut(Capsule, Vec3) -> Option<(u32, SweepHit)>,
    ) -> Vec3 {
        self.sweep_rebound(delta, acceleration_step, restitution, dt, sweep)
            .0
    }

    /// The projected travel and whether the outgoing normal speed at an
    /// impact cleared the same threshold as a new bounce.
    #[inline(always)]
    pub fn sweep_rebound(
        &mut self,
        delta: Vec3,
        acceleration_step: Option<Vec3>,
        sweep: impl FnMut(Capsule, Vec3) -> Option<(u32, SweepHit)>,
    ) -> Vec3 {
        if !self.valid() {
            return Vec3::ZERO;
        }
        self.sweep_tick(delta, acceleration_step, self.restitution, 0., sweep)
    }
    /// One tick of motion under constant acceleration. On entry `velocity` already
    /// includes `acceleration_step`, and `delta` is the mean velocity times `dt`.
    /// A contact splits the tick at the moment of touch, so a bounce neither gains nor
    /// loses speed with the tick length. With `dt == 0` the path after a contact ignores
    /// the acceleration still to come; the velocity does not. The body must be `valid`.
    #[doc(hidden)]
    pub fn sweep_tick(
        &mut self,
        mut delta: Vec3,
        acceleration_step: Option<Vec3>,
        restitution: f32,
        mut dt: f32,
        mut sweep: impl FnMut(Capsule, Vec3) -> Option<(u32, SweepHit)>,
    ) -> (Vec3, bool) {
        /// Gap left to the surface, so that the next sweep does not start inside it.
        const CLEARANCE: f32 = 1e-4;
        const BOUNCE_SPEED: f32 = 0.5;
        let physical = acceleration_step.is_some();
        let mut force_step = acceleration_step.unwrap_or_default();
        if !(self.sphere.center + delta).is_finite() {
            return (Vec3::ZERO, false);
        }
        let mut bounced = false;
        let mut travel = Vec3::ZERO;
        for _ in 0..4 {
            let Some((_, hit)) = sweep(self.sphere.into(), delta) else {
                let before = self.sphere.center;
                self.sphere.center += delta;
                return (travel + (self.sphere.center - before), bounced);
            };
            let n = hit.contact.normal;
            let step = delta * hit.fraction;
            travel += step;
            travel -= n * travel.dot(n).min(0.);
            let lift = n * (hit.contact.depth + CLEARANCE);
            if !physical {
                self.velocity -= n * self.velocity.dot(n).min(0.);
                delta = (delta - n * delta.dot(n).min(0.)) * (1. - hit.fraction);
                if delta == Vec3::ZERO && hit.contact.depth == 0. {
                    self.sphere.center += step;
                    break;
                }
                self.sphere.center += step + lift;
                continue;
            }
            let respond = |v: Vec3, bounce: f32| {
                let n = Vec3A::from(n);
                let vn = Vec3A::from(v).dot(n);
                if vn >= 0. {
                    return v;
                }
                let tangent = Vec3A::from(v) - n * vn;
                let drag = -vn * (1. + bounce) * self.friction.max(0.);
                let length = tangent.length();
                let keep = if length > 0. {
                    1. - (drag / length).min(1.)
                } else {
                    1.
                };
                Vec3::from(tangent * keep - n * (vn * bounce))
            };
            // Speed into the surface at the touch, from the energy over the distance
            // covered: v^2 = v0^2 + 2 a s. `touch` is the share of the tick before it.
            let start = (self.velocity - force_step).dot(n);
            let pull = force_step.dot(n);
            let mean = start + pull * 0.5;
            let (impact, touch) = if mean < 0. {
                let impact = (start * start + 2. * pull * mean * hit.fraction)
                    .max(0.)
                    .sqrt();
                // Two forms of one root: each adds terms of the same sign.
                let touch = if impact == 0. {
                    hit.fraction
                } else if start > 0. {
                    -(impact + start) / pull
                } else {
                    2. * mean * hit.fraction / (start - impact)
                };
                (impact, touch.clamp(0., 1.))
            } else {
                (0., hit.fraction)
            };
            let bounce = if impact > BOUNCE_SPEED {
                restitution.clamp(0., 1.)
            } else {
                0.
            };
            let rest = 1. - touch;
            // The sweep follows a straight line, so at the touch the slide along the
            // surface is off by the bend of the true path. The rest of the tick makes it up.
            let bend = delta * (touch - hit.fraction) - force_step * (0.5 * touch * rest * dt);
            let bend = bend - n * bend.dot(n);
            if bounce > 0. {
                // Small rebounds settle within the contact regime. Leave the
                // ordinary distance solve alone for these and for free flight.
                bounced |= bounce * impact > BOUNCE_SPEED;
                // Only the speed at the touch is reflected. The acceleration of the
                // rest of the tick then acts on the way out.
                let left = force_step * rest;
                self.velocity = respond(self.velocity - left, bounce) + left;
                delta = (respond(delta + force_step * ((touch - 0.5) * dt), bounce)
                    + left * (0.5 * dt))
                    * rest
                    + bend;
                // The gap is part of the way out, or every bounce would end higher.
                delta -= n * delta.dot(n).clamp(0., CLEARANCE);
                force_step = left;
            } else {
                // The surface carries the body: what still pushes into it is lost, but
                // takes part in friction.
                self.velocity = respond(self.velocity, 0.);
                let slide = respond(delta + force_step * (0.5 * touch * dt), 0.);
                // A body that friction stops needs neither the rest of the path nor a sweep for it.
                delta = if slide == Vec3::ZERO {
                    slide
                } else {
                    slide * rest + bend
                };
                force_step = (force_step - n * pull.min(0.)) * rest;
            }
            dt *= rest;
            if delta == Vec3::ZERO && hit.contact.depth == 0. {
                self.sphere.center += step;
                break;
            }
            self.sphere.center += step + lift;
            // A body at rest overlaps by a rounding error: no path is left to sweep.
            if delta == Vec3::ZERO && hit.contact.depth <= CLEARANCE {
                break;
            }
        }
        (travel, bounced)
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
    /// A body that a link pulls in that tick then does not bounce.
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
    /// Scratch flags for this tick's swept rebounds, populated only on a bounce.
    pub rebounds: Vec<bool>,
    /// Shared island broadphase collider cache reused across unswept steps.
    pub scratch_colliders: Vec<Collider>,
}
impl Dynamics {
    pub fn step(&mut self, world: &SpatialWorld, gravity: Vec3, dt: f32, iterations: u32) {
        if dt <= 0. || !dt.is_finite() || !gravity.is_finite() {
            return;
        }
        let acceleration_step = gravity * dt;
        // The mean velocity over a tick is half a step behind the final one.
        let half_step = acceleration_step * 0.5;
        if self.config.swept_constraints {
            self.rebounds.clear();
            let count = self.bodies.len();
            for (i, body) in self.bodies.iter_mut().enumerate() {
                if body.inverse_mass > 0. && body.valid() {
                    let velocity = body.velocity + acceleration_step;
                    let delta = (velocity - half_step) * dt;
                    if delta.is_finite() {
                        body.velocity = velocity;
                        let (_, bounced) = body.sweep_rebound(
                            delta,
                            Some(acceleration_step),
                            body.restitution,
                            dt,
                            |cap, d| world.sweep_capsule(cap, d, self.filter),
                        );
                        if bounced && !self.constraints.is_empty() {
                            self.rebounds.resize(count, false);
                            self.rebounds[i] = true;
                        }
                    }
                }
            }
            if !self.rebounds.is_empty() {
                for _ in 0..iterations {
                    for &c in &self.constraints {
                        let Ok([a, b]) = self.rebounds.get_disjoint_mut([c.a, c.b]) else {
                            continue;
                        };
                        if *a || *b {
                            // Each projection transmits the rebound to the next link.
                            *a = true;
                            *b = true;
                            c.project::<true>(&mut self.bodies, world, self.filter, dt);
                        } else {
                            c.solve(&mut self.bodies, world, self.filter, dt);
                        }
                    }
                }
                return;
            }
            for _ in 0..iterations {
                for constraint in &self.constraints {
                    constraint.solve(&mut self.bodies, world, self.filter, dt);
                }
            }
            return;
        }

        // Fast unswept XPBD/PBD path: one AABB broadphase test + at most one sweep per moving node.
        self.prev_centers.clear();
        self.prev_centers.reserve(self.bodies.len());
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        let mut any_moving = false;
        for body in &mut self.bodies {
            self.prev_centers.push(body.sphere.center);
            if body.inverse_mass > 0. && body.valid() {
                let velocity = body.velocity + acceleration_step;
                let step = (velocity - half_step) * dt;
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
            // What the links added to free flight. Exactly zero for a body without links.
            let flight = (body.velocity - half_step) * dt;
            let correction = body.sphere.center - (prev + flight);
            let link = (correction * inv_dt).clamp_length_max(50.);
            let velocity = body.velocity + link;
            if !velocity.is_finite() {
                continue;
            }
            body.velocity = velocity;
            if island_hit {
                body.sphere.center = prev;
                let delta = flight + correction;
                // Links are solved before the sweep here. A bounce would stretch them again,
                // and the next tick would turn the stretch into speed.
                let bounce = if link == Vec3::ZERO {
                    body.restitution
                } else {
                    0.
                };
                if use_shared {
                    body.sweep_tick(delta, Some(acceleration_step), bounce, dt, |cap, d| {
                        SpatialWorld::sweep_capsule_slice(&self.scratch_colliders, cap, d)
                    });
                } else {
                    body.sweep_tick(delta, Some(acceleration_step), bounce, dt, |cap, d| {
                        world.sweep_capsule(cap, d, self.filter)
                    });
                }
            }
        }
    }
}
