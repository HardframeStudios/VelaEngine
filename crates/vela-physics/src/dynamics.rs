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
    /// When the links must not add energy, and the buffers for it. On by default.
    pub link_guard: LinkGuard,
}
/// Keeps [`Distance`] links from speeding bodies up.
///
/// A link that is still stretched after a tick corrects the rest in the next one, and the
/// correction divided by `dt` becomes velocity. Over even ticks that evens out. After a long
/// tick a short one turns the same stretch into a kick, and a hard bounce stretches a link by
/// itself. So near a body that bounced, for some steps, a link may take energy out but not put
/// it in. After an uneven tick that holds for every chain of links in the steps in which it would
/// gain energy as a whole, until none does.
///
/// The default is on: it acts after a tick more than 30 % longer or shorter than the ones before
/// and for 8 steps after a bounce. Even ticks without bounces give the same result as without it.
/// To turn it off, set [`Self::tolerance`] to `f32::INFINITY` and [`Self::bounce_steps`] to zero.
///
/// It does not make up for very long ticks: after several pauses of a second or more, each taken
/// as one tick, a rope can still gain some energy. Limit `dt` or use a fixed step.
#[derive(Clone, Debug)]
pub struct LinkGuard {
    /// A tick is uneven when it differs from [`Self::tick`] by more than this share of it.
    /// 0.3 by default, `f32::INFINITY` for no guard after uneven ticks.
    pub tolerance: f32,
    /// A tick longer than this, in seconds, is a pause: all links are guarded for
    /// [`Self::steps`] after it, whatever they do. 0.1 by default.
    pub pause: f32,
    /// How many steps in a row no chain may gain energy from its links for the guard to end.
    /// 10 by default.
    pub steps: u64,
    /// A body has bounced when a touch throws it back faster than about this, in m/s: its change
    /// of velocity times its restitution. 0.5 by default.
    pub bounce_speed: f32,
    /// How many steps the links of a body stay guarded after it bounced. The next links along
    /// the chain are guarded too, each for one step less. 8 by default, zero for no guard after
    /// bounces.
    pub bounce_steps: u64,
    /// The tick length the next ones are compared with. Zero before the first step.
    pub tick: f32,
    /// Steps so far.
    pub step: u64,
    /// All links are watched in this step.
    pub active: bool,
    /// All links are guarded up to this step after a pause.
    pub until: u64,
    /// Steps in a row in which no chain would have gained energy.
    pub calm: u64,
    /// For each body the lowest index in its chain, the bodies that links join.
    pub chains: Vec<usize>,
    /// Kinetic energy the links would add to each chain without the guard, by that index.
    pub gains: Vec<f32>,
    /// Some body is guarded after a bounce up to this step.
    pub bounce_until: u64,
    /// The links of each body are guarded up to this step.
    pub body_until: Vec<u64>,
    /// Under guard, for each body: on the swept path the velocity held back in this step, on the
    /// unswept path the velocity the links gave it. Empty without guard.
    pub pulls: Vec<Vec3>,
}
impl Default for LinkGuard {
    fn default() -> Self {
        Self {
            tolerance: 0.3,
            pause: 0.1,
            steps: 10,
            bounce_speed: 0.5,
            bounce_steps: 8,
            tick: 0.,
            step: 0,
            active: false,
            until: 0,
            calm: 0,
            chains: Vec::new(),
            gains: Vec::new(),
            bounce_until: 0,
            body_until: Vec::new(),
            pulls: Vec::new(),
        }
    }
}
impl LinkGuard {
    /// Count a step and compare its tick with the ones before.
    pub fn begin(&mut self, dt: f32) {
        self.step += 1;
        if self.tick == 0. {
            self.tick = dt;
        } else if (dt - self.tick).abs() > self.tolerance * self.tick {
            self.tick = dt;
            self.active = true;
            self.calm = 0;
            if dt > self.pause {
                self.until = self.step + self.steps;
            }
        } else if self.calm >= self.steps {
            self.active = false;
            self.calm = 0;
        }
        self.pulls.clear();
    }
    /// Find the chains. A fixed body does not join those that hang on it.
    pub fn group(&mut self, bodies: &[Body], links: &[Distance]) {
        self.chains.clear();
        self.chains.extend(0..bodies.len());
        let moves = |body: usize| bodies.get(body).is_some_and(|body| body.inverse_mass > 0.);
        for link in links.iter().filter(|link| moves(link.a) && moves(link.b)) {
            let (a, b) = (self.first(link.a), self.first(link.b));
            self.chains[a.max(b)] = a.min(b);
        }
        for body in 0..bodies.len() {
            self.chains[body] = self.chains[self.chains[body]];
        }
        self.gains.clear();
        self.gains.resize(bodies.len(), 0.);
    }
    /// The lowest index in the chain as far as it is known, for [`Self::group`].
    pub fn first(&mut self, mut body: usize) -> usize {
        while self.chains[body] != body {
            self.chains[body] = self.chains[self.chains[body]];
            body = self.chains[body];
        }
        body
    }
    /// Add `sign` times the kinetic energy of the bodies to that of their chains, each body with
    /// `extra` added to its velocity.
    pub fn count(&mut self, bodies: &[Body], sign: f32, extra: impl Fn(usize, &Body) -> Vec3) {
        for ((index, body), &chain) in bodies.iter().enumerate().zip(&self.chains) {
            if body.inverse_mass > 0. && body.valid() {
                let velocity = body.velocity + extra(index, body);
                self.gains[chain] += sign * 0.5 * velocity.length_squared() / body.inverse_mass;
            }
        }
    }
    /// Add the kinetic energy that `pull`, a change of velocity, gives each body to its chain.
    pub fn count_pulls(&mut self, bodies: &[Body], pull: impl Fn(usize, &Body) -> Vec3) {
        for ((index, body), &chain) in bodies.iter().enumerate().zip(&self.chains) {
            if body.inverse_mass > 0. && body.valid() {
                let pull = pull(index, body);
                self.gains[chain] += pull.dot(body.velocity + pull * 0.5) / body.inverse_mass;
            }
        }
    }
    /// Close the count of a step. After a pause no chain is let off.
    pub fn settle(&mut self) {
        if self.step < self.until {
            self.gains.fill(f32::INFINITY);
        }
        let calm = self.gains.iter().all(|&gain| gain <= 0.);
        self.calm = if calm { self.calm + 1 } else { 0 };
    }
    /// True for a body that may have the velocity of the plain solve in this step.
    pub fn free(&self, body: usize) -> bool {
        self.gains[self.chains[body]] <= 0.
    }
    /// Guard the links of a body that has bounced.
    #[cold]
    pub fn bounced(&mut self, body: usize) {
        self.bounce_until = self.step + self.bounce_steps;
        if let Some(until) = self.body_until.get_mut(body) {
            *until = self.bounce_until;
        }
    }
    /// Pass the guard of the bodies that bounced on along `links`, for one step less with each
    /// link. The order of the links makes no difference.
    pub fn spread(&mut self, links: &[Distance]) {
        // Each pass reaches at least one link further, and no guard outlasts more links than this.
        for _ in 0..self.bounce_steps {
            let mut spreads = false;
            for link in links {
                let Ok([a, b]) = self.body_until.get_disjoint_mut([link.a, link.b]) else {
                    continue;
                };
                let next = (*a).max(*b).saturating_sub(1);
                spreads |= next > (*a).min(*b);
                *a = (*a).max(next);
                *b = (*b).max(next);
            }
            if !spreads {
                break;
            }
        }
    }
    /// True for a link near a body that bounced a few steps ago, once [`Self::spread`] has run.
    pub fn after_bounce(&self, link: &Distance) -> bool {
        let until = |body: usize| self.body_until.get(body).copied().unwrap_or(0);
        self.step < until(link.a).max(until(link.b))
    }
    /// The least bounce, squared, that starts the guard. None without links: there is nothing to
    /// guard then, so the guard ends.
    pub fn arm(&mut self, bodies: usize, links: usize) -> Option<f32> {
        if links == 0 {
            self.active = false;
            return None;
        }
        self.body_until.resize(bodies, 0);
        Some(self.bounce_speed.powi(2))
    }
}
impl Dynamics {
    pub fn step(&mut self, world: &SpatialWorld, gravity: Vec3, dt: f32, iterations: u32) {
        if dt <= 0. || !dt.is_finite() || !gravity.is_finite() {
            return;
        }
        let acceleration_step = gravity * dt;
        // The mean velocity over a tick is half a step behind the final one.
        let half_step = acceleration_step * 0.5;
        self.link_guard.begin(dt);
        let bounced = self
            .link_guard
            .arm(self.bodies.len(), self.constraints.len());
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
                return;
            }
            self.solve_guarded(world, dt, iterations);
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
        let inv_dt = 1. / dt;
        let guard = &self.link_guard;
        if !self.constraints.is_empty() && (guard.active || guard.step < guard.bounce_until) {
            self.project_guarded(half_step, dt, iterations);
        } else {
            for _ in 0..iterations {
                for constraint in &self.constraints {
                    constraint.solve_unswept(&mut self.bodies);
                }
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
        for (index, (body, &prev)) in self.bodies.iter_mut().zip(&self.prev_centers).enumerate() {
            if body.inverse_mass <= 0. || !body.valid() {
                continue;
            }
            // What the links added to free flight. Exactly zero for a body without links.
            let flight = (body.velocity - half_step) * dt;
            let correction = body.sphere.center - (prev + flight);
            let link = match self.link_guard.pulls.get(index) {
                Some(&pull) => pull,
                None => correction * inv_dt,
            }
            .clamp_length_max(50.);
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
                let bounce = if correction == Vec3::ZERO {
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
                let bounce =
                    |body: &Body| (body.velocity - velocity) * body.restitution.clamp(0., 1.);
                if bounced.is_some_and(|least| bounce(body).length_squared() > least) {
                    self.link_guard.bounced(index);
                }
            }
        }
    }
    /// Solve the links of the swept path while the guard is on, see [`LinkGuard`].
    #[inline(never)]
    pub fn solve_guarded(&mut self, world: &SpatialWorld, dt: f32, iterations: u32) {
        let guard = &mut self.link_guard;
        guard.pulls.resize(self.bodies.len(), Vec3::ZERO);
        if guard.active {
            guard.group(&self.bodies, &self.constraints);
            guard.count(&self.bodies, -1., |_, _| Vec3::ZERO);
        } else {
            guard.spread(&self.constraints);
        }
        for _ in 0..iterations {
            for constraint in &self.constraints {
                let (bodies, held) = (&mut self.bodies, &mut guard.pulls);
                if guard.active {
                    constraint.solve_passive(bodies, held, world, self.filter, dt);
                } else if guard.after_bounce(constraint) {
                    constraint.solve_passive(bodies, &mut [], world, self.filter, dt);
                } else {
                    constraint.solve(bodies, world, self.filter, dt);
                }
            }
        }
        if guard.active {
            let held = std::mem::take(&mut guard.pulls);
            guard.count(&self.bodies, 1., |index, _| held[index]);
            guard.settle();
            for (index, body) in self.bodies.iter_mut().enumerate() {
                if guard.free(index) {
                    body.velocity += held[index];
                }
            }
            guard.pulls = held;
        }
    }
    /// Solve the links of the unswept path while the guard is on, see [`LinkGuard`]. The bodies
    /// stand at the end of their free flight, half a step of acceleration behind their velocity.
    #[inline(never)]
    pub fn project_guarded(&mut self, half_step: Vec3, dt: f32, iterations: u32) {
        let inv_dt = 1. / dt;
        let guard = &mut self.link_guard;
        guard.pulls.resize(self.bodies.len(), Vec3::ZERO);
        if !guard.active {
            guard.spread(&self.constraints);
        }
        for _ in 0..iterations {
            for constraint in &self.constraints {
                let guarded = guard.active || guard.after_bounce(constraint);
                let (bodies, pulls) = (&mut self.bodies, &mut guard.pulls);
                if guarded {
                    constraint.project_unswept::<true>(bodies, pulls, inv_dt);
                } else {
                    constraint.project_unswept::<false>(bodies, pulls, inv_dt);
                }
            }
        }
        if guard.active {
            let plain = |index: usize, body: &Body| {
                let free = self.prev_centers[index] + (body.velocity - half_step) * dt;
                ((body.sphere.center - free) * inv_dt).clamp_length_max(50.)
            };
            guard.group(&self.bodies, &self.constraints);
            guard.count_pulls(&self.bodies, plain);
            guard.settle();
            for (index, body) in self.bodies.iter().enumerate() {
                if guard.free(index) {
                    guard.pulls[index] = plain(index, body);
                }
            }
        }
    }
}
