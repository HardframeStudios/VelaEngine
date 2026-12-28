//! Aetherloom: bounded event graph of independent, ordered simulation stacks.
use crate::{Motion, Particle, Pool, Source, Style};
use glam::{Vec2, Vec3};

/// 3D swept-segment contact returned by [`Fields::sweep`].
#[derive(Clone, Copy, Debug)]
pub struct SweepContact {
    pub position: Vec3,
    pub normal: Vec3,
    pub velocity: Vec3,
    /// Optional collider/material identifier (`0` when unspecified or 2D heightfield contact).
    pub collider_id: u32,
}
impl SweepContact {
    pub const fn new(position: Vec3, normal: Vec3, velocity: Vec3) -> Self {
        Self {
            position,
            normal,
            velocity,
            collider_id: 0,
        }
    }
    pub const fn with_collider(mut self, collider_id: u32) -> Self {
        self.collider_id = collider_id;
        self
    }
}

/// Applications can supply moving colliders and vector fields without taking
/// dependencies on a particular solver or scene representation.
pub trait Fields {
    fn velocity(&self, _point: Vec3) -> Vec3 {
        Vec3::ZERO
    }
    /// Upper bound on all surface heights for this tick. Queried once.
    fn ceiling(&self) -> f32 {
        f32::INFINITY
    }
    fn surface(&self, _xz: Vec2) -> Option<Contact> {
        None
    }
    /// 3D swept-segment collision hook for vertical walls, ceilings, multi-storey floors,
    /// and dynamic doors (e.g. delegating to `SpatialWorld::raycast`).
    /// Defaults to checking the 2D heightfield [`Self::surface`] at `to.xz`.
    fn sweep(&self, _from: Vec3, to: Vec3) -> Option<SweepContact> {
        let contact = self.surface(Vec2::new(to.x, to.z))?;
        (to.y <= contact.height).then_some(SweepContact {
            position: Vec3::new(to.x, contact.height, to.z),
            normal: contact.normal,
            velocity: contact.velocity,
            collider_id: 0,
        })
    }
}
impl Fields for () {}

#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub height: f32,
    pub normal: Vec3,
    pub velocity: Vec3,
}

#[derive(Clone, Copy, Debug)]
pub enum Module {
    Vortex {
        center: Vec3,
        axis: Vec3,
        strength: f32,
        core: f32,
    },
    Follow {
        response: f32,
    },
    /// Called once per tick with all rows that were there at its start, then once more for each
    /// particle born within it, alone and with what is left of the tick. Do not count ticks here
    /// or look for neighbours among the rows. Set age to lifetime to kill.
    Custom(fn(&mut [Particle], f32, &dyn Fields)),
}

impl Module {
    pub fn apply(self, rows: &mut [Particle], dt: f32, fields: &dyn Fields) {
        match self {
            Self::Custom(run) => run(rows, dt, fields),
            Self::Follow { response } => {
                let weight = -(-dt * response.max(0.)).exp_m1();
                for p in rows {
                    p.velocity = p.velocity.lerp(fields.velocity(p.position), weight);
                }
            }
            Self::Vortex {
                center,
                axis,
                strength,
                core,
            } => {
                let axis = axis.normalize_or_zero();
                for p in rows {
                    let tangent = axis.cross(p.position - center);
                    p.velocity += tangent
                        * (dt * strength / (tangent.length_squared() + core * core).max(1e-8));
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Collision {
    Ignore,
    Kill,
    /// Restitution. Contacts slower than [`Emitter::rest_speed`] do not bounce.
    Bounce(f32),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Trigger {
    Impact,
    Death,
}

#[derive(Clone, Copy, Debug)]
pub struct Event {
    pub emitter: usize,
    pub trigger: Trigger,
    /// The particle at the moment of the event: contact position, velocity before the response.
    pub particle: Particle,
    /// Seconds from the event to the end of the tick.
    pub since: f32,
    /// Impact surface normal (`Vec3::ZERO` for [`Trigger::Death`]).
    pub normal: Vec3,
    /// Hit collider/material tag propagated from [`SweepContact::collider_id`] (`0` for death/heightfield).
    pub collider_id: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Route {
    pub from: usize,
    pub to: usize,
    pub trigger: Trigger,
    pub count: usize,
    pub inherit_velocity: f32,
}

/// Runs once on each newly spawned slice, before the first integration step.
pub type Initializer = fn(&mut [Particle], &dyn Fields);

/// A particle that slides along a surface follows its turns up to this sine of their angle. Steeper
/// ones are impacts.
pub const SMOOTH_TURN: f32 = 0.2;

/// Contacts of one particle within this share of a tick from each other count as one moment.
pub const SAME_MOMENT: f32 = 1. / 1024.;

/// Contacts in a row at one moment before a particle waits for the next tick. Between two surfaces
/// they may go on without end, whatever [`Emitter::max_bounces`] allows.
pub const MOMENT_CONTACTS: u32 = 8;

/// Up to this drag times the length of a flight, its velocity changes evenly enough to tell the
/// moment of a contact: under gravity within a hundredth of the flight, and within two hundredths
/// where the acceleration is hundreds of times stronger.
pub const EVEN_DRAG: f32 = 0.25;

/// Most steps towards the moment of a contact under stronger drag.
pub const MOMENT_STEPS: u32 = 12;

/// How particles fly and what they do at a contact.
#[derive(Clone, Copy, Debug)]
pub struct Flight {
    pub acceleration: Vec3,
    pub drag: f32,
    pub collision: Collision,
    pub rest_speed: f32,
    pub max_bounces: u32,
    /// [`Fields::ceiling`] of this tick.
    pub ceiling: f32,
    /// Falling from here takes a quarter of the energy of [`Self::rest_speed`].
    pub skin: f32,
}

impl Flight {
    #[inline]
    pub fn contact(&self, from: Vec3, to: Vec3, fields: &dyn Fields) -> Option<SweepContact> {
        if matches!(self.collision, Collision::Ignore) || to.y.min(from.y) > self.ceiling {
            return None;
        }
        fields.sweep(from, to)
    }

    /// The slowest impact for a particle that slides at `velocity`.
    pub fn smooth(&self, velocity: Vec3) -> f32 {
        self.rest_speed + SMOOTH_TURN * velocity.length()
    }

    /// Move `start`, which lies on the surface of `contact`, over `motion` along it. Returns the
    /// next surface in its way, if any. `falling` tells that a free flight from `start` is known to
    /// meet `contact`.
    pub fn slide(
        &self,
        (start, contact, falling): (&Particle, SweepContact, bool),
        p: &mut Particle,
        motion: Motion,
        acceleration: Vec3,
        fields: &dyn Fields,
    ) -> Option<SweepContact> {
        // Look from just above: the surface hides what stands on it, and rounding may put the
        // particle below the next face of a mesh.
        let normal = contact.normal;
        let up = normal * self.skin(motion.dt);
        *p = *start;
        // Where nothing is under a free flight, the surface has ended or falls away too fast.
        let under = if falling {
            contact
        } else {
            motion.advance(p, acceleration);
            let under = self.contact(start.position + up, p.position, fields)?;
            *p = *start;
            under
        };
        let weight = normal * acceleration.dot(normal).min(0.);
        motion.advance(p, acceleration - weight);
        let to = p.position - normal * (p.position - contact.position).dot(normal);
        let near = 2. * self.skin(motion.dt) + weight.length() * motion.lift;
        let known = falling && Self::known(start.position, to, &contact, near);
        let ahead = if known {
            Some(contact)
        } else {
            self.contact(start.position + up, p.position + up, fields)
        };
        if let Some(c) = ahead {
            let v = p.velocity - c.velocity;
            let limit = if known {
                self.smooth(v)
            } else {
                1e-3 * v.length()
            };
            if v.dot(c.normal) < -limit {
                return ahead;
            }
        }
        let end = if known {
            None
        } else {
            self.contact(p.position + up, p.position - up, fields)
        };
        let c = end.or(ahead).unwrap_or(under);
        p.position -= c.normal * (p.position - c.position).dot(c.normal);
        p.velocity = Self::turn(p.velocity, &c);
        None
    }

    /// `velocity` along the surface of `c`, as fast as before.
    pub fn turn(velocity: Vec3, c: &SweepContact) -> Vec3 {
        let v = velocity - c.velocity;
        let along = v - c.normal * v.dot(c.normal);
        c.velocity + along.normalize_or_zero() * v.length()
    }

    /// How far from a surface a particle still lies on it within a tick of `dt`.
    #[inline]
    pub fn skin(&self, dt: f32) -> f32 {
        self.skin.min(self.rest_speed * dt)
    }

    /// The particle at the moment when, on its way from `start` to `p`, it meets the surface of
    /// `contact`. Both that surface and the push of the modules move evenly through the flight.
    pub fn touch(
        &self,
        start: &Particle,
        p: &Particle,
        contact: &SweepContact,
        (acceleration, kick, motion): (Vec3, Vec3, Motion),
    ) -> Particle {
        let normal = contact.normal;
        let speed = |v: Vec3| (v - contact.velocity).dot(normal);
        let (first, last) = (speed(start.velocity), speed(p.velocity));
        let dt = motion.dt;
        let rise = contact.velocity.dot(normal);
        let height = ((start.position - contact.position).dot(normal) + rise * dt).max(0.);
        let gain = (last - first) / dt;
        let root = (first * first - 2. * gain * height).max(0.).sqrt();
        let at = if height == 0. && first <= 0. {
            0.
        } else if first <= 0. {
            2. * height / (root - first)
        } else if gain < 0. {
            (first + root) / -gain
        } else {
            dt
        }
        .min(dt);
        let at = if self.drag * dt > EVEN_DRAG {
            let pull = (first, acceleration.dot(normal), rise);
            self.touch_moment(at, height, pull, dt)
        } else {
            at
        };
        let mut hit = *start;
        hit.velocity -= kick;
        if at > 0. {
            Motion::new(at, self.drag).advance(&mut hit, acceleration + kick / dt);
        }
        let since = dt - at;
        let off = (hit.position - contact.position).dot(normal) + rise * since;
        hit.position -= normal * off;
        hit
    }

    /// [`Self::touch`] takes the velocity to change evenly through the flight of `dt`. Strong drag
    /// spends most of it at the start, so this follows the exact flight from there: the moment when
    /// it has come down by `height`. `first` is its speed off the surface at the start, `pull` the
    /// acceleration along the same way, and the surface itself rises at `rise`.
    #[inline(never)]
    pub fn touch_moment(
        &self,
        at: f32,
        height: f32,
        (first, pull, rise): (f32, f32, f32),
        dt: f32,
    ) -> f32 {
        let start = first + rise;
        let above = |t: f32| {
            let m = Motion::new(t, self.drag);
            let gap = height + start * m.travel + pull * m.lift - rise * t;
            (gap, start * m.decay + pull * m.travel - rise)
        };
        if height <= 0. || above(dt).0 >= 0. {
            return at;
        }
        // Without a pull the way tells the moment at once.
        let spent = -self.drag * height / start;
        let mut t = if start < 0. && spent < 1. {
            (-(-spent).ln_1p() / self.drag).min(dt)
        } else {
            at
        };
        // Newton's steps, or halves where one would leave what is known to hold the moment.
        let (mut low, mut high) = (0., dt);
        for _ in 0..MOMENT_STEPS {
            let (gap, speed) = above(t);
            if gap > 0. {
                low = t;
            } else {
                high = t;
            }
            let next = t - gap / speed;
            let next = if next >= low && next <= high {
                next
            } else {
                0.5 * (low + high)
            };
            let step = (next - t).abs();
            t = next;
            if step <= SAME_MOMENT * dt {
                break;
            }
        }
        t
    }

    /// Resolve the contacts and the death of `p`, which flew freely from `from` over `motion`.
    /// `before` is its velocity at the start of the tick; `kicked` tells whether modules may have
    /// changed it since. A contact is resolved at its moment within the tick and the flight goes on
    /// from there. Returns whether the particle lives.
    #[inline]
    pub fn settle(
        &self,
        p: &mut Particle,
        way: (Vec3, Vec3, bool),
        motion: Motion,
        fields: &dyn Fields,
        send: &mut impl FnMut(Event),
    ) -> bool {
        let first = self.contact(way.0, p.position, fields);
        if p.age < p.lifetime {
            let Some(contact) = &first else {
                return true;
            };
            if self.lie(p, way, motion, contact) {
                return true;
            }
        }
        self.settle_from(first, p, way, motion, fields, send)
    }

    /// The common case of [`Self::settle`]: `p` lay on the surface of `contact` through the whole
    /// flight. Returns `false` where that takes a closer look, with `p` as it was.
    #[inline]
    pub fn lie(
        &self,
        p: &mut Particle,
        (from, before, kicked): (Vec3, Vec3, bool),
        motion: Motion,
        contact: &SweepContact,
    ) -> bool {
        if kicked || !matches!(self.collision, Collision::Bounce(_)) {
            return false;
        }
        let normal = contact.normal;
        let first = (before - contact.velocity).dot(normal);
        let height = (from - contact.position + contact.velocity * motion.dt).dot(normal);
        if first < -self.rest_speed || first > 0.5 * self.rest_speed {
            return false;
        }
        // Over a bulge the way starts below the plane of its end. One that starts above it may be a
        // fall.
        let skin = self.skin(motion.dt);
        if height > skin || height < -skin - 0.5 * first.max(0.) * motion.dt {
            return false;
        }
        let to = p.position - normal * (p.position - contact.position).dot(normal);
        let near = 2. * skin + (self.acceleration.dot(normal) * motion.lift).abs();
        if !Self::known(from, to, contact, near) {
            return false;
        }
        p.position = to;
        let v = p.velocity - contact.velocity;
        let along = v - normal * v.dot(normal);
        let speed = along.length_squared();
        // As fast as before the surface turned it.
        let turned = if first * first > 1e-8 * speed && speed > 0. {
            (1. + first * first / speed).sqrt()
        } else {
            1.
        };
        p.velocity = contact.velocity + along * turned;
        true
    }

    /// Whether `contact`, which a free flight from `from` met, tells all about the way to `to` along
    /// its surface: the particle rests, or a height field has already answered for the end.
    #[inline]
    pub fn known(from: Vec3, to: Vec3, contact: &SweepContact, near: f32) -> bool {
        let still = to.distance_squared(from) <= 1e-14 && contact.velocity == Vec3::ZERO;
        let off = to.distance_squared(contact.position);
        still || off <= near * near && off <= 0.06 * contact.position.distance_squared(from)
    }

    /// [`Self::settle`] from the first contact of the flight on, if it has any.
    #[inline(never)]
    pub fn settle_from(
        &self,
        mut first: Option<SweepContact>,
        p: &mut Particle,
        (from, before, kicked): (Vec3, Vec3, bool),
        mut motion: Motion,
        fields: &dyn Fields,
        send: &mut impl FnMut(Event),
    ) -> bool {
        let mut acceleration = self.acceleration;
        let mut start = Particle {
            velocity: before,
            ..*p
        };
        // Modules act at once at the start of a tick. For a contact they act all through it, or
        // they would throw a particle at rest against the surface every tick.
        let mut kick = Vec3::ZERO;
        if kicked && !matches!(self.collision, Collision::Ignore) {
            start = *p;
            motion.rewind(&mut start, acceleration);
            if motion.decay <= 1e-3 {
                // Drag has erased the velocity, but the way tells it.
                start.velocity = (p.position - from - acceleration * motion.lift) / motion.travel;
            }
            kick = start.velocity - before;
        }
        start.position = from;
        start.age = p.age - motion.dt;
        // The acceleration of the leg that ends at `p`: without what a surface under it takes.
        let mut leg = acceleration;
        let mut killed = None;
        let mut known = None;
        // After a contact, look from just above it: see [`Self::slide`].
        let mut lift = Vec3::ZERO;
        let moment = SAME_MOMENT * motion.dt;
        let mut crowded = 0;
        for bounce in 0..=self.max_bounces {
            let touching = known.is_some();
            let next = match bounce {
                0 => first.take(),
                _ => known
                    .take()
                    .or_else(|| self.contact(start.position + lift, p.position, fields)),
            };
            let Some(mut contact) = next else {
                break;
            };
            let dt = motion.dt;
            let end = (leg, kick, motion);
            let mut hit = self.touch(&start, p, &contact, end);
            // The sweep followed the chord of the flight. Ask again at the point it found.
            for _ in 0..3 {
                let skin = self.skin(dt);
                if touching || hit.position.distance_squared(start.position) <= skin * skin {
                    break;
                }
                let n = contact.normal;
                let to = hit.position - n * (0.1 * skin);
                match self.contact(start.position + lift, to, fields) {
                    Some(c)
                        if c.normal.dot(n) < 1. - 1e-6
                            || (c.position - contact.position).dot(n).abs() > skin =>
                    {
                        contact = c;
                        hit = self.touch(&start, p, &contact, end);
                    }
                    _ => break,
                }
            }
            let normal = contact.normal;
            let speed = |v: Vec3| (v - contact.velocity).dot(normal);
            let last = speed(p.velocity);
            let at = hit.age - start.age;
            let since = dt - at;
            if since < p.age - p.lifetime {
                break;
            }
            let closing = speed(hit.velocity).min(0.);
            let smooth = closing >= -self.smooth(hit.velocity - contact.velocity);
            // Lies on the surface from here on.
            let lies = closing >= -self.rest_speed || touching && smooth;
            let impact = Event {
                emitter: 0,
                trigger: Trigger::Impact,
                particle: hit,
                since,
                normal,
                collider_id: contact.collider_id,
            };
            if matches!(self.collision, Collision::Kill) && closing.min(last) < 0. {
                send(impact);
                *p = hit;
                p.age = p.lifetime;
                killed = Some(since);
                break;
            }
            if !lies && smooth && bounce == 0 {
                // A slight turn of the surface it slides along, or a grazing impact?
                known = self
                    .contact(
                        start.position,
                        start.position - normal * self.skin(dt),
                        fields,
                    )
                    .filter(|c| {
                        let above = (start.position - c.position).dot(c.normal)
                            + c.velocity.dot(c.normal) * dt;
                        above <= self.skin(dt)
                            && (before - c.velocity).dot(c.normal).abs() <= 0.1 * self.rest_speed
                    });
                if known.is_some() {
                    continue;
                }
            }
            let restitution = match self.collision {
                Collision::Bounce(b) if !lies => {
                    send(impact);
                    b.clamp(0., 1.)
                }
                _ => 0.,
            };
            hit.velocity = if touching && lies {
                Self::turn(hit.velocity, &contact)
            } else {
                hit.velocity - normal * ((1. + restitution) * closing)
            };
            // From here on the push of the modules is a part of the acceleration.
            acceleration += kick / dt;
            kick = Vec3::ZERO;
            start = hit;
            crowded = if at < moment { crowded + 1 } else { 0 };
            if since <= 0. || bounce == self.max_bounces || crowded > MOMENT_CONTACTS {
                let age = p.age;
                *p = hit;
                p.age = age;
                break;
            }
            if at > 0. {
                motion = Motion::new(since, self.drag);
            }
            leg = acceleration;
            lift = normal * self.skin(dt);
            if !lies {
                *p = hit;
                motion.advance(p, leg);
                continue;
            }
            let falling = bounce == 0 && at <= 0.01 * dt;
            known = self.slide((&start, contact, falling), p, motion, acceleration, fields);
            leg -= normal * leg.dot(normal).min(0.);
            if known.is_none() {
                break;
            }
        }
        if p.age < p.lifetime {
            return true;
        }
        let since = killed.unwrap_or_else(|| (p.age - p.lifetime).min(motion.dt));
        let mut dead = *p;
        if killed.is_none() && since > 0. {
            Motion::new(since, self.drag).rewind(&mut dead, leg);
        }
        dead.age = dead.lifetime;
        send(Event {
            emitter: 0,
            trigger: Trigger::Death,
            particle: dead,
            since,
            normal: Vec3::ZERO,
            collider_id: 0,
        });
        false
    }
}

#[derive(Debug)]
pub struct Emitter {
    pub pool: Pool,
    /// Writing `source.origin` jumps there; [`Self::move_to`] leaves an even trail on the way.
    pub source: Source,
    /// Where the way of [`Self::move_to`] starts. The next step takes it.
    pub moved_from: Option<Vec3>,
    pub style: Style,
    pub rate: f32,
    pub fraction: f64,
    pub acceleration: Vec3,
    pub drag: f32,
    pub collision: Collision,
    /// Contacts slower than this along the normal, in metres per second, neither bounce nor send
    /// [`Trigger::Impact`]: the particle lies on the surface or slides along it.
    pub rest_speed: f32,
    /// Bounces of one particle within one tick. After the last it stays at the contact until the next.
    pub max_bounces: u32,
    /// When `true`, continuous emissions & routed bursts overwrite the oldest live particles at capacity.
    pub ring_overwrite: bool,
    pub spawn: Vec<Initializer>,
    pub update: Vec<Module>,
}

impl Emitter {
    pub fn new(capacity: usize, seed: u32, source: Source) -> Self {
        Self {
            pool: Pool::new(capacity, seed),
            source,
            moved_from: None,
            style: Style::default(),
            rate: 0.,
            fraction: 0.,
            acceleration: Vec3::ZERO,
            drag: 0.,
            collision: Collision::Ignore,
            rest_speed: 0.1,
            max_bounces: 8,
            ring_overwrite: false,
            spawn: Vec::with_capacity(2),
            update: Vec::with_capacity(4),
        }
    }

    pub fn with(mut self, module: Module) -> Self {
        self.update.push(module);
        self
    }

    pub fn on_spawn(mut self, module: Initializer) -> Self {
        self.spawn.push(module);
        self
    }

    /// Move the source evenly over the next step: each particle of `rate` leaves from where the
    /// source is at its moment. Of several moves before a step the last sets where it ends. To
    /// jump after a move in the same step, clear `moved_from` too. Particles do not inherit the
    /// speed: that is `source.velocity`.
    pub fn move_to(&mut self, origin: Vec3) {
        self.moved_from.get_or_insert(self.source.origin);
        self.source.origin = origin;
    }

    pub fn flight(&self, ceiling: f32) -> Flight {
        let rest_speed = self.rest_speed.max(0.);
        Flight {
            acceleration: self.acceleration,
            drag: self.drag,
            collision: self.collision,
            rest_speed,
            max_bounces: self.max_bounces,
            ceiling,
            skin: 0.125 * rest_speed * rest_speed / self.acceleration.length(),
        }
    }

    /// Move one particle by `dt`, free of contacts. Returns its velocity before the modules.
    pub fn fly(&self, p: &mut Particle, motion: Motion, fields: &dyn Fields) -> Vec3 {
        let before = p.velocity;
        for stage in &self.update {
            stage.apply(std::slice::from_mut(p), motion.dt, fields);
        }
        motion.advance(p, self.acceleration);
        before
    }

    /// Continuous emission over `dt`. Each particle leaves at its own moment within the tick, from
    /// where [`Self::move_to`] has the source then, and flies for the rest of it.
    pub fn emit(
        &mut self,
        dt: f32,
        ceiling: f32,
        fields: &dyn Fields,
        send: &mut impl FnMut(Event),
    ) {
        let rate = f64::from(self.rate.max(0.));
        let births = self.fraction + rate * f64::from(dt);
        self.fraction = births.fract();
        let back = self
            .moved_from
            .take()
            .map(|from| (from - self.source.origin) / dt);
        let flight = self.flight(ceiling);
        let free_flight = self.update.is_empty() && matches!(self.collision, Collision::Ignore);
        let (count, mut born) = (births as usize, 0);
        while born < count {
            let capacity = self.pool.live.capacity();
            let free = match self.ring_overwrite {
                true => capacity,
                false => capacity - self.pool.live.len(),
            };
            let n = free.min(count - born);
            if n == 0 {
                // No room: these births only count as dropped.
                self.burst(self.source, count - born, fields);
                return;
            }
            match self.ring_overwrite {
                true => self.pool.burst_ring(self.source, n),
                false => self.pool.burst(self.source, n),
            };
            let first = self.pool.live.len() - n;
            if let Some(back) = back {
                for (i, p) in self.pool.live[first..].iter_mut().enumerate() {
                    p.position += back * ((births - (born + i + 1) as f64) / rate) as f32;
                }
            }
            self.initialize(n, fields);
            let mut dead = false;
            for i in first..first + n {
                born += 1;
                let left = ((births - born as f64) / rate) as f32;
                if left > 0. {
                    let motion = Motion::new(left, self.drag);
                    if free_flight && let Some(p) = self.pool.live.get_mut(i) {
                        motion.advance(p, self.acceleration);
                        if p.age < p.lifetime {
                            continue;
                        }
                        motion.rewind(p, self.acceleration);
                    }
                    let mut p = self.pool.live[i];
                    let before = self.fly(&mut p, motion, fields);
                    let from = self.pool.live[i].position;
                    let kicked = !self.update.is_empty();
                    dead |= !flight.settle(&mut p, (from, before, kicked), motion, fields, send);
                    self.pool.live[i] = p;
                }
            }
            if dead {
                self.pool.live.retain(|p| p.age < p.lifetime);
            }
        }
    }

    /// Fly the last `n` particles for `dt`, the time since the event that bore them, through their
    /// contacts and their death, and add what happens to `events`; the caller sets `Event::emitter`.
    /// One whose events find no room there, or that hits something or dies at its very birth, stays
    /// where it was born, sends nothing, and the next tick resolves it.
    pub fn catch_up(
        &mut self,
        n: usize,
        dt: f32,
        ceiling: f32,
        fields: &dyn Fields,
        events: &mut Vec<Event>,
    ) {
        let flight = self.flight(ceiling);
        let motion = Motion::new(dt, self.drag);
        let kicked = !self.update.is_empty();
        let first = self.pool.live.len() - n;
        let mut kept = first;
        for i in first..self.pool.live.len() {
            let born = self.pool.live[i];
            let mut p = born;
            let before = self.fly(&mut p, motion, fields);
            let (sent, mut fits) = (events.len(), true);
            let way = (born.position, before, kicked);
            let lives = flight.settle(&mut p, way, motion, fields, &mut |event| {
                fits &= event.since < dt && events.len() < events.capacity();
                if fits {
                    events.push(event);
                }
            });
            if !fits {
                events.truncate(sent);
                p = born;
            }
            if lives || !fits {
                self.pool.live[kept] = p;
                kept += 1;
            }
        }
        self.pool.live.truncate(kept);
    }

    pub fn burst(&mut self, source: Source, count: usize, fields: &dyn Fields) -> usize {
        if self.ring_overwrite {
            return self.burst_ring(source, count, fields);
        }
        let n = self.pool.burst(source, count);
        self.initialize(n, fields);
        n
    }

    /// Run the initializers on the last `n` particles.
    pub fn initialize(&mut self, n: usize, fields: &dyn Fields) {
        if n != 0 {
            let first = self.pool.live.len() - n;
            for init in &self.spawn {
                init(&mut self.pool.live[first..], fields);
            }
        }
    }

    pub fn burst_ring(&mut self, source: Source, count: usize, fields: &dyn Fields) -> usize {
        let n = self.pool.burst_ring(source, count);
        self.initialize(n, fields);
        n
    }
}

#[derive(Debug)]
pub struct Aetherloom {
    pub emitters: Vec<Emitter>,
    pub routes: Vec<Route>,
    pub events: Vec<Event>,
    pub lost_events: u64,
    /// Reusable pre-integration position scratch for 3D swept-segment collisions (zero steady-state allocs).
    pub prev_positions: Vec<Vec3>,
    /// The same for velocities, from before the modules.
    pub prev_velocities: Vec<Vec3>,
}

impl Aetherloom {
    pub fn new(emitters: usize, events: usize) -> Self {
        Self {
            emitters: Vec::with_capacity(emitters),
            routes: Vec::with_capacity(emitters),
            events: Vec::with_capacity(events),
            lost_events: 0,
            prev_positions: Vec::new(),
            prev_velocities: Vec::new(),
        }
    }

    pub fn add(&mut self, emitter: Emitter) -> usize {
        let id = self.emitters.len();
        let cap = emitter.pool.live.capacity();
        if !matches!(emitter.collision, Collision::Ignore) {
            for scratch in [&mut self.prev_positions, &mut self.prev_velocities] {
                scratch.reserve(cap.saturating_sub(scratch.len()));
            }
        }
        self.emitters.push(emitter);
        id
    }

    pub fn connect(&mut self, route: Route) -> bool {
        if route.from.max(route.to) >= self.emitters.len() {
            return false;
        }
        self.routes.push(route);
        true
    }

    pub fn reset(&mut self) {
        self.events.clear();
        self.lost_events = 0;
        for e in &mut self.emitters {
            e.pool.reset();
            e.fraction = 0.;
            e.moved_from = None;
        }
    }

    /// Route after every stack finishes. A routed particle flies for the rest of the tick, and its
    /// own events are routed in the same step, so a loop of routes may go round many times. The
    /// capacity of `events` ends that: what finds no room waits, whole, for the next step. Read
    /// `events` until then.
    pub fn step(&mut self, dt: f32, fields: &dyn Fields) {
        self.events.clear();
        if !dt.is_finite() || dt <= 0. {
            return;
        }
        let ceiling = fields.ceiling();
        for (emitter, e) in self.emitters.iter_mut().enumerate() {
            let flight = e.flight(ceiling);
            let collide = !matches!(e.collision, Collision::Ignore);
            if collide {
                self.prev_velocities.clear();
                self.prev_velocities
                    .extend(e.pool.live.iter().map(|p| p.velocity));
            }
            for stage in &e.update {
                stage.apply(&mut e.pool.live, dt, fields);
            }
            if collide {
                self.prev_positions.clear();
                self.prev_positions
                    .extend(e.pool.live.iter().map(|p| p.position));
            }
            e.pool.integrate(dt, e.acceleration, e.drag);
            let mut send = |event| {
                if self.events.len() < self.events.capacity() {
                    self.events.push(Event { emitter, ..event });
                } else {
                    self.lost_events += 1;
                }
            };
            let motion = Motion::new(dt, e.drag);
            let kicked = !e.update.is_empty();
            if collide {
                let mut before = self.prev_positions.iter().zip(&self.prev_velocities);
                e.pool.live.retain_mut(|p| {
                    let (from, velocity) = before
                        .next()
                        .map_or((p.position, p.velocity), |(x, v)| (*x, *v));
                    flight.settle(p, (from, velocity, kicked), motion, fields, &mut send)
                });
            } else {
                e.pool.live.retain_mut(|p| {
                    p.age < p.lifetime
                        || flight.settle(
                            p,
                            (p.position, p.velocity, false),
                            motion,
                            fields,
                            &mut send,
                        )
                });
            }
            e.emit(dt, ceiling, fields, &mut send);
        }
        let mut next = 0;
        while let Some(&event) = self.events.get(next) {
            next += 1;
            for r in &self.routes {
                if r.from == event.emitter
                    && r.trigger == event.trigger
                    && let Some(e) = self.emitters.get_mut(r.to)
                {
                    let mut source = e.source;
                    source.origin += event.particle.position;
                    source.velocity += event.particle.velocity * r.inherit_velocity;
                    let n = e.burst(source, r.count, fields);
                    if event.since > 0. {
                        let sent = self.events.len();
                        e.catch_up(n, event.since, ceiling, fields, &mut self.events);
                        for event in &mut self.events[sent..] {
                            event.emitter = r.to;
                        }
                    }
                }
            }
        }
    }
}
