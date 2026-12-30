//! Aetherloom: bounded event graph of independent, ordered simulation stacks.
use crate::{Particle, Pool, Source, Style, flight};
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

/// A tick of an emitter with [`Collision::Bounce`], for the particles that touch something in it.
#[derive(Clone, Copy, Debug)]
pub struct Rebound {
    pub dt: f32,
    /// `2 / dt`.
    pub twice_rate: f32,
    pub acceleration: Vec3,
    pub drag: f32,
    /// [`flight`] over the whole tick.
    pub flight: [f32; 3],
    /// Velocity at the start of the tick per unit of that at its end, and what to take off then.
    /// The first is 0 where drag has erased the velocity.
    pub back: (f32, Vec3),
    pub restitution: f32,
    pub rest_speed: f32,
    /// [`Fields::ceiling`] of this tick.
    pub ceiling: f32,
}

impl Rebound {
    pub fn new(e: &Emitter, dt: f32, ceiling: f32) -> Self {
        let flight = flight(dt, e.drag);
        let [decay, travel, _] = flight;
        let back = if decay > 1e-3 { 1. / decay } else { 0. };
        Self {
            dt,
            twice_rate: 2. / dt,
            acceleration: e.acceleration,
            drag: e.drag,
            flight,
            back: (back, e.acceleration * (travel * back)),
            restitution: match e.collision {
                Collision::Bounce(b) => b.clamp(0., 1.),
                _ => 0.,
            },
            rest_speed: e.rest_speed.max(0.),
            ceiling,
        }
    }

    /// Velocity at the start of the tick of a particle that flew from `from`.
    pub fn before(&self, p: &Particle, from: Vec3) -> Vec3 {
        if self.back.0 > 0. {
            p.velocity * self.back.0 - self.back.1
        } else {
            // Drag has erased the velocity, but the way tells it.
            let [_, travel, lift] = self.flight;
            (p.position - from - self.acceleration * lift) / travel
        }
    }

    /// `p` flew from `from` through the surface of `contact` and would leave the tick at `last`
    /// along its normal, seen from the surface. Too slow to bounce, it lies or slides; else it
    /// bounces, and this returns it at the moment of the impact.
    #[inline]
    pub fn resolve(
        &self,
        p: &mut Particle,
        from: Vec3,
        contact: &SweepContact,
        last: f32,
        fields: &dyn Fields,
    ) -> Option<Particle> {
        let normal = contact.normal;
        let rise = contact.velocity.dot(normal);
        let first = if self.back.0 > 0. {
            (last + rise) * self.back.0 - self.back.1.dot(normal) - rise
        } else {
            (self.before(p, from) - contact.velocity).dot(normal)
        };
        // Along the normal the velocity is taken to change evenly, which is exact without drag.
        let height = ((from - contact.position).dot(normal) + rise * self.dt).max(0.);
        let square = first * first + (first - last) * height * self.twice_rate;
        if square <= self.rest_speed * self.rest_speed {
            p.position = contact.position;
            p.velocity -= normal * last;
            return None;
        }
        Some(self.bounce(
            p,
            from,
            contact,
            [first, last, height, square.sqrt()],
            fields,
        ))
    }

    /// Bounce `p` at the moment when it met the surface and fly on for the rest of the tick.
    /// `motion` along the normal: velocity at the start and at the end, height, speed of the impact.
    #[inline(never)]
    pub fn bounce(
        &self,
        p: &mut Particle,
        from: Vec3,
        contact: &SweepContact,
        [first, last, height, impact]: [f32; 4],
        fields: &dyn Fields,
    ) -> Particle {
        let normal = contact.normal;
        let before = self.before(p, from);
        let at = if first <= 0. {
            2. * height / (impact - first)
        } else {
            (first + impact) * self.dt / (first - last)
        }
        .min(self.dt);
        let since = self.dt - at;
        let change = (p.velocity - before) * (at / self.dt);
        let mut hit = *p;
        hit.velocity = before + change;
        hit.position = from + (before + change * 0.5) * at;
        let off = (hit.position - contact.position + contact.velocity * since).dot(normal);
        hit.position -= normal * off;
        let closing = (hit.velocity - contact.velocity).dot(normal).min(0.);
        p.velocity = hit.velocity - normal * ((1. + self.restitution) * closing);
        let [decay, travel, lift] = flight(since, self.drag);
        let to = hit.position + p.velocity * travel + self.acceleration * lift;
        // One bounce per tick: what would touch again waits at the surface for the next.
        let start = contact.position;
        if to.y.min(start.y) > self.ceiling || fields.sweep(start, to).is_none() {
            p.position = to;
            p.velocity = p.velocity * decay + self.acceleration * travel;
        } else {
            p.position = start;
        }
        hit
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
    /// With [`Collision::Bounce`], contacts slower than this along the normal, in metres per second,
    /// neither bounce nor send [`Trigger::Impact`]: the particle lies on the surface or slides.
    pub rest_speed: f32,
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
            if !collide {
                e.pool.live.retain(|p| {
                    let dead = p.age >= p.lifetime;
                    if dead {
                        send(Trigger::Death, *p, Vec3::ZERO, 0);
                    }
                    !dead
                });
                continue;
            }
            let rebound = Rebound::new(e, dt, ceiling);
            let prev_slice = self.prev_positions.as_slice();
            let mut idx = 0usize;
            e.pool.live.retain_mut(|p| {
                let from = prev_slice.get(idx).copied().unwrap_or(p.position);
                idx += 1;
                if p.position.y.min(from.y) <= ceiling
                    && let Some(contact) = fields.sweep(from, p.position)
                {
                    let speed = (p.velocity - contact.velocity).dot(contact.normal);
                    let hit = if speed < 0. && matches!(e.collision, Collision::Bounce(_)) {
                        rebound.resolve(p, from, &contact, speed, fields)
                    } else {
                        p.position = contact.position;
                        (speed < 0.).then_some(*p)
                    };
                    if let Some(hit) = hit {
                        send(Trigger::Impact, hit, contact.normal, contact.collider_id);
                        if matches!(e.collision, Collision::Kill) {
                            p.age = p.lifetime;
                        }
                    }
                }
                if p.age >= p.lifetime {
                    send(Trigger::Death, *p, Vec3::ZERO, 0);
                    false
                } else {
                    true
                }
            });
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
