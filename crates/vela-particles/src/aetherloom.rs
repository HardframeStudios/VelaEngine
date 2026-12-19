//! Aetherloom: bounded event graph of independent, ordered simulation stacks.
use crate::{Particle, Pool, Source, Style};
use glam::{Vec2, Vec3};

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
    /// Called once per batch, not once per row. Set age to lifetime to kill.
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
    /// Pre-response velocity, corrected contact position.
    pub particle: Particle,
}
#[derive(Clone, Copy, Debug)]
pub struct Route {
    pub from: usize,
    pub to: usize,
    pub trigger: Trigger,
    pub count: usize,
    pub inherit_velocity: f32,
}
/// Initialize only the newly allocated rows, before update modules run.
pub type Initializer = fn(&mut [Particle], &dyn Fields);

#[derive(Debug)]
pub struct Emitter {
    pub pool: Pool,
    pub source: Source,
    pub style: Style,
    pub rate: f32,
    pub fraction: f64,
    pub acceleration: Vec3,
    pub drag: f32,
    pub collision: Collision,
    pub spawn: Vec<Initializer>,
    pub update: Vec<Module>,
}
impl Emitter {
    pub fn new(capacity: usize, seed: u32, source: Source) -> Self {
        Self {
            pool: Pool::new(capacity, seed),
            source,
            style: Style::default(),
            rate: 0.,
            fraction: 0.,
            acceleration: Vec3::ZERO,
            drag: 0.,
            collision: Collision::Ignore,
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
    pub fn burst(&mut self, source: Source, count: usize, fields: &dyn Fields) -> usize {
        let first = self.pool.live.len();
        let n = self.pool.burst(source, count);
        if n != 0 {
            for init in &self.spawn {
                init(&mut self.pool.live[first..], fields);
            }
        }
        n
    }
}
#[derive(Debug)]
pub struct Aetherloom {
    pub emitters: Vec<Emitter>,
    pub routes: Vec<Route>,
    pub events: Vec<Event>,
    pub lost_events: u64,
}
impl Aetherloom {
    pub fn new(emitters: usize, events: usize) -> Self {
        Self {
            emitters: Vec::with_capacity(emitters),
            routes: Vec::with_capacity(emitters),
            events: Vec::with_capacity(events),
            lost_events: 0,
        }
    }
    pub fn add(&mut self, emitter: Emitter) -> usize {
        let id = self.emitters.len();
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
        }
    }
    /// Route after every stack finishes. Even self-loops cannot recurse or
    /// update a newborn twice. Read `events` until the next step.
    pub fn step(&mut self, dt: f32, fields: &dyn Fields) {
        self.events.clear();
        if !dt.is_finite() || dt <= 0. {
            return;
        }
        let ceiling = fields.ceiling();
        for (emitter, e) in self.emitters.iter_mut().enumerate() {
            let births = e.fraction + f64::from(e.rate.max(0.)) * f64::from(dt);
            e.fraction = births.fract();
            if births >= 1. {
                e.burst(e.source, births as usize, fields);
            }
            for stage in &e.update {
                stage.apply(&mut e.pool.live, dt, fields);
            }
            e.pool.integrate(dt, e.acceleration, e.drag);
            let mut send = |trigger, particle| {
                if self.events.len() < self.events.capacity() {
                    self.events.push(Event {
                        emitter,
                        trigger,
                        particle,
                    });
                } else {
                    self.lost_events += 1;
                }
            };
            e.pool.live.retain_mut(|p| {
                if !matches!(e.collision, Collision::Ignore)
                    && p.position.y <= ceiling
                    && let Some(contact) = fields.surface(Vec2::new(p.position.x, p.position.z))
                    && p.position.y <= contact.height
                {
                    p.position.y = contact.height;
                    let speed = (p.velocity - contact.velocity).dot(contact.normal);
                    if speed < 0. {
                        send(Trigger::Impact, *p);
                        match e.collision {
                            Collision::Kill => p.age = p.lifetime,
                            Collision::Bounce(b) => {
                                p.velocity -= contact.normal * ((1. + b.clamp(0., 1.)) * speed)
                            }
                            Collision::Ignore => (),
                        }
                    }
                }
                if p.age >= p.lifetime {
                    send(Trigger::Death, *p);
                    false
                } else {
                    true
                }
            });
        }
        for event in &self.events {
            for r in &self.routes {
                if r.from == event.emitter
                    && r.trigger == event.trigger
                    && let Some(e) = self.emitters.get_mut(r.to)
                {
                    let mut source = e.source;
                    source.origin += event.particle.position;
                    source.velocity += event.particle.velocity * r.inherit_velocity;
                    e.burst(source, r.count, fields);
                }
            }
        }
    }
}
