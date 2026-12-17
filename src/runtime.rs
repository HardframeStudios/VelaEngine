//! A host-driven schedule. No global singleton, timer, task pool or window.
use crate::{scene::Scene, store::TypeMap};
use std::{
    any::{Any, TypeId},
    collections::HashSet,
    time::Duration,
};

/// Host and plugin state. Each value is keyed by its own `TypeId`; an entry
/// planted under a foreign key through the public map reads as absent.
#[derive(Default)]
pub struct Resources(pub TypeMap<Box<dyn Any + Send>>);
impl Resources {
    pub fn insert<T: Send + 'static>(&mut self, value: T) -> Option<T> {
        let old = self.0.insert(TypeId::of::<T>(), Box::new(value))?;
        old.downcast().ok().map(|v| *v)
    }
    pub fn get<T: 'static>(&self) -> Option<&T> {
        self.0.get(&TypeId::of::<T>())?.downcast_ref()
    }
    pub fn get_mut<T: 'static>(&mut self) -> Option<&mut T> {
        self.0.get_mut(&TypeId::of::<T>())?.downcast_mut()
    }
    pub fn take<T: 'static>(&mut self) -> Option<T> {
        let old = self.0.remove(&TypeId::of::<T>())?;
        old.downcast().ok().map(|v| *v)
    }
    pub fn init<T: Default + Send + 'static>(&mut self) -> &mut T {
        let slot = self
            .0
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Box::<T>::default());
        // Repair a foreign entry first, so the read below always finds a `T`.
        if !slot.is::<T>() {
            *slot = Box::<T>::default();
        }
        match slot.downcast_mut() {
            Some(value) => value,
            // Not reachable after the repair above; a detached default avoids a panic path.
            None => Box::leak(Box::default()),
        }
    }
}

#[derive(Default)]
pub struct World {
    pub scene: Scene,
    pub resources: Resources,
    pub time: Time,
}
#[derive(Default, Clone, Copy, Debug)]
pub struct Time {
    pub delta: Duration,
    pub elapsed: Duration,
    pub frame: u64,
    pub tick: u64,
    pub alpha: f32,
}
impl Time {
    /// The fixed interval inside FixedUpdate; accepted frame delta elsewhere.
    pub fn delta(&self) -> Duration {
        self.delta
    }
    pub fn delta_seconds(&self) -> f32 {
        self.delta.as_secs_f32()
    }
    pub fn elapsed(&self) -> Duration {
        self.elapsed
    }
    pub fn frame(&self) -> u64 {
        self.frame
    }
    pub fn tick(&self) -> u64 {
        self.tick
    }
    /// Fraction left over for interpolating the last two fixed states in Update.
    pub fn alpha(&self) -> f32 {
        self.alpha
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Startup,
    PreUpdate,
    FixedUpdate,
    Update,
    PostUpdate,
    Extract,
}
#[derive(Debug, Clone, Copy)]
pub struct Schedule {
    pub fixed: Duration,
    pub max_delta: Duration,
    pub max_steps: u32,
}
impl Default for Schedule {
    fn default() -> Self {
        Self::new(
            Duration::from_secs_f64(1. / 60.),
            Duration::from_millis(250),
            8,
        )
    }
}
impl Schedule {
    /// A zero tick interval or zero `max_steps` disables fixed updates.
    pub fn new(fixed: Duration, max_delta: Duration, max_steps: u32) -> Self {
        Self {
            fixed,
            max_delta,
            max_steps,
        }
    }
    pub fn fixed(&self) -> Duration {
        self.fixed
    }
}
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameStats {
    pub fixed_steps: u32,
    pub clamped: Duration,
    pub skipped_ticks: u128,
    pub transforms: usize,
}

/// Registration only. A plugin can require other plugins with `app.add_plugin`.
pub trait Plugin: 'static {
    fn build(self, app: &mut App);
}
impl<F: FnOnce(&mut App) + 'static> Plugin for F {
    fn build(self, app: &mut App) {
        self(app)
    }
}

/// A named native extension point. A payload can borrow a window, encoder or
/// event for just this invocation. Callbacks cannot retain those borrows.
pub trait Hook: 'static {
    type Data<'a>;
}
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct HandlerId(pub u64);
pub struct Handler<F> {
    pub id: HandlerId,
    pub priority: i32,
    pub run: F,
    #[cfg(feature = "devtools")]
    pub source: &'static std::panic::Location<'static>,
}
pub type System = Box<dyn FnMut(&mut World) + Send>;
pub type Callback<H> = Box<dyn for<'a> FnMut(&mut World, &mut <H as Hook>::Data<'a>) + Send>;
/// The wrapper keeps hook identities distinct even for identical payloads.
pub struct List<H: Hook>(pub Vec<Handler<Callback<H>>>);
impl<H: Hook> Default for List<H> {
    fn default() -> Self {
        Self(Vec::new())
    }
}
/// Insert after every handler of the same or a lower priority.
pub fn ordered<F>(list: &mut Vec<Handler<F>>, handler: Handler<F>) {
    let i = list.partition_point(|h| h.priority <= handler.priority);
    list.insert(i, handler);
}

#[derive(Default)]
pub struct App {
    pub world: World,
    pub schedule: Schedule,
    /// Accepted time not yet consumed by a fixed tick.
    pub remainder: Duration,
    /// Indexed by `Stage as usize`, each sorted by priority then registration.
    pub systems: [Vec<Handler<System>>; 6],
    pub plugins: HashSet<TypeId>,
    /// One [`List<H>`] per hook type.
    pub hooks: Resources,
    /// Last handler id handed out.
    pub next: u64,
    #[cfg(feature = "devtools")]
    pub profile: Option<Vec<crate::devtools::Span>>,
}
impl App {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_schedule(schedule: Schedule) -> Self {
        Self {
            schedule,
            ..Self::new()
        }
    }
    pub fn schedule(&self) -> Schedule {
        self.schedule
    }
    /// Install once per concrete type. Mark before build to break dependency cycles.
    pub fn add_plugin<P: Plugin>(&mut self, plugin: P) -> &mut Self {
        if self.plugins.insert(TypeId::of::<P>()) {
            plugin.build(self)
        }
        self
    }
    /// Ids repeat only after 2⁶⁴ registrations.
    pub fn next_id(&mut self) -> HandlerId {
        self.next = self.next.wrapping_add(1);
        HandlerId(self.next)
    }
    #[cfg_attr(feature = "devtools", track_caller)]
    pub fn add_system(
        &mut self,
        stage: Stage,
        system: impl FnMut(&mut World) + Send + 'static,
    ) -> HandlerId {
        self.add_system_at(stage, 0, system)
    }
    /// Lower priority numbers run first; ties keep registration order. Startup
    /// systems installed after startup run once at the start of the next frame.
    #[cfg_attr(feature = "devtools", track_caller)]
    pub fn add_system_at(
        &mut self,
        stage: Stage,
        priority: i32,
        system: impl FnMut(&mut World) + Send + 'static,
    ) -> HandlerId {
        let id = self.next_id();
        ordered(
            &mut self.systems[stage as usize],
            Handler {
                id,
                priority,
                #[cfg(feature = "devtools")]
                source: std::panic::Location::caller(),
                run: Box::new(system),
            },
        );
        id
    }
    pub fn remove_system(&mut self, id: HandlerId) -> bool {
        for list in &mut self.systems {
            if let Some(i) = list.iter().position(|s| s.id == id) {
                list.remove(i);
                return true;
            }
        }
        false
    }
    #[cfg_attr(feature = "devtools", track_caller)]
    pub fn on<H: Hook>(
        &mut self,
        priority: i32,
        run: impl for<'a> FnMut(&mut World, &mut H::Data<'a>) + Send + 'static,
    ) -> HandlerId {
        let id = self.next_id();
        ordered(
            &mut self.hooks.init::<List<H>>().0,
            Handler {
                id,
                priority,
                #[cfg(feature = "devtools")]
                source: std::panic::Location::caller(),
                run: Box::new(run),
            },
        );
        id
    }
    pub fn off<H: Hook>(&mut self, id: HandlerId) -> bool {
        let Some(List(list)) = self.hooks.get_mut::<List<H>>() else {
            return false;
        };
        let Some(i) = list.iter().position(|s| s.id == id) else {
            return false;
        };
        list.remove(i);
        true
    }
    pub fn emit<H: Hook>(&mut self, data: &mut H::Data<'_>) {
        if let Some(List(list)) = self.hooks.get_mut::<List<H>>() {
            for h in list {
                (h.run)(&mut self.world, data)
            }
        }
    }
    /// Run one stage's systems in order. `step` calls this for every stage.
    pub fn run(&mut self, stage: Stage) {
        for h in &mut self.systems[stage as usize] {
            #[cfg(feature = "devtools")]
            let start = self.profile.as_ref().map(|_| std::time::Instant::now());
            (h.run)(&mut self.world);
            #[cfg(feature = "devtools")]
            if let (Some(t), Some(profile)) = (start, &mut self.profile) {
                let ms = crate::devtools::ms(t.elapsed());
                profile.push(crate::devtools::Span {
                    stage: match stage {
                        Stage::Startup => "Startup",
                        Stage::PreUpdate => "PreUpdate",
                        Stage::FixedUpdate => "FixedUpdate",
                        Stage::Update => "Update",
                        Stage::PostUpdate => "PostUpdate",
                        Stage::Extract => "Extract",
                    },
                    system: h.id.0,
                    priority: h.priority,
                    source: h.source.to_string(),
                    ms,
                });
            }
        }
    }
    pub fn step(&mut self, delta: Duration) -> FrameStats {
        let Schedule {
            fixed,
            max_delta,
            max_steps,
        } = self.schedule;
        let dt = delta.min(max_delta);
        let mut stats = FrameStats {
            clamped: delta - dt,
            ..Default::default()
        };
        let t = &mut self.world.time;
        t.frame += 1;
        t.delta = dt;
        t.elapsed = t.elapsed.saturating_add(dt);
        self.run(Stage::Startup);
        self.systems[Stage::Startup as usize].clear();
        self.run(Stage::PreUpdate);
        // Integer division avoids a catch-up loop even after a very long suspension.
        // A zero interval has no ticks to run: nothing is due and nothing carries over.
        let nanos = self.remainder.as_nanos() + dt.as_nanos();
        let due = nanos.checked_div(fixed.as_nanos()).unwrap_or(0);
        stats.fixed_steps = due.min(max_steps as u128) as u32;
        stats.skipped_ticks = due - stats.fixed_steps as u128;
        let rest = nanos.checked_rem(fixed.as_nanos()).unwrap_or(0);
        self.remainder =
            Duration::new((rest / 1_000_000_000) as u64, (rest % 1_000_000_000) as u32);
        self.world.time.delta = fixed;
        for _ in 0..stats.fixed_steps {
            self.world.time.tick += 1;
            self.run(Stage::FixedUpdate);
        }
        self.world.time.delta = dt;
        self.world.time.alpha = if fixed.is_zero() {
            0.
        } else {
            ((rest as f64 / fixed.as_nanos() as f64) as f32).min(1.0f32.next_down())
        };
        self.run(Stage::Update);
        self.run(Stage::PostUpdate);
        stats.transforms = self.world.scene.update_world();
        self.run(Stage::Extract);
        stats
    }
}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}
    assert_send::<Scene>();
    assert_sync::<Scene>();
    assert_send::<Resources>();
    assert_send::<World>();
    assert_send::<App>();
};
