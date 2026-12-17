use super::planet::{HIVES, LURE, POLLEN, Planet, SAP};
use std::{
    sync::{Mutex, PoisonError},
    time::{Duration, Instant},
};
use vela::{
    glam::{Vec2, Vec3A},
    navigation::nearest,
    prelude::{Events, World},
    workers::parallel_for,
};

pub const BATCH: usize = 1024;
pub const COLORS: [[u8; 4]; 4] = [
    [255, 143, 20, 255],
    [18, 230, 204, 255],
    [251, 23, 50, 255],
    [164, 96, 255, 255],
];
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Species {
    Dune,
    Glass,
    Tiger,
    Stag,
}
use Species::*;

pub struct Beetle {
    pub position: Vec3A,
    pub heading: Vec3A,
    pub cell: usize,
    pub kind: Species,
    pub cargo: bool,
    pub phase: f32,
    pub bias: f32,
}

/// Bounded local perception: even a stampede through one cell never causes an
/// all-pairs scan. Store candidates in the cell's orthonormal tangent frame.
#[derive(Clone, Copy, Default)]
pub struct Sight {
    points: [[f32; 2]; 16],
    used: usize,
}
impl Sight {
    fn add(&mut self, point: Vec2) {
        if let Some(slot) = self.points.get_mut(self.used) {
            *slot = point.to_array();
            self.used += 1;
        }
    }
    fn relative(&self, point: Vec2) -> Option<Vec2> {
        let i = nearest(point, &self.points[..self.used])?;
        Some(Vec2::from_array(self.points[i]) - point)
    }
}
#[derive(Clone, Copy, Default)]
pub struct Crowd {
    prey: Sight,
    hunters: Sight,
    center: Vec2,
    count: u32,
    guards: u32,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub pickups: u64,
    pub deliveries: u64,
    pub pursuits: u64,
    pub rebuilds: u64,
}
pub enum Transfer {
    Gather,
    Deposit,
}
pub struct Batch {
    pub bugs: Vec<Beetle>,
    events: Events<Transfer>,
    pursuits: u64,
}
pub struct Colony {
    pub map: Planet,
    pub groups: Vec<Mutex<Batch>>,
    pub counts: [usize; 4],
    pub workers: usize,
    pub stats: Stats,
    pub elapsed: Duration,
    pub ticks: u64,
    pub paused: bool,
    crowds: Vec<Crowd>,
    traffic: Vec<u32>,
}

impl Colony {
    pub fn new(count: usize, workers: usize) -> Self {
        let map = Planet::default();
        let mut seed = 0x55ff_11b9u32;
        let mut rand = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed >> 8) as f32 * (1. / 16777216.)
        };
        let mut counts = [0; 4];
        let mut groups = Vec::with_capacity(count.div_ceil(BATCH));
        for first in (0..count).step_by(BATCH) {
            let n = (count - first).min(BATCH);
            let mut bugs = Vec::with_capacity(n);
            for _ in 0..n {
                let kind = match (rand() * 10.) as u8 {
                    0..=4 => Dune,
                    5..=7 => Glass,
                    8 => Tiger,
                    _ => Stag,
                };
                counts[kind as usize] += 1;
                let cargo = rand() < 0.5 && matches!(kind, Dune | Glass);
                let route = if cargo {
                    HIVES
                } else if kind == Glass {
                    SAP
                } else {
                    POLLEN
                };
                // Start part of the population in transit along existing trails.
                let mut cell = (rand() * map.cells.len() as f32) as usize;
                for _ in 0..(rand() * 6.) as u32 {
                    let next = map.flow[route][cell];
                    if map.flow[route][next] == next {
                        break;
                    }
                    cell = next;
                }
                let here = &map.cells[cell];
                let next = map.cells[map.flow[route][cell]].p;
                let phase = rand() * std::f32::consts::TAU;
                let (s, c) = phase.sin_cos();
                let offset = here.east * s + here.north * c;
                let position = (here.p.lerp(next, rand()) + offset * rand() * 0.026).normalize();
                let toward = (next - position + offset * 0.015).normalize_or(offset);
                let heading = (toward - position * toward.dot(position)).normalize_or(here.east);
                bugs.push(Beetle {
                    position,
                    heading,
                    cell: map.closest(position, cell),
                    kind,
                    cargo,
                    phase,
                    bias: rand() * 2. - 1.,
                });
            }
            groups.push(Mutex::new(Batch {
                bugs,
                events: Events::with_capacity(n),
                pursuits: 0,
            }));
        }
        Self {
            crowds: vec![Crowd::default(); map.cells.len()],
            traffic: vec![0; map.cells.len()],
            map,
            groups,
            counts,
            workers,
            paused: false,
            stats: Stats::default(),
            ticks: 0,
            elapsed: Duration::ZERO,
        }
    }
    pub fn lure(&mut self, point: Option<Vec3A>) {
        self.map.sites[LURE].clear();
        if let Some(p) = point {
            let cell = self.map.closest(p, 0);
            self.map.sites[LURE].push(cell);
            self.map.route(LURE, &self.traffic);
        }
    }
    pub fn system(world: &mut World) {
        if let Some(s) = world.resources.get_mut::<Self>()
            && !s.paused
        {
            s.step(world.time.delta_seconds());
        }
    }
    pub fn step(&mut self, dt: f32) {
        let start = Instant::now();
        self.crowds.fill(Crowd::default());
        // Freeze perception before dispatch: no order-dependent reads across workers.
        for group in &mut self.groups {
            for b in &group.get_mut().unwrap_or_else(PoisonError::into_inner).bugs {
                let crowd = &mut self.crowds[b.cell];
                let p = self.map.cells[b.cell].plane(b.position);
                crowd.count += 1;
                crowd.center += p;
                match b.kind {
                    Tiger => crowd.hunters.add(p),
                    Stag => crowd.guards += 1,
                    _ => crowd.prey.add(p),
                }
            }
        }
        for (c, t) in self.crowds.iter_mut().zip(&mut self.traffic) {
            c.center /= c.count.max(1) as f32;
            *t = c.count / 3 + c.hunters.used as u32 * 3;
        }
        if self.ticks.is_multiple_of(12) {
            let route = (self.ticks / 12) as usize % 3;
            self.map.route(route, &self.traffic);
            self.stats.rebuilds += 1;
        }
        parallel_for(self.groups.len(), self.workers, |i| {
            let mut batch = self.groups[i]
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            batch.advance(&self.map, &self.crowds, dt);
        });
        for group in &mut self.groups {
            let batch = group.get_mut().unwrap_or_else(PoisonError::into_inner);
            self.stats.pursuits += batch.pursuits;
            for event in batch.events.drain() {
                match event {
                    Transfer::Gather => self.stats.pickups += 1,
                    Transfer::Deposit => self.stats.deliveries += 1,
                }
            }
        }
        self.elapsed = start.elapsed();
        self.ticks += 1;
    }
    pub fn beetles(&mut self) -> impl Iterator<Item = &Beetle> {
        self.groups.iter_mut().flat_map(|g| {
            g.get_mut()
                .unwrap_or_else(PoisonError::into_inner)
                .bugs
                .iter()
        })
    }
}
impl Batch {
    fn advance(&mut self, map: &Planet, crowds: &[Crowd], dt: f32) {
        self.pursuits = 0;
        for bug in &mut self.bugs {
            let i = bug.cell;
            let cell = &map.cells[i];
            let crowd = &crowds[i];
            let p = cell.plane(bug.position);
            let mut goal = match bug.kind {
                Glass => SAP,
                Stag => HIVES,
                _ => POLLEN,
            };
            let worker = matches!(bug.kind, Dune | Glass);
            if worker {
                if bug.cargo {
                    goal = HIVES;
                }
                if map.flow[goal][i] == i {
                    self.events.send(if bug.cargo {
                        Transfer::Deposit
                    } else {
                        Transfer::Gather
                    });
                    bug.cargo = !bug.cargo;
                    goal = if bug.cargo {
                        HIVES
                    } else if bug.kind == Dune {
                        POLLEN
                    } else {
                        SAP
                    };
                }
            }
            let lured = !map.sites[LURE].is_empty();
            if lured {
                goal = LURE;
            }
            let field = &map.flow[goal];
            let next = field[i];
            let aim = map.cells[next].p.lerp(map.cells[field[next]].p, 0.4);
            let mut wish = (cell.plane(aim) - p).normalize_or_zero();
            if next == i {
                wish = wish * 0.45 + wish.perp();
            }
            let mut speed = match bug.kind {
                Dune => 0.128,
                Glass => 0.205,
                Tiger => 0.247,
                Stag => 0.158,
            };
            let target = match bug.kind {
                Tiger => crowd.prey.relative(p),
                _ => crowd.hunters.relative(p),
            };
            if let Some(d) = target {
                if worker {
                    if d.length_squared() < 0.00032 && crowd.guards == 0 {
                        wish -= d.normalize_or_zero() * 1.45;
                        speed *= 1.22;
                    }
                } else {
                    self.pursuits += 1;
                    wish += d.normalize_or_zero() * if lured { 0.6 } else { 2.2 };
                }
            } else if !worker && !lured {
                // Patrol across the lanes rather than queuing at a depot.
                wish = wish * 0.34 + wish.perp() * if bug.bias > 0. { 1. } else { -1. };
            }
            let away = p - crowd.center;
            wish += away * (crowd.count.min(18) as f32 * 0.86) + wish.perp() * bug.bias * 0.38;
            let desired = cell.east * wish.x + cell.north * wish.y;
            let heading = bug.heading.lerp(desired, (dt * 13.).min(1.));
            let dir =
                (heading - bug.position * heading.dot(bug.position)).normalize_or(bug.heading);
            let travel = speed * (1. + bug.bias * 0.17) * dt;
            bug.position = (bug.position + dir * travel).normalize();
            bug.heading = dir;
            bug.phase = (bug.phase + travel * 190.).rem_euclid(std::f32::consts::TAU);
            bug.cell = map.closest(bug.position, i);
        }
    }
}
