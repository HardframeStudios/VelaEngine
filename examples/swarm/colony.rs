use super::planet::{HIVES, LURE, POLLEN, Planet, SAP};
#[path = "mind.rs"]
pub mod mind;
use mind::{Activity, Mind};
use std::{
    sync::{Mutex, PoisonError, RwLock},
    time::{Duration, Instant},
};
use vela::{
    glam::{Vec2, Vec3A, Vec4},
    navigation::nearest,
    prelude::{Events, World},
    workers::parallel_for,
};

pub const BATCH: usize = 1024;
pub const NAMES: [&str; 6] = ["DUNE", "GLASS", "TIGER", "STAG", "SPARK", "TITAN"];
pub const COLORS: [[u8; 4]; NAMES.len()] = [
    [255, 143, 20, 255],
    [18, 230, 204, 255],
    [251, 23, 50, 255],
    [164, 96, 255, 255],
    [189, 254, 73, 255],
    [255, 91, 23, 255],
];
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Species {
    Dune,
    Glass,
    Tiger,
    Stag,
    Spark,
    Titan,
}
use Species::*;

pub struct Beetle {
    pub mind: Mind,
    pub position: Vec3A,
    pub heading: Vec3A,
    pub cell: usize,
    pub kind: Species,
    pub cargo: bool,
    pub phase: f32,
    pub bias: f32,
}

impl Beetle {
    pub fn scale(&self) -> f32 {
        let size = match self.kind {
            Dune => 0.95,
            Glass => 0.74,
            Tiger => 1.48,
            Stag => 1.23,
            Spark => 0.36,
            Titan => 4.85,
        };
        size * (1. + 0.19 * self.bias)
    }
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
/// A shifted 4x4 grid per cell keeps local separation linear even at a lure.
#[derive(Clone, Copy, Default)]
pub struct Cluster {
    sum: Vec2,
    count: u32,
}
impl Cluster {
    pub fn slot(p: Vec2, shift: Vec2) -> usize {
        let q = (p * 64. + shift).clamp(Vec2::ZERO, Vec2::splat(3.));
        q.y as usize * 4 + q.x as usize
    }
}
#[derive(Clone, Copy, Default)]
pub struct Crowd {
    clusters: [Cluster; 16],
    prey: Sight,
    hunters: Sight,
    center: Vec2,
    count: u32,
    guards: u32,
    // XYZ and shell radius. Bounded even at a crowded beacon.
    titans: [Vec4; 4],
    occupied: usize,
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
/// What a cell's `Crowd` counts a beetle as.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Role {
    Other,
    Hunter,
    Guard,
    Prey,
    Titan,
}
/// One beetle as its cell perceives it this tick: 16 bytes instead of the 112-byte
/// `Beetle`, written by the worker that owns the batch and read by one crowd shard.
#[derive(Clone, Copy)]
pub struct Seen {
    p: [f32; 2],
    cell: u32,
    /// Index into `Batch::shells` when `role` is `Titan`.
    shell: u16,
    slot: u8,
    role: Role,
}
/// Crowd shards per tick. Each takes a contiguous run of cells and the `Seen` records
/// every batch sorted into its bucket, so a cell still meets its beetles in population
/// order whatever the worker count.
pub const SHARDS: usize = 16;
pub struct Batch {
    pub bugs: Vec<Beetle>,
    events: Events<Transfer>,
    pursuits: u64,
    /// In population order, for `advance`.
    seen: Vec<Seen>,
    /// The same records grouped by crowd shard, each group in population order.
    binned: Vec<Seen>,
    /// `binned[ends[k - 1]..ends[k]]` belongs to shard `k`.
    ends: [u32; SHARDS],
    /// XYZ and shell radius of this batch's titans.
    shells: Vec<Vec4>,
}
pub struct Colony {
    pub map: Planet,
    pub groups: Vec<RwLock<Batch>>,
    pub counts: [usize; NAMES.len()],
    pub body_radius: f32,
    pub workers: usize,
    pub stats: Stats,
    pub elapsed: Duration,
    pub ticks: u64,
    pub seconds: f32,
    pub rate: f32,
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
        let mut counts = [0; NAMES.len()];
        let mut groups = Vec::with_capacity(count.div_ceil(BATCH));
        for first in (0..count).step_by(BATCH) {
            let n = (count - first).min(BATCH);
            let mut bugs = Vec::with_capacity(n);
            for local in 0..n {
                // A stable subject per caste for --track; the rest are seeded.
                let roll = (rand() * 1000.) as u32;
                let kind = match (first + local, roll) {
                    (0, _) => Dune,
                    (1, _) => Glass,
                    (2, _) => Tiger,
                    (3, _) => Stag,
                    (4, _) => Spark,
                    (5, _) => Titan,
                    (_, 0..400) => Dune,
                    (_, 400..650) => Glass,
                    (_, 650..765) => Tiger,
                    (_, 765..850) => Stag,
                    (_, 850..992) => Spark,
                    _ => Titan,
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
                    mind: Mind::new(first + local, phase),
                    position,
                    heading,
                    cell: map.closest(position, cell),
                    kind,
                    cargo,
                    phase,
                    bias: rand() * 2. - 1.,
                });
            }
            groups.push(RwLock::new(Batch {
                bugs,
                events: Events::with_capacity(n),
                pursuits: 0,
                seen: Vec::with_capacity(n),
                binned: Vec::with_capacity(n),
                ends: [0; SHARDS],
                shells: Vec::with_capacity(n),
            }));
        }
        Self {
            crowds: vec![Crowd::default(); map.cells.len()],
            traffic: vec![0; map.cells.len()],
            map,
            groups,
            counts,
            body_radius: 0.00165 * (65536. / count as f32).sqrt().clamp(0.30, 1.65),
            workers,
            paused: false,
            stats: Stats::default(),
            ticks: 0,
            seconds: 0.,
            rate: 1.,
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
            s.step(world.time.delta_seconds() * s.rate);
        }
    }
    pub fn step(&mut self, dt: f32) {
        let start = Instant::now();
        // Alternate the bin boundaries so neighbours on opposite sides can react.
        let shift = Vec2::new(
            1.75 + (self.ticks & 1) as f32 * 0.5,
            1.75 + (self.ticks & 2) as f32 * 0.25,
        );
        // Freeze perception before dispatch: no order-dependent reads across workers.
        // Each batch first reduces its beetles to `Seen` records on its own worker; the
        // 112-byte beetles were last written there, and one thread walking all of them
        // took two thirds of the tick.
        let shards = self.workers.clamp(1, SHARDS);
        let span = self.crowds.len().div_ceil(shards).max(1);
        let (map, radius) = (&self.map, self.body_radius);
        parallel_for(self.groups.len(), self.workers, |i| {
            self.groups[i]
                .write()
                .unwrap_or_else(PoisonError::into_inner)
                .perceive(map, shift, radius, span);
        });
        let mut parts = self.crowds.chunks_mut(span);
        let parts: [Mutex<&mut [Crowd]>; SHARDS] =
            std::array::from_fn(|_| Mutex::new(parts.next().unwrap_or_default()));
        let groups = &self.groups;
        parallel_for(shards, self.workers, |shard| {
            let mut part = parts[shard].lock().unwrap_or_else(PoisonError::into_inner);
            part.fill(Crowd::default());
            let first = shard * span;
            for group in groups {
                let batch = group.read().unwrap_or_else(PoisonError::into_inner);
                let begin = shard.checked_sub(1).map_or(0, |k| batch.ends[k]) as usize;
                for seen in &batch.binned[begin..batch.ends[shard] as usize] {
                    if let Some(crowd) = part.get_mut(seen.cell as usize - first) {
                        crowd.see(seen, &batch.shells);
                    }
                }
            }
        });
        for (c, t) in self.crowds.iter_mut().zip(&mut self.traffic) {
            c.center /= c.count.max(1) as f32;
            *t = c.count / 3 + c.hunters.used as u32 * 3 + u32::from(c.occupied > 0) * 25;
        }
        if self.ticks.is_multiple_of(12) {
            let route = (self.ticks / 12) as usize % 3;
            self.map.route(route, &self.traffic);
            self.stats.rebuilds += 1;
        }
        parallel_for(self.groups.len(), self.workers, |i| {
            let mut batch = self.groups[i]
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            batch.advance(&self.map, &self.crowds, dt, self.body_radius);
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
        self.seconds += dt;
    }
    pub fn beetle_at(&mut self, mut index: usize) -> Option<&Beetle> {
        for g in &mut self.groups {
            let bugs = &g.get_mut().unwrap_or_else(PoisonError::into_inner).bugs;
            if index < bugs.len() {
                return Some(&bugs[index]);
            }
            index -= bugs.len();
        }
        None
    }
    pub fn focus_zoom(&mut self, tracked: usize) -> f32 {
        self.beetle_at(tracked).map_or(140., |b| match b.kind {
            Titan => 64.,
            Spark => 420.,
            _ => 140.,
        })
    }
    pub fn next_species(&mut self, tracked: usize) -> usize {
        let Some(current) = self.beetle_at(tracked).map(|b| b.kind as usize) else {
            return 0;
        };
        let n = self.counts.len();
        let other = (1..n)
            .map(|k| (current + k) % n)
            .find(|&k| self.counts[k] > 0);
        other
            .and_then(|kind| self.beetles().position(|b| b.kind as usize == kind))
            .unwrap_or(tracked)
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
impl Crowd {
    /// Count one beetle. `shells` holds the bodies of its batch's titans.
    fn see(&mut self, seen: &Seen, shells: &[Vec4]) {
        let p = Vec2::from_array(seen.p);
        let cluster = &mut self.clusters[usize::from(seen.slot)];
        cluster.sum += p;
        cluster.count += 1;
        self.count += 1;
        self.center += p;
        match seen.role {
            Role::Hunter => self.hunters.add(p),
            Role::Guard => self.guards += 1,
            Role::Prey => self.prey.add(p),
            Role::Titan => {
                if let (Some(shell), Some(slot)) = (
                    shells.get(usize::from(seen.shell)),
                    self.titans.get_mut(self.occupied),
                ) {
                    *slot = *shell;
                    self.occupied += 1;
                }
            }
            Role::Other => (),
        }
    }
}
impl Batch {
    /// Reduce every beetle to what its cell's crowd needs to know about it, then sort
    /// the records by the crowd shard that owns `span` consecutive cells.
    fn perceive(&mut self, map: &Planet, shift: Vec2, radius: f32, span: usize) {
        self.seen.clear();
        self.shells.clear();
        let mut counts = [0u32; SHARDS];
        for b in &self.bugs {
            let p = map.cells[b.cell].plane(b.position);
            let mut shell = 0;
            let role = match b.kind {
                Tiger if b.mind.activity == Activity::Hunt => Role::Hunter,
                Stag if b.mind.activity != Activity::Rest => Role::Guard,
                Glass | Dune => Role::Prey,
                Titan => {
                    shell = self.shells.len() as u16;
                    self.shells.push(b.position.extend(radius * b.scale()));
                    Role::Titan
                }
                _ => Role::Other,
            };
            counts[(b.cell / span).min(SHARDS - 1)] += 1;
            self.seen.push(Seen {
                p: p.to_array(),
                cell: b.cell as u32,
                shell,
                slot: Cluster::slot(p, shift) as u8,
                role,
            });
        }
        // A stable counting sort: every shard reads its beetles in population order.
        let mut next = [0u32; SHARDS];
        let mut total = 0;
        for ((next, end), count) in next.iter_mut().zip(&mut self.ends).zip(counts) {
            *next = total;
            total += count;
            *end = total;
        }
        self.binned.clear();
        self.binned.extend_from_slice(&self.seen);
        for seen in &self.seen {
            let cursor = &mut next[(seen.cell as usize / span).min(SHARDS - 1)];
            self.binned[*cursor as usize] = *seen;
            *cursor += 1;
        }
    }
    fn advance(&mut self, map: &Planet, crowds: &[Crowd], dt: f32, radius: f32) {
        self.pursuits = 0;
        for (bug, seen) in self.bugs.iter_mut().zip(&self.seen) {
            let i = bug.cell;
            let cell = &map.cells[i];
            let crowd = &crowds[i];
            // The plane position and cluster bin `perceive` froze for this tick.
            let p = Vec2::from_array(seen.p);
            let (mut wish, speed) = bug.decide(map, crowd, p, dt, &mut self.events);
            if speed == 0. {
                continue;
            }
            self.pursuits += u64::from(matches!(
                bug.mind.activity,
                Activity::Hunt | Activity::Defend | Activity::Siege
            ));
            let away = p - crowd.center;
            wish += away * (crowd.count.min(18) as f32 * 0.86) + wish.perp() * bug.bias * 0.50;
            let cluster = crowd.clusters[usize::from(seen.slot)];
            if cluster.count > 1 {
                let offset = p - cluster.sum / cluster.count as f32;
                let falloff = (1. - offset.length_squared() * 16_000.).max(0.);
                wish += offset.normalize_or_zero() * (1.45 * falloff);
            }
            // A titan clears a path on the ground. Flying scouts can pass above it.
            if bug.kind == Titan {
                // A siege shell can span a cell boundary. Resolve the deepest
                // contact against the same immutable poses on every worker.
                let mut correction = Vec3A::ZERO;
                let mut deepest = 0.;
                for index in std::iter::once(i).chain(cell.adjacent.iter().copied()) {
                    let near = &crowds[index];
                    for other in &near.titans[..near.occupied] {
                        let delta = bug.position - Vec3A::from(other.truncate());
                        let d2 = delta.length_squared();
                        let gap = radius * bug.scale() + other.w;
                        if d2 > 0. && d2 < gap * gap {
                            let d = d2.sqrt();
                            if gap - d > deepest {
                                deepest = gap - d;
                                correction = delta / d;
                            }
                        }
                    }
                }
                if deepest > 0. {
                    wish += cell.plane(correction) * 3.;
                    bug.position =
                        (bug.position + correction * (deepest * 0.51).min(dt * 0.12)).normalize();
                }
            } else if bug.kind != Spark {
                for other in &crowd.titans[..crowd.occupied] {
                    let offset = p - cell.plane(other.truncate().into());
                    let force = (1. - offset.length_squared() / (other.w * other.w * 3.2)).max(0.);
                    wish += offset.normalize_or_zero() * (force * 4.);
                }
            }
            let desired = cell.east * wish.x + cell.north * wish.y;
            let heading = bug.heading.lerp(desired, (dt * 13.).min(1.));
            let dir =
                (heading - bug.position * heading.dot(bug.position)).normalize_or(bug.heading);
            let travel = speed * (1. + bug.bias * 0.17) * dt;
            bug.position = (bug.position + dir * travel).normalize();
            bug.heading = dir;
            // Roughly two tripod cycles per shell length. Wrap whole antenna
            // cycles too (the feelers oscillate at half the leg frequency).
            bug.phase =
                (bug.phase + travel * (3300. / bug.scale())).rem_euclid(2. * std::f32::consts::TAU);
            bug.cell = map.closest(bug.position, i);
        }
    }
}
