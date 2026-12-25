//! An internal pressure pulse can overturn the radial surface. At that point
//! replace the entire enclosed volume with moving equal-volume fluid samples.
use super::{
    asteroid::{Asteroid, SPACING},
    barrage::{LIGHTS, RACK},
};
use anyhow::{Context, Result};
use vela::{
    fluid::{Liquid, liquid::Parcel},
    glam::{IVec3, Vec3Swizzles},
    particles::Source,
    physics::{Aabb, Packet},
    prelude::*,
    water::{Droplet, droplet::SurfaceContact},
};

pub const BULK: usize = 6144;
#[derive(Clone, Copy)]
pub struct Drive {
    pub velocity: Vec3,
    pub position: Vec3,
    pub remaining: f32,
}
pub struct Cavity {
    pub water: Liquid,
    pub bounds: Vec<Packet>,
    pub drives: Vec<Drive>,
    pub age: f32,
    pub core_hits: usize,
    pub specific: f32,
}
impl Cavity {
    pub fn new() -> Result<Self> {
        let mut water = Liquid::new(BULK, 0.45).context("bulk water")?;
        water.iterations = 2;
        water.cohesion = 11.;
        // `Liquid::step` has a table of its own and leaves this one empty: `advance` files the
        // bulk here and `entrain` looks the spray up.
        water.buckets = vec![None; (BULK * 2).next_power_of_two()];
        Ok(Self {
            water,
            bounds: Vec::with_capacity(BULK.div_ceil(4)),
            drives: Vec::with_capacity(RACK),
            age: 0.,
            core_hits: 0,
            specific: 0.,
        })
    }
    pub fn open(&self) -> bool {
        !self.water.parcels.is_empty()
    }
    pub fn penetrate(&mut self, hit: SurfaceContact, velocity: Vec3, mass: &Droplet) {
        let v = velocity - mass.velocity;
        let axis = v.normalize_or_zero();
        let travel = (mass.center - hit.position).dot(axis).max(0.);
        let speed = v.length() * 0.71;
        self.drives.push(Drive {
            velocity: axis * speed,
            position: hit.position,
            remaining: travel / speed.max(1.),
        });
    }
    /// Staggered lattice clipped by the *current* wave mesh, not a sphere.
    /// Choose the spacing after counting so the conversion loses no volume.
    pub fn release(&mut self, mass: &Droplet, drive: Drive) {
        let samples = &mut self.water.parcels;
        let pitch = (mass.volume / (BULK as f32 * 0.79)).cbrt();
        let radius = mass
            .points
            .iter()
            .map(|v| v.length_squared())
            .fold(0., f32::max)
            .sqrt();
        let n = (radius / pitch).ceil() as i32;
        let rotation = Quat::from_rotation_arc(Vec3::Z, drive.velocity.normalize());
        let mut center = Vec3::ZERO;
        let mut drift = Vec3::ZERO;
        'fill: for z in -n..=n {
            for y in -n..=n {
                for x in -n..=n {
                    let v = Vec3::new(
                        x as f32 + 0.5 * ((y + z) & 1) as f32,
                        y as f32 + 0.5 * (z & 1) as f32,
                        z as f32,
                    );
                    let offset = rotation * (v * pitch);
                    let p = mass.center + offset;
                    if offset.length_squared() > radius * radius {
                        continue;
                    }
                    let hit = mass.contact(p);
                    if hit.distance > 0. {
                        continue;
                    }
                    let velocity =
                        (hit.velocity - mass.velocity) * (-hit.distance * hit.distance).exp();
                    samples.push(Parcel {
                        position: p,
                        velocity,
                        tag: 0,
                    });
                    center += offset;
                    drift += velocity;
                    if samples.len() == BULK {
                        break 'fill;
                    }
                }
            }
        }
        let count = samples.len() as f32;
        self.water.spacing = (mass.volume / count).cbrt();
        for p in samples {
            p.position -= center / count;
            p.velocity += mass.velocity - drift / count;
        }
    }
    /// A fast inner layer catches the slower outer layer, feeding an expanding
    /// sheet. Angular variation stretches it into rims and ligaments. Subtract
    /// mean expansion to avoid accelerating the centre of mass with the blast.
    pub fn expand(&mut self, origin: Vec3, specific: f32) {
        let mut drift = Vec3::ZERO;
        let mut energy = 0.;
        let mut work = 0.;
        let mut velocity = Vec3::ZERO;
        let count = self.water.parcels.len() as f32;
        for (p, s) in self.water.parcels.iter().zip(&mut self.water.scratch) {
            let r = p.position - origin;
            let d = r.normalize_or_zero();
            let wave = (d * 7.3 + d.yzx() * 3.8).sin();
            let pulse = 1. + 0.18 * wave.element_sum();
            let flow = d * pulse + 0.24 * (wave - d * d.dot(wave));
            s.sum = flow / (1. + 0.115 * r.length_squared());
            drift += s.sum;
            energy += s.sum.length_squared();
            work += p.velocity.dot(s.sum);
            velocity += p.velocity;
        }
        drift /= count;
        // Include the work against the current velocity field so overlapping
        // pulses add their energies, not their peak speeds.
        let variance = (energy / count - drift.length_squared()).max(1e-6);
        let cross = (work - velocity.dot(drift)) / count;
        let scale = ((cross * cross + 2. * variance * specific).sqrt() - cross) / variance;
        for (p, s) in self.water.parcels.iter_mut().zip(&self.water.scratch) {
            p.velocity += scale * (s.sum - drift);
        }
        self.specific += specific;
    }
    pub fn advance(&mut self, dt: f32, missiles: bool, spray: bool) {
        self.age += dt;
        let peak = self
            .water
            .parcels
            .iter()
            .map(|p| p.velocity.length_squared())
            .fold(0., f32::max)
            .sqrt();
        let steps = (peak * dt / (0.8 * self.water.spacing))
            .ceil()
            .clamp(1., 12.) as usize;
        for _ in 0..steps {
            self.water.step(dt / steps as f32, |_| Vec3::ZERO);
        }
        // No compaction: keep the final solver pairs for surface covariance.
        // Re-bucket corrected positions only for cross-resolution contacts.
        if spray {
            let water = &mut self.water;
            water.buckets.fill(None);
            for (i, (p, s)) in water.parcels.iter().zip(&mut water.scratch).enumerate() {
                s.cell = (p.position / (2. * water.spacing)).floor().as_ivec3();
                let key = Liquid::bucket(s.cell, water.buckets.len() - 1);
                s.next = water.buckets[key].replace(i);
            }
        }
        self.bounds.clear();
        if !missiles {
            return;
        }
        let half = Vec3::splat(0.68 * self.water.spacing);
        for group in self.water.parcels.chunks(4) {
            let mut packet = Packet::default();
            for (lane, p) in group.iter().enumerate() {
                packet.set(
                    lane,
                    Aabb {
                        center: p.position,
                        half,
                    },
                );
            }
            self.bounds.push(packet);
        }
    }
    /// Swept missile vs actual moving liquid, including holes in the sheet.
    pub fn crossing(&self, from: Vec3, to: Vec3) -> Option<Vec3> {
        let delta = to - from;
        let axis = delta.normalize_or_zero();
        let radius2 = (0.68 * self.water.spacing).powi(2);
        let mut nearest = f32::INFINITY;
        for (group, packet) in self.water.parcels.chunks(4).zip(&self.bounds) {
            let mut mask = packet.mask(from.min(to), from.max(to)) & ((1 << group.len()) - 1);
            while mask != 0 {
                let p = group[mask.trailing_zeros() as usize].position - from;
                mask &= mask - 1;
                let along = p.dot(axis);
                let h2 = radius2 - (p - axis * along).length_squared();
                if h2 >= 0. && along + h2.sqrt() >= 0. {
                    nearest = nearest.min((along - h2.sqrt()).max(0.));
                }
            }
        }
        (nearest <= delta.length()).then_some(from + axis * nearest)
    }
    /// Couple the two resolutions with a dissipative, equal and opposite
    /// impulse. Fine spray stays liquid rather than sticking to an invisible hull.
    pub fn entrain(&mut self, drop: &mut Parcel) -> bool {
        let water = &mut self.water;
        let h = water.spacing * 2.;
        let base = ((drop.position / h) - Vec3::splat(0.5)).floor().as_ivec3();
        let mut best = (0.78 * water.spacing).powi(2);
        let mut index = None;
        for i in 0..8 {
            let cell = base + IVec3::new(i & 1, (i >> 1) & 1, i >> 2);
            let mut cursor = water.buckets[Liquid::bucket(cell, water.buckets.len() - 1)];
            while let Some(id) = cursor {
                cursor = water.scratch[id].next;
                let d2 = water.parcels[id].position.distance_squared(drop.position);
                if d2 < best {
                    best = d2;
                    index = Some(id);
                }
            }
        }
        let Some(index) = index else {
            return false;
        };
        let bulk = &mut water.parcels[index];
        let ratio = (SPACING / water.spacing).powi(3);
        let dv = (bulk.velocity - drop.velocity) * (0.72 / (1. + ratio));
        drop.velocity += dv;
        bulk.velocity -= dv * ratio;
        true
    }
}
impl Asteroid {
    pub fn detonate(&mut self, position: Vec3) {
        self.barrage.flashes[self.barrage.hits % LIGHTS] = position.extend(1.);
        self.barrage.hits += 1;
        for (id, count, speed) in [(1, 240, 12.), (2, 780, 8.)] {
            let e = &mut self.fx.emitters[id];
            e.burst(
                Source {
                    origin: position,
                    velocity: self.mass.velocity,
                    spread: Vec3::splat(speed),
                    ..e.source
                },
                count,
                &(),
            );
        }
    }
    pub fn propagate(&mut self, dt: f32) {
        let mut completed = [None; RACK];
        let mut end = 0;
        self.cavity.drives.retain_mut(|d| {
            d.position += (d.velocity + self.mass.velocity) * d.remaining.min(dt);
            d.remaining -= dt;
            if d.remaining > 0. {
                return true;
            }
            completed[end] = Some(*d);
            end += 1;
            false
        });
        for d in completed.into_iter().flatten() {
            let r = d.position.distance(self.mass.center);
            if r < 2.25 {
                self.cavity.core_hits += 1;
            }
            let coupling = (1. - (r / 4.2).powi(2)).max(0.).powi(2);
            if !self.cavity.open() && coupling > 0.08 {
                self.cavity.release(&self.mass, d);
            }
            if self.cavity.open() {
                if coupling > 0. {
                    self.cavity
                        .expand(d.position, 1500. * coupling / self.mass.volume);
                }
            } else {
                for (p, n) in self.mass.points.iter().zip(&mut self.mass.nodes) {
                    let q = (*p + self.mass.center).distance_squared(d.position);
                    n.speed += 9. * (-0.42 * q).exp();
                }
            }
            self.detonate(d.position);
        }
        if self.cavity.open() {
            self.mass.center += dt * self.mass.velocity;
            self.cavity.advance(
                dt,
                !self.barrage.flight.is_empty(),
                !self.liquid.parcels.is_empty(),
            );
        }
    }
}
