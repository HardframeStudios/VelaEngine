//! Transfer impact energy along the incoming line. After rupture, simulate
//! independently rotating ice cells, free water and ballistic ejecta.
use super::{
    asteroid::{Asteroid, CAPACITY, SPACING, Shot},
    barrage::{LIGHTS, RACK, SPRAY},
    cells::{MAX_PIECES, reference},
};

use vela::{
    glam::Mat3,
    particles::Source,
    physics::{Aabb, Packet},
    prelude::*,
    water::{Droplet, droplet::SurfaceContact},
};

// Disruption threshold for internal detonations in the brittle ice matrix
// (J/kg). Not a strength of liquid water or a calibrated material constant.
pub const FAILURE: f32 = 0.65;
pub struct Piece {
    pub min: Vec3,
    pub max: Vec3,
    pub planes: Vec<Vec4>,
    pub pivot: Vec3,
    pub center: Vec3,
    pub volume: f32,
    pub rotation: Quat,
    pub spin: Vec3,
    pub velocity: Vec3,
    pub pressure: Vec3,
    pub torque: Vec3,
    pub inertia: f32,
}
impl Piece {
    pub fn new() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
            planes: Vec::with_capacity(24),
            pivot: Vec3::ZERO,
            center: Vec3::ZERO,
            volume: 0.,
            rotation: Quat::IDENTITY,
            spin: Vec3::ZERO,
            velocity: Vec3::ZERO,
            pressure: Vec3::ZERO,
            torque: Vec3::ZERO,
            inertia: 0.,
        }
    }
}
#[derive(Clone, Copy)]
pub struct Drive {
    pub entry: Vec3,
    pub velocity: Vec3,
    pub position: Vec3,
    pub remaining: f32,
}
pub struct Fracture {
    pub vertices: Vec<[[f32; 4]; 2]>,
    pub indices: Vec<u32>,
    pub bounds: Vec<Packet>,
    pub pieces: Vec<Piece>,
    pub drives: Vec<Drive>,
    pub age: f32,
    pub specific: f32,
    pub core_hits: usize,
    pub glow: f32,
}
impl Fracture {
    pub fn new() -> Self {
        Self {
            // Exact capacities are reserved after clipping, before tessellation.
            vertices: Vec::default(),
            indices: Vec::default(),
            bounds: vec![Packet::default(); MAX_PIECES.div_ceil(4)],
            pieces: Vec::with_capacity(MAX_PIECES),
            drives: Vec::with_capacity(RACK),
            age: 0.,
            specific: 0.,
            core_hits: 0,
            glow: 0.,
        }
    }
    pub fn broken(&self) -> bool {
        self.specific >= FAILURE
    }
    pub fn count(&self) -> usize {
        self.pieces.len().max(1)
    }
    pub fn integrity(&self) -> f32 {
        let pending = self
            .drives
            .iter()
            .map(|d| 1. / (1. + d.remaining * 10.))
            .fold(0., f32::max);
        (1. - self.specific / FAILURE - pending * 0.64).max(0.)
    }
    /// Follow the incoming line to closest approach. Rockets decelerate under
    /// the surface. Only a buried charge can initiate brittle failure.
    pub fn penetrate(&mut self, hit: SurfaceContact, velocity: Vec3, mass: &Droplet) {
        if self.drives.len() == self.drives.capacity() {
            return;
        }
        let v = velocity - mass.velocity;
        let axis = v.normalize_or_zero();
        let travel = (mass.center - hit.position).dot(axis).max(0.);
        let speed = v.length() * 0.71;
        self.drives.push(Drive {
            entry: hit.position,
            velocity: axis * speed,
            position: hit.position,
            remaining: travel / speed.max(1.),
        });
    }
    /// Broadphase four transformed boxes at a time, then inverse-map a point
    /// into the reference cage. Test the active Voronoi half-spaces, not a
    /// hidden whole meteor, so subsequent shots can pass through real gaps.
    pub fn inside(&self, mass: &Droplet, p: Vec3) -> Option<(SurfaceContact, Option<usize>)> {
        if !self.broken() {
            if p.distance_squared(mass.center) > (8.5 * mass.scale).powi(2) {
                return None;
            }
            let h = mass.contact(p);
            return (h.distance <= 0.).then_some((h, None));
        }
        for (group, packet) in self.bounds.iter().enumerate() {
            let mut mask = packet.mask(p, p);
            while mask != 0 {
                let i = group * 4 + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let b = self.pieces.get(i)?;
                let r = p - b.center;
                let local = b.rotation.conjugate() * r + b.pivot;
                if local.cmplt(b.min).any() || local.cmpgt(b.max).any() {
                    continue;
                }
                let mut hit = mass.contact(mass.center + local);
                if hit.distance > 0. {
                    continue;
                }
                let q = reference(local, local.length() - hit.distance);
                let mut gap = hit.distance;
                for plane in &b.planes {
                    let d = plane.truncate().dot(q) - plane.w;
                    if d > 0. {
                        gap = d;
                        break;
                    }
                    if d * 3. > gap {
                        gap = d * 3.;
                        hit.normal = plane.truncate();
                    }
                }
                if gap > 0. {
                    continue;
                }
                hit.distance = gap;
                hit.normal = b.rotation * hit.normal;
                hit.position = p - gap * hit.normal;
                hit.velocity = b.velocity + b.spin.cross(r);
                return Some((hit, Some(i)));
            }
        }
        None
    }
    pub fn split(&mut self, mass: &Droplet, drive: Drive) {
        self.mesh(mass, drive);
        let source = drive.position;
        let total = self.pieces.iter().map(|b| b.volume).sum::<f32>();
        let mut drift = Vec3::ZERO;
        for b in &mut self.pieces {
            b.pivot /= b.volume;
            b.volume *= mass.volume / total;
            b.center = mass.center + b.pivot;
            b.rotation = Quat::IDENTITY;
            let delta = b.center - source;
            // A radial expansion field separates the inner blocks from the
            // exterior ones. Add the pressure impulse on newly exposed faces.
            let impulse = b.pressure / b.volume;
            b.velocity = delta * 0.32 + impulse.clamp_length_max(0.65);
            drift += b.volume * b.velocity;
            // Isotropic box approximation: average the three principal moments
            // of inertia. Torque about the COM, not the reference origin.
            b.inertia = b.volume * (b.max - b.min).length_squared() / 18.;
            b.spin = ((b.torque - b.pivot.cross(b.pressure)) / b.inertia).clamp_length_max(0.34);
        }
        drift /= mass.volume;
        let energy = self
            .pieces
            .iter()
            .map(|b| {
                b.volume * (b.velocity - drift).length_squared()
                    + b.inertia * b.spin.length_squared()
            })
            .sum::<f32>();
        // Allocate 62.5% to translation + rotation. Leave the rest for
        // fracture work, internal waves, escaping liquid and fine ejecta.
        let scale = (1.25 * self.specific * mass.volume / energy.max(1e-6)).sqrt();
        for b in &mut self.pieces {
            b.velocity = mass.velocity + scale * (b.velocity - drift);
            b.spin *= scale;
        }
        self.bounds.truncate(self.pieces.len().div_ceil(4));
        self.glow = 1.;
    }
}
impl Asteroid {
    pub fn propagate(&mut self, dt: f32) {
        let f = &mut self.fracture;
        f.glow *= (-3.8 * dt).exp();
        let mut completed = [None; RACK];
        let mut end = 0;
        f.drives.retain_mut(|d| {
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
            const RELEASE_J: f32 = 1.8e6;
            let r = d.position.distance(self.mass.center);
            let coupling = (1. - (r / 3.55).powi(2)).max(0.).powi(2);
            if r < 2.25 {
                f.core_hits += 1;
            }
            if !f.broken() {
                f.specific += RELEASE_J * coupling / (1000. * self.mass.volume);
                if f.broken() {
                    // Exchange actual volume with the parcel solver. The core
                    // expands faster than the shell and jets through its gaps.
                    let count = if self.shots.len() < CAPACITY {
                        self.liquid.ball(
                            self.mass.center,
                            0.55,
                            self.mass.velocity,
                            SPRAY | self.barrage.ejected as u64,
                        )
                    } else {
                        0
                    };
                    if count > 0 {
                        let start = self.liquid.parcels.len() - count;
                        let dir = d.velocity.normalize_or_zero();
                        let speed = f.specific.sqrt() * 2.3;
                        for p in &mut self.liquid.parcels[start..] {
                            let delta = p.position - self.mass.center;
                            p.velocity += speed
                                * (delta * 2.
                                    + dir * (2.5 * delta.dot(dir))
                                    + dir.cross(delta) * 0.74);
                        }
                        self.mass
                            .eject(count as f32 * SPACING.powi(3), self.mass.velocity);
                        self.shots.push(Shot {
                            id: SPRAY | self.barrage.ejected as u64,
                            splash: None,
                            remaining: count,
                            hit: true,
                            age: 0.,
                        });
                        self.barrage.ejected += count;
                    }
                    f.split(&self.mass, d);
                }
            }
            self.barrage.flashes[self.barrage.hits % LIGHTS] = d.position.extend(1.);
            self.barrage.hits += 1;
            for (id, count, speed) in [(0, 150, 7.), (2, 42, 5.), (3, 260, 17.), (4, 540, 10.)] {
                let e = &mut self.fx.emitters[id];
                e.burst(
                    Source {
                        origin: d.position,
                        velocity: self.mass.velocity,
                        spread: Vec3::splat(speed),
                        ..e.source
                    },
                    count,
                    &(),
                );
            }
        }
        if f.broken() {
            f.age += dt;
            self.mass.center += self.mass.velocity * dt;
            for (i, b) in f.pieces.iter_mut().enumerate() {
                b.center += b.velocity * dt;
                b.rotation = (Quat::from_scaled_axis(b.spin * dt) * b.rotation).normalize();
                let local = Aabb::from_min_max(b.min, b.max);
                let axes = Mat3::from_quat(b.rotation);
                let half = axes.x_axis.abs() * local.half.x
                    + axes.y_axis.abs() * local.half.y
                    + axes.z_axis.abs() * local.half.z;
                f.bounds[i / 4].set(
                    i % 4,
                    Aabb {
                        center: b.center + b.rotation * (local.center - b.pivot),
                        half,
                    },
                );
            }
        }
    }
}
