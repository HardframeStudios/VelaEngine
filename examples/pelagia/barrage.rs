//! Ballistic impacts in the drifting frame. A detonation is a short pressure
//! impulse in the liquid, not a blast wave travelling through empty space.
use super::asteroid::{Asteroid, CAPACITY, PARCELS, SPACING, Shot};
use std::f32::consts::TAU;
use vela::{
    fluid::liquid::Parcel, gpu::effects::Sprites, particles::Source, prelude::*,
    water::droplet::SurfaceContact,
};

pub const SALVO: usize = 7;
pub const RACK: usize = 4 * SALVO;
pub const LIGHTS: usize = 4;
pub const ROCKS: usize = 960;
pub const SPRAY: u64 = 1 << 63;

pub struct Missile {
    pub nose: Vec3,
    pub velocity: Vec3,
    pub age: f32,
}
pub struct Barrage {
    pub flight: Vec<Missile>,
    pub flashes: [Vec4; LIGHTS],
    pub hits: usize,
    pub misses: usize,
    pub ejected: usize,
    pub peak: usize,
}
impl Barrage {
    pub fn new() -> Self {
        Self {
            flight: Vec::with_capacity(RACK),
            flashes: [Vec4::ZERO; LIGHTS],
            hits: 0,
            misses: 0,
            ejected: 0,
            peak: 0,
        }
    }
    pub fn glow(&self, sprites: &mut Sprites) {
        for m in self.flight.iter().filter(|m| m.age >= 0.) {
            let dir = m.velocity.normalize();
            for i in 0..24 {
                let t = i as f32 / 24.;
                let tail = m.nose - dir * (1.08 + t * 3.4);
                sprites.instances.push([
                    tail.extend(0.18 + t * 0.42).to_array(),
                    m.velocity.extend(0.016).to_array(),
                    [
                        2.5,
                        0.38 + 1.45 * (-18. * t).exp(),
                        0.08 + 1.95 * (-27. * t).exp(),
                        (1. - t).powi(3),
                    ],
                ]);
            }
        }
        for f in self.flashes.iter().filter(|f| f.w > 0.001) {
            sprites.instances.push([
                f.truncate().extend(2.9 - f.w).to_array(),
                [0.; 4],
                [6.5, 2.3, 0.72, f.w],
            ]);
        }
    }
}
impl Asteroid {
    pub fn salvo(&mut self, eye: Vec3, ray: Vec3, right: Vec3, up: Vec3) {
        if self.barrage.flight.len() + self.fracture.drives.len() + SALVO > RACK {
            return;
        }
        let Some(ray) = ray.try_normalize() else {
            return;
        };
        let focus = eye + ray * (eye.distance(self.mass.center));
        for i in 0..SALVO {
            let side = if i % 2 == 0 { 1. } else { -1. };
            let (s, c) = (i as f32 * 2.4).sin_cos();
            let nose = eye + up.cross(right) * 4. + right * side * 3.2 + up * (1.3 * c - 0.4);
            let aim = focus + (right * c + up * s) * (0.72 * (i as f32).sqrt());
            self.barrage.flight.push(Missile {
                nose,
                velocity: (aim - nose).normalize_or_zero() * 29. + self.mass.velocity,
                age: -0.135 * i as f32,
            });
        }
    }
    pub fn advance_salvo(&mut self, dt: f32) {
        for f in &mut self.barrage.flashes {
            f.w *= (-14. * dt).exp();
        }
        let mut impacts = [None; RACK];
        let mut count = 0;
        let mass = &self.mass;
        self.barrage.flight.retain_mut(|m| {
            m.age += dt;
            if m.age <= 0. {
                return true;
            }
            let delta = m.velocity * dt.min(m.age);
            // Sample more finely than a surface cell, then bisect the first crossing.
            let steps = (delta.length() / 0.045).ceil().max(1.) as usize;
            let step = delta / steps as f32;
            for _ in 0..steps {
                let mut from = m.nose;
                m.nose += step;
                if self.fracture.inside(mass, m.nose).is_some() {
                    for _ in 0..6 {
                        let mid = (from + m.nose) * 0.5;
                        if self.fracture.inside(mass, mid).is_none() {
                            from = mid;
                        } else {
                            m.nose = mid;
                        }
                    }
                    impacts[count] = self.fracture.inside(mass, m.nose).map(|h| (h, m.velocity));
                    count += 1;
                    return false;
                }
            }
            if m.age > 1.9 {
                self.barrage.misses += 1;
                return false;
            }
            true
        });
        for ((hit, owner), velocity) in impacts.into_iter().flatten() {
            let pos = hit.position + hit.normal * 0.24;
            if let Some(i) = owner {
                let piece = &mut self.fracture.pieces[i];
                let radial = (piece.center - hit.position).normalize_or_zero();
                // Transfer less impulse to a small spall than a large block.
                let impulse =
                    radial * (4. * piece.volume.sqrt()) + (velocity - piece.velocity) * 0.006;
                piece.velocity += impulse / piece.volume;
                piece.spin += (hit.position - piece.center).cross(impulse) / piece.inertia;
                self.barrage.flashes[self.barrage.hits % LIGHTS] = pos.extend(1.);
                self.barrage.hits += 1;
            } else {
                self.fracture.penetrate(hit, velocity, &self.mass);
                // Treat the casing as a small absorbed projectile (water-equivalent
                // mass in m³); the pressure pulse has its own stored energy.
                self.mass.absorb(hit.index, 0.006, velocity);
                for (p, n) in self.mass.points.iter().zip(&mut self.mass.nodes) {
                    let q = (*p + self.mass.center).distance_squared(hit.position) / 0.46;
                    if q < 9. {
                        n.speed += 11. * (q - 1.) * (-q).exp();
                    }
                }
                self.crown(hit, 7, 6.8, Vec3::ZERO);
            }
            for (id, count, speed, width) in [
                (0, 96, 6., 7.),
                (2, 38, 4., 5.),
                (3, if self.fracture.broken() { 320 } else { 48 }, 7., 16.),
                (4, 520, 4., 8.),
            ] {
                let e = &mut self.fx.emitters[id];
                e.burst(
                    Source {
                        origin: pos,
                        velocity: self.mass.velocity + hit.normal * speed,
                        spread: Vec3::splat(width),
                        ..e.source
                    },
                    count,
                    &(),
                );
            }
        }
        // Ballistic solid tracers lose normal speed and transfer a small wave
        // impulse on re-entry. Ambient wake particles are not impact debris.
        for i in [0, 2] {
            self.fx.emitters[i].pool.live.retain_mut(|p| {
                if p.lifetime > 10. {
                    return true;
                }
                let Some((h, owner)) = self.fracture.inside(&self.mass, p.position) else {
                    return true;
                };
                let approach = (p.velocity - h.velocity).dot(h.normal);
                if approach < 0. && owner.is_none() {
                    self.mass.nodes[h.index].speed += 0.04 * approach;
                }
                if approach > -1.5 {
                    return false;
                }
                p.position = h.position + h.normal * 0.065;
                p.velocity -= h.normal * (1.31 * approach);
                true
            });
        }
    }
    /// Seed a thin expanding sheet, with a corrugated lip that stretches into
    /// ligaments. Its volume and momentum are withdrawn only after it fits.
    pub fn crown(&mut self, hit: SurfaceContact, rows: usize, speed: f32, drift: Vec3) {
        if rows < 2 {
            return;
        }
        let n = hit.normal;
        let (x, y) = n.any_orthonormal_pair();
        let parcels = &mut self.liquid.parcels;
        let start = parcels.len();
        if self.shots.len() >= CAPACITY || start + rows * 52 > PARCELS {
            return;
        }
        let tag = SPRAY | self.barrage.ejected as u64;
        let phase = self.barrage.ejected as f32 * 0.718;
        let mut sum = Vec3::ZERO;
        for row in 0..rows {
            let t = row as f32 / (rows - 1) as f32;
            let radius = (1.95 + row as f32) * SPACING;
            let count = (TAU * radius / SPACING).round() as usize;
            for i in 0..count {
                let a = TAU * (i as f32 + 0.5 * (row % 2) as f32) / count as f32;
                let (s, c) = a.sin_cos();
                let dir = x * c + y * s;
                let lobe = (5. * a + phase + (3. * a).cos()).sin();
                let tip = (0.5 + 0.5 * lobe).powi(3);
                let origin = hit.position + dir * radius + n * (0.18 + t * (0.22 + 0.12 * lobe));
                let h = self.mass.contact(origin);
                let position = origin
                    + (origin - self.mass.center).normalize_or_zero() * (0.12 - h.distance).max(0.);
                // Adjacent streamlines share most of their momentum. A small
                // positive velocity gradient stretches each tongue rather
                // than scattering the entire lip into individual particles.
                let sector = TAU / 8.;
                let azimuth = ((a + phase) / sector).round() * sector - phase;
                let (sn, cs) = azimuth.sin_cos();
                let flow = dir.lerp(x * cs + y * sn, 0.88);
                let crest = (3. * azimuth + phase).sin();
                let velocity = self.mass.velocity
                    + drift
                    + speed
                        * (flow * (0.61 + 0.21 * crest + 0.15 * t + 0.33 * tip * t * t * t)
                            + n * (0.51 + 0.16 * (5. * azimuth).cos() - 0.06 * t + 0.06 * tip));
                sum += velocity;
                parcels.push(Parcel {
                    position,
                    velocity,
                    tag,
                });
            }
        }
        let remaining = parcels.len() - start;
        if !self
            .mass
            .eject(remaining as f32 * SPACING.powi(3), sum / remaining as f32)
        {
            parcels.truncate(start);
            return;
        }
        self.barrage.ejected += remaining;
        self.shots.push(Shot {
            id: tag,
            splash: None,
            remaining,
            hit: true,
            age: 0.,
        });
    }
}
