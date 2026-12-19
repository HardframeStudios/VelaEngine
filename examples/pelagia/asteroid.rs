//! In the co-moving frame of a drifting body. Material leaving the surface
//! becomes free ice. Liquid parcels feel gravity and exchange momentum on contact.
use super::barrage::{Barrage, ROCKS, SPRAY};
use anyhow::{Context, Result};
use std::collections::VecDeque;
use vela::{
    aetherloom::{Aetherloom, Emitter, Module},
    fluid::Liquid,
    particles::{Shape, Source, Style},
    prelude::*,
    water::{Droplet, droplet::SurfaceContact},
};

use super::fracture::Fracture;
pub const CAPACITY: usize = 24;
pub const PARCELS: usize = 4096;
pub const ICE: usize = 2400;
pub const SPACING: f32 = 0.14;

pub struct Splash {
    pub surface: SurfaceContact,
    pub count: usize,
    pub normal_energy: f32,
    pub tangent: Vec3,
    pub start: f32,
}
pub struct Shot {
    pub splash: Option<Splash>,
    pub id: u64,
    pub remaining: usize,
    pub hit: bool,
    pub age: f32,
}
pub struct Launch {
    pub center: Vec3,
    pub velocity: Vec3,
    pub offset: Vec3,
}
pub struct Asteroid {
    pub fracture: Fracture,
    pub barrage: Barrage,
    pub mass: Droplet,
    pub liquid: Liquid,
    pub fx: Aetherloom,
    pub shots: Vec<Shot>,
    pub pending: VecDeque<Launch>,
    pub cooldown: f32,
    pub launched: u64,
    pub injected: usize,
    pub retired: usize,
    pub hits: usize,
    pub misses: usize,
    pub absorbed: usize,
    pub phase: f32,
}
impl Asteroid {
    pub fn new() -> Result<Self> {
        let mass = Droplet::new(64, |d| {
            let q = Quat::from_rotation_z(-0.26) * d;
            let length = (q / Vec3::new(6.15, 3.58, 4.26)).length().recip();
            let point = d * length;
            let a = noise(point * 0.47);
            let b = noise(point * 1.07 + Vec3::splat(a * 0.63));
            let c = noise(point * 2.64);
            let edge = noise(point * 5.2);
            length * (1. - q.x * 0.082)
                + a * 0.73
                + b * 0.43
                + c * 0.187
                + edge * 0.092
                + 0.23 * (d.x * 5. + d.y * 2.1).sin()
        })
        .context("free surface")?;
        let liquid = Liquid::new(PARCELS, SPACING).context("liquid capacity")?;
        let mut fx = Aetherloom::new(5, ICE);
        let mut ice = Emitter::new(
            ICE,
            6723,
            Source {
                shape: Shape::Sphere { radius: 0.062 },
                spread: Vec3::splat(2.67),
                radial_speed: 3.23,
                lifetime: [0.9, 3.6],
                ..Default::default()
            },
        );
        ice.pool.burst(
            Source {
                shape: Shape::Sphere { radius: 1. },
                spread: Vec3::splat(0.17),
                velocity: Vec3::X * 0.59,
                lifetime: [3600.; 2],
                ..Default::default()
            },
            670,
        );
        for p in &mut ice.pool.live {
            let seed = (p.id * 137 % 571) as f32 / 571.;
            let distance = 1.02 + 0.5 * seed;
            p.position *= Vec3::new(6.9, 3.96, 4.48) * distance;
            p.position.x += 8. * seed.powi(2);
            p.position.y += 0.13 * p.position.x;
        }
        let mut snow = Emitter::new(
            13000,
            441,
            Source {
                shape: Shape::Box {
                    half_extent: Vec3::new(13., 6., 6.),
                },
                velocity: Vec3::X * 0.97,
                spread: Vec3::splat(0.19),
                lifetime: [3600.; 2],
                ..Default::default()
            },
        );
        snow.pool.burst(snow.source, 13000);
        snow.style = Style {
            start: Vec4::new(0.51, 0.78, 1., 0.067),
            end: Vec4::new(0.9, 0.98, 1., 0.15),
            radius: [0.031, 0.035],
            shutter: 0.023,
        };
        let drift = Module::Custom(|rows, dt, _| {
            for p in rows {
                if p.lifetime < 10. {
                    continue;
                }
                // Recycle the ice wake in the observation volume.
                if p.position.x > 16. {
                    p.position.x -= 26.;
                }
                p.age = 0.;
                let a = (p.position.x * 0.35 + p.id as f32).sin();
                p.velocity.y += (-p.position.y * 0.008 + a * 0.05) * dt;
                p.velocity.z += (-p.position.z * 0.009 - a * 0.05) * dt;
            }
        });
        fx.add(ice.with(drift));
        fx.add(snow.with(drift));
        fx.add(Emitter::new(
            ROCKS,
            913,
            Source {
                shape: Shape::Sphere { radius: 0.14 },
                lifetime: [1.9, 4.],
                ..Default::default()
            },
        ));
        for (seed, lifetime, start, end, radius, shutter) in [
            (
                247,
                [0.09, 0.51],
                Vec4::new(4.2, 2.2, 0.8, 1.),
                Vec4::new(1., 0.11, 0.02, 0.),
                [0.098, 0.024],
                0.028,
            ),
            (
                641,
                [0.27, 1.8],
                Vec4::new(0.72, 0.91, 1., 0.72),
                Vec4::new(0.29, 0.59, 0.93, 0.),
                [0.057, 0.022],
                0.012,
            ),
        ] {
            let mut e = Emitter::new(
                10000,
                seed,
                Source {
                    shape: Shape::Sphere { radius: 0.18 },
                    lifetime,
                    ..Default::default()
                },
            );
            e.style = Style {
                start,
                end,
                radius,
                shutter,
            };
            fx.add(e);
        }
        Ok(Self {
            fracture: Fracture::new(),
            barrage: Barrage::new(),
            mass,
            liquid,
            fx,
            shots: Vec::with_capacity(CAPACITY),
            pending: VecDeque::with_capacity(CAPACITY),
            cooldown: 0.,
            launched: 0,
            injected: 0,
            retired: 0,
            hits: 0,
            misses: 0,
            absorbed: 0,
            phase: 0.,
        })
    }
    pub fn launch(&mut self, eye: Vec3, ray: Vec3, offset: Vec3) {
        if self.shots.len() + self.pending.len() >= CAPACITY {
            return;
        }
        let Some(direction) = ray.try_normalize() else {
            return;
        };
        // Start at the lower edge of the camera and aim at the cursor on the
        // focal plane. The aim ray is not a hit test. Never snap onto the target.
        let center = eye + direction * 4.8 + offset;
        let focus = eye + direction * (eye.distance(self.mass.center));
        let velocity = (focus - center).normalize_or_zero() * 25.;
        self.pending.push_back(Launch {
            center,
            velocity,
            offset,
        });
    }
    pub fn discharge(&mut self, dt: f32) {
        // A second incompressible slug cannot occupy the first one's volume.
        // Allow the 1.6 m slug plus one kernel diameter to clear the nozzle.
        self.cooldown = (self.cooldown - dt).max(0.);
        if self.cooldown > 0.
            || self.shots.len() >= CAPACITY
            || self.liquid.parcels.len() + 180 > PARCELS
        {
            return;
        }
        let Some(Launch {
            center,
            velocity,
            offset,
        }) = self.pending.pop_front()
        else {
            return;
        };
        self.cooldown = 0.08;
        let id = self.launched;
        let remaining = self.liquid.ball(center, 0.46, velocity, id);
        if remaining > 0 {
            let start = self.liquid.parcels.len() - remaining;
            // Tip the slug across the line of sight so the rotating neck is
            // visible even when firing straight at the centre of the body.
            let axis = (velocity.normalize_or_zero() - 0.94 * offset.normalize_or_zero())
                .normalize_or_zero();
            let (x, y) = axis.any_orthonormal_pair();
            // A stretched, curling slug exiting the nozzle. Shear each slice;
            // the axial stretch cancels the cross-section compression.
            for p in &mut self.liquid.parcels[start..] {
                let r = p.position - center;
                let z = r.z / 0.46;
                let slice = x * r.x + y * r.y;
                let bend = x * (0.24 * z * z) + y * (0.085 * (4. * z).sin());
                p.position = center + axis * (1.69 * r.z) + slice / 1.3 + bend;
                p.velocity += axis.cross(slice) * 2.2
                    + bend * 1.3
                    + axis * (0.9 * z - 2.1 * z.min(0.).powi(2));
            }
            self.shots.push(Shot {
                id,
                splash: None,
                remaining,
                hit: false,
                age: 0.,
            });
            self.launched += 1;
            self.injected += remaining;
            self.barrage.peak = self.barrage.peak.max(self.liquid.parcels.len());
        }
    }
    pub fn step(&mut self, dt: f32) {
        self.discharge(dt);
        self.fx.step(dt, &());
        self.propagate(dt);
        self.advance_salvo(dt);

        for shot in &mut self.shots {
            shot.age += dt;
        }
        let mass = &mut self.mass;
        // Rotating tidal field excites the quadrupole mode even between shots.
        self.phase += dt * 0.64;
        let (s, c) = self.phase.sin_cos();
        let tide = Vec3::new(c, s, 0.);
        if !self.fracture.broken() {
            for node in &mut mass.nodes {
                node.speed += dt * 0.25 * (3. * node.axis.dot(tide).powi(2) - 1.);
            }
        }
        let volume = SPACING.powi(3);
        let max_speed = self
            .liquid
            .parcels
            .iter()
            .map(|p| p.velocity.length_squared())
            .fold(0., f32::max)
            .sqrt();
        let substeps = (dt * max_speed / (SPACING * 0.8)).ceil().clamp(1., 16.) as usize;
        // G times density (1000 kg/m³). At this scale surface forces dominate.
        let gm = 6.6743e-8 * mass.volume;
        for _ in 0..substeps {
            if self.liquid.parcels.is_empty() {
                break;
            }
            self.liquid.step(dt / substeps as f32, |p| {
                let d = mass.center - p;
                let r2 = d.length_squared().max(0.01);
                d * (gm / (r2 * r2.sqrt()))
            });
            self.liquid.parcels.retain_mut(|p| {
                let Some(shot) = self.shots.iter_mut().find(|s| s.id == p.tag) else {
                    return false;
                };
                let v = p.position - mass.center;
                // Retire outbound water in the co-moving frame. Keep slow
                // spray around for return contacts, with a bounded lifetime.
                if shot.age > 12.
                    || (v.length_squared() > 18. * 18. && v.dot(p.velocity - mass.velocity) > 0.)
                {
                    self.retired += 1;
                    shot.remaining -= 1;
                    return false;
                }
                let Some((h, owner)) = self.fracture.inside(mass, p.position) else {
                    return true;
                };
                let n = h.normal;
                if !shot.hit {
                    self.hits += 1;
                    shot.hit = true;
                }
                let relative = p.velocity - h.velocity;
                let speed = relative.dot(n);
                // Glancing parcels skim across the surface. The impulse on
                // the body is equal and opposite; normal arrivals coalesce.
                if speed < -1. && speed.abs() < 0.68 * relative.length() {
                    let impulse = n * (-1.27 * speed);
                    p.velocity += impulse;
                    p.position = h.position + n * 0.04;
                    if let Some(i) = owner {
                        let b = &mut self.fracture.pieces[i];
                        b.velocity -= impulse * (volume / b.volume);
                        b.spin -= (h.position - b.center).cross(impulse) * (volume / b.inertia);
                    } else {
                        mass.velocity -= impulse * (volume / mass.volume);
                    }
                    return true;
                }
                if let Some(i) = owner {
                    let b = &mut self.fracture.pieces[i];
                    b.spin += (h.position - b.center).cross(p.velocity - h.velocity)
                        * (volume / b.inertia);
                    b.volume += volume;
                    b.velocity += (p.velocity - b.velocity) * (volume / b.volume);
                    mass.volume += volume;
                } else {
                    // Water joins water. Only coalescing parcels feed the
                    // sheet; a skim or a secondary drop cannot excavate it.
                    if p.tag & SPRAY == 0 && speed < 0. {
                        let s = shot.splash.get_or_insert(Splash {
                            surface: h,
                            count: 0,
                            normal_energy: 0.,
                            tangent: Vec3::ZERO,
                            start: shot.age,
                        });
                        s.count += 1;
                        s.normal_energy += speed * speed;
                        s.tangent += relative - n * speed;
                    }
                    mass.absorb(h.index, volume, p.velocity);
                }
                if p.tag & SPRAY == 0 {
                    self.absorbed += 1;
                }
                shot.remaining -= 1;
                false
            });
        }
        let mut splashes: [Option<Splash>; CAPACITY] = std::array::from_fn(|_| None);
        for (slot, shot) in splashes.iter_mut().zip(&mut self.shots) {
            if shot
                .splash
                .as_ref()
                .is_some_and(|s| shot.remaining == 0 || shot.age - s.start >= 0.05)
            {
                *slot = shot.splash.take();
            }
        }
        self.shots.retain(|s| {
            if s.remaining == 0 && !s.hit {
                self.misses += 1;
            }
            s.remaining != 0
        });
        if !self.fracture.broken() {
            for s in splashes.into_iter().flatten() {
                // Ring populations are 12, 19, 25, 31 at the rest spacing.
                // Bound ejecta by arriving volume. A gentle contact only merges.
                let rows = match s.count {
                    87.. => 4,
                    56.. => 3,
                    31.. => 2,
                    _ => continue,
                };
                let normal = (s.normal_energy / s.count as f32).sqrt();
                if normal < 2. {
                    continue;
                }
                let drift = s.tangent * (0.27 / s.count as f32);
                self.crown(s.surface, rows, normal * 0.22, drift);
            }
        }
        self.barrage.peak = self.barrage.peak.max(self.liquid.parcels.len());
        if !self.liquid.parcels.is_empty() {
            self.liquid.refresh_neighbors();
        }
    }
}
fn noise(p: Vec3) -> f32 {
    let cell = p.floor();
    let f = p - cell;
    let t = f * f * (Vec3::splat(3.) - 2. * f);
    let hash = |q: Vec3| {
        let [x, y, z] = (cell + q).to_array().map(|v| v as i32);
        let h = (x as u32).wrapping_mul(1597334677)
            ^ (y as u32).wrapping_mul(3812015801)
            ^ (z as u32).wrapping_mul(2798796415);
        (h ^ (h >> 16)).wrapping_mul(2246822519) as f32 * (2. / u32::MAX as f32) - 1.
    };
    let row = |q| hash(q) * (1. - t.x) + hash(q + Vec3::X) * t.x;
    let plane = |q| row(q) * (1. - t.y) + row(q + Vec3::Y) * t.y;
    plane(Vec3::ZERO) * (1. - t.z) + plane(Vec3::Z) * t.z
}
