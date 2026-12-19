//! In the co-moving frame of a drifting body. Material leaving the surface
//! becomes free ice. Liquid parcels feel gravity and exchange momentum on contact.
use anyhow::{Context, Result};
use vela::{
    aetherloom::{Aetherloom, Emitter, Module},
    fluid::Liquid,
    particles::{Shape, Source, Style},
    prelude::*,
    water::Droplet,
};

pub const DRIFT: usize = 3;
pub const CAPACITY: usize = 24;
pub const PARCELS: usize = 4096;
pub const ICE: usize = 2400;
pub const SPACING: f32 = 0.14;

pub struct Shot {
    pub id: u64,
    pub remaining: usize,
    pub hit: bool,
    pub age: f32,
}
pub struct Asteroid {
    pub mass: Droplet,
    pub liquid: Liquid,
    pub fx: Aetherloom,
    pub shots: Vec<Shot>,
    pub launched: u64,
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
        let mut fx = Aetherloom::new(2, ICE);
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
        Ok(Self {
            mass,
            liquid,
            fx,
            shots: Vec::with_capacity(CAPACITY),
            launched: 0,
            hits: 0,
            misses: 0,
            absorbed: 0,
            phase: 0.,
        })
    }
    pub fn launch(&mut self, eye: Vec3, ray: Vec3, offset: Vec3) {
        if self.shots.len() >= CAPACITY || self.liquid.parcels.len() + 128 > PARCELS {
            return;
        }
        let Some(direction) = ray.try_normalize() else {
            return;
        };
        // Start at the lower edge of the camera and aim at the cursor on the
        // focal plane. The aim ray is not a hit test. Never snap onto the target.
        let center = eye + direction * 4.8 + offset;
        let focus = eye + direction * (eye.distance(self.mass.center) - 3.);
        let velocity = (focus - center).normalize_or_zero() * 25.;
        let id = self.launched;
        let remaining = self.liquid.ball(center, 0.394, velocity, id);
        if remaining > 0 {
            let start = self.liquid.parcels.len() - remaining;
            for p in &mut self.liquid.parcels[start..] {
                let r = p.position - center;
                p.velocity +=
                    Vec3::new(0.86, 1.1, 0.42).cross(r) + r * Vec3::new(0.44, -0.19, -0.25);
            }
            self.shots.push(Shot {
                id,
                remaining,
                hit: false,
                age: 0.,
            });
            self.launched += 1;
        }
    }
    pub fn step(&mut self, dt: f32) {
        self.fx.step(dt, &());
        for shot in &mut self.shots {
            shot.age += dt;
        }
        let mass = &mut self.mass;
        // Rotating tidal field excites the quadrupole mode even between shots.
        self.phase += dt * 0.64;
        let (s, c) = self.phase.sin_cos();
        let tide = Vec3::new(c, s, 0.);
        for node in &mut mass.nodes {
            node.speed += dt * 0.25 * (3. * node.axis.dot(tide).powi(2) - 1.);
        }
        let volume = SPACING.powi(3);
        let substeps = (dt * 25. / SPACING).ceil().max(1.) as usize;
        for _ in 0..substeps {
            if self.liquid.parcels.is_empty() {
                break;
            }
            self.liquid.step(dt / substeps as f32, |p| {
                let d = mass.center - p;
                d * (38. / (d.length_squared() + 0.3).powf(1.5))
            });
            self.liquid.parcels.retain_mut(|p| {
                let Some(shot) = self.shots.iter_mut().find(|s| s.id == p.tag) else {
                    return false;
                };
                let v = p.position - mass.center;
                if shot.age > 3. || (v.length_squared() > 18. * 18. && v.dot(p.velocity) > 0.) {
                    shot.remaining -= 1;
                    return false;
                }
                if v.length_squared() > 8.5 * 8.5 * mass.scale * mass.scale {
                    return true;
                }
                let index = mass.nearest(p.position);
                let n = mass.normals[index];
                let distance = (v - mass.points[index]).dot(n);
                if distance > 0. {
                    return true;
                }
                if !shot.hit {
                    self.hits += 1;
                    shot.hit = true;
                    let e = &mut self.fx.emitters[0];
                    e.burst(
                        Source {
                            origin: p.position,
                            velocity: n * 3.7,
                            ..e.source
                        },
                        148,
                        &(),
                    );
                }
                let speed = (p.velocity - mass.velocity).dot(n);
                // Glancing parcels skim across the surface. The impulse on
                // the body is equal and opposite; normal arrivals coalesce.
                if speed < -1. && speed.abs() < 0.68 * p.velocity.length() {
                    let impulse = n * (-1.27 * speed);
                    p.velocity += impulse;
                    p.position += n * (0.025 - distance);
                    mass.velocity -= impulse * (volume / mass.volume);
                    return true;
                }
                mass.absorb(index, volume, p.velocity);
                self.absorbed += 1;
                shot.remaining -= 1;
                false
            });
        }
        self.shots.retain(|s| {
            if s.remaining == 0 && !s.hit {
                self.misses += 1;
            }
            s.remaining != 0
        });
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
