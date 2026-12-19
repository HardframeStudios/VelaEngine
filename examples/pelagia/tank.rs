use super::asteroid::{Asteroid, DRIFT};
use anyhow::{Context, Result};
use std::{f32::consts::TAU, time::Instant};
use vela::{
    aetherloom::{Aetherloom, Collision, Contact, Emitter, Fields, Module, Route, Trigger},
    fluid::Fluid,
    particles::{Shape, Source, Style},
    prelude::*,
    water::{Ripples, Water},
};

pub const N: usize = 257;
pub const FLOW: usize = 96;
pub const SIDE: f32 = 12.;
pub const ORIGIN: Vec2 = Vec2::splat(-SIDE * 0.5);
pub const DX: f32 = SIDE / (N - 1) as f32;
pub const MODES: [&str; 4] = ["LAKE", "OCEAN", "RIVER", "DRIFT"];

pub struct Tank {
    pub body: Asteroid,
    pub water: Water,
    pub flow: Fluid,
    pub ripples: Ripples,
    pub fx: Aetherloom,
    pub mode: usize,
    pub time: f32,
    pub ticks: usize,
    pub impacts: usize,
    pub sim_ms: f64,
    pub wave_ms: f64,
    pub paused: bool,
    pub jets: bool,
}
struct Coupling<'a> {
    water: &'a Water,
    ripples: &'a Ripples,
    flow: &'a Fluid,
    time: f32,
}
impl Fields for Coupling<'_> {
    fn ceiling(&self) -> f32 {
        self.water.crest() + self.ripples.max_elevation().max(0.) + 1e-5
    }
    fn surface(&self, xz: Vec2) -> Option<Contact> {
        if (xz - ORIGIN).min_element() < 0. || (xz - ORIGIN).max_element() > SIDE {
            return None;
        }
        let mut s = self.water.sample(xz, self.time);
        self.ripples.overlay(&mut s);
        Some(Contact {
            height: s.position.y,
            normal: s.normal,
            velocity: s.velocity,
        })
    }
    fn velocity(&self, p: Vec3) -> Vec3 {
        let v = self.flow.velocity(Vec2::new(p.x, p.z) - ORIGIN) + self.water.current;
        Vec3::new(v.x, 0., v.y)
    }
}
impl Tank {
    pub fn new(mode: usize) -> Result<Self> {
        let mut ripples = Ripples::new(N, N, DX, 0.63).context("wave grid")?;
        ripples.origin = ORIGIN;
        ripples.damping = 1.38;
        let mut flow = Fluid::new(FLOW, FLOW, SIDE / FLOW as f32).context("flow grid")?;
        flow.iterations = 10;
        flow.fading = 0.82;
        let mut fx = Aetherloom::new(4, 4096);
        let mut mist = Emitter::new(
            18000,
            194,
            Source {
                origin: Vec3::Y * 0.025,
                shape: Shape::Ring {
                    inner: 0.01,
                    outer: 0.11,
                },
                radial_speed: 0.94,
                velocity: Vec3::Y * 1.38,
                spread: Vec3::new(0.52, 1.19, 0.52),
                lifetime: [0.24, 0.68],
            },
        )
        .with(Module::Follow { response: 1.6 });
        mist.acceleration = Vec3::NEG_Y * 9.81;
        mist.style = Style {
            start: Vec4::new(0.42, 0.95, 1.3, 0.69),
            end: Vec4::new(0.07, 0.45, 0.9, 0.),
            radius: [0.077, 0.023],
            shutter: 0.022,
        };
        let to = fx.add(mist);
        for (i, tint) in [
            Vec3::new(1.3, 0.45, 0.075),
            Vec3::new(0.09, 0.82, 1.3),
            Vec3::new(0.64, 0.31, 1.35),
        ]
        .into_iter()
        .enumerate()
        {
            let mut e = Emitter::new(
                7000,
                38 + i as u32,
                Source {
                    shape: Shape::Sphere { radius: 0.052 },
                    spread: Vec3::new(0.19, 0.37, 0.19),
                    lifetime: [2.1, 2.4],
                    ..Default::default()
                },
            )
            .with(Module::Vortex {
                center: Vec3::ZERO,
                axis: Vec3::Y,
                strength: 1.8,
                core: 0.83,
            });
            e.rate = 1850.;
            e.acceleration = Vec3::NEG_Y * 9.81;
            e.collision = Collision::Kill;
            e.style = Style {
                start: tint.extend(0.43),
                end: tint.extend(1.),
                radius: [0.089, 0.049],
                shutter: 0.018,
            };
            let from = fx.add(e);
            fx.connect(Route {
                from,
                to,
                trigger: Trigger::Impact,
                count: 3,
                inherit_velocity: 0.,
            });
        }
        let mut tank = Self {
            body: Asteroid::new()?,
            water: Water::lake(),
            flow,
            ripples,
            fx,
            mode,
            time: 0.,
            ticks: 0,
            impacts: 0,
            sim_ms: 0.,
            wave_ms: 0.,
            paused: false,
            jets: true,
        };
        tank.select(mode);
        // Start with developed wakes rather than an empty grid.
        if mode != DRIFT {
            for _ in 0..155 {
                tank.step(1. / 60.);
            }
        }
        tank.ticks = 0;
        Ok(tank)
    }
    pub fn select(&mut self, mode: usize) {
        self.mode = mode;
        self.water = match mode {
            1 => {
                let mut ocean = Water::ocean();
                ocean.depth = 2.;
                for w in &mut ocean.waves {
                    w.omega = (9.81 * w.k * (w.k * ocean.depth).tanh()).sqrt();
                }
                ocean
            }
            2 => Water::river(Vec2::new(1.7, 0.28)),
            _ => Water::lake(),
        };
    }
    pub fn disturb(&mut self, p: Vec2) {
        if self.ripples.splash(p, 0.62, 5.8) {
            self.flow.inject(p - ORIGIN, 0.79, Vec2::new(2.7, 0.5), 2.4);
            let e = &mut self.fx.emitters[0];
            let origin = Vec3::new(p.x, 0.16, p.y);
            e.burst(
                Source {
                    origin,
                    radial_speed: 2.45,
                    velocity: Vec3::Y * 3.6,
                    ..e.source
                },
                480,
                &(),
            );
        }
    }
    pub fn system(world: &mut World) {
        if let Some(tank) = world.resources.get_mut::<Self>()
            && !tank.paused
        {
            tank.step(world.time.delta_seconds());
        }
    }
    pub fn step(&mut self, dt: f32) {
        let start = Instant::now();
        self.time += dt;
        self.ticks += 1;
        if self.mode == DRIFT {
            self.body.step(dt);
            let start_wave = Instant::now();
            self.body.mass.step(dt);
            self.wave_ms = start_wave.elapsed().as_secs_f64() * 1000.;
            self.sim_ms = start.elapsed().as_secs_f64() * 1000.;
            return;
        }
        let t = self.time;
        for (i, jet) in self.fx.emitters[1..].iter_mut().enumerate() {
            let angle = 1.73 * t + i as f32 * TAU / 3.;
            let (s, c) = angle.sin_cos();
            let dir = Vec3::new(c, 0., s);
            let height = 8.25 + 0.94 * (1.94 * t + i as f32 * 1.7).sin();
            let origin = dir * 0.95;
            jet.source.origin = origin + Vec3::Y * 0.08;
            jet.source.velocity = dir * 1.81 + Vec3::Y * height + Vec3::new(-s, 0., c) * 1.19;
            jet.rate = if self.jets { 1850. } else { 0. };
            if self.jets {
                let p = Vec2::new(origin.x, origin.z);
                self.flow
                    .inject(p - ORIGIN, 0.72, Vec2::new(-s, c) * 0.57, 0.28);
                self.ripples.splash(p, 0.38, 0.77);
            }
        }
        self.flow.step(dt);
        self.fx.step(
            dt,
            &Coupling {
                water: &self.water,
                ripples: &self.ripples,
                flow: &self.flow,
                time: t,
            },
        );
        self.impacts = 0;
        for hit in &self.fx.events {
            if hit.trigger != Trigger::Impact {
                continue;
            }
            self.impacts += 1;
            let p = hit.particle.position;
            let v = hit.particle.velocity;
            let xz = Vec2::new(p.x, p.z);
            self.ripples.splash(xz, 0.22, v.y * 0.022);
            self.flow
                .inject(xz - ORIGIN, 0.32, Vec2::new(v.x, v.z) * 0.019, 0.074);
        }
        let waves = Instant::now();
        self.ripples.step(dt);
        self.wave_ms = waves.elapsed().as_secs_f64() * 1000.;
        self.sim_ms = start.elapsed().as_secs_f64() * 1000.;
    }
    pub fn live(&self) -> usize {
        if self.mode == DRIFT {
            self.body
                .fx
                .emitters
                .iter()
                .map(|e| e.pool.live.len())
                .sum::<usize>()
                + self.body.liquid.parcels.len()
        } else {
            self.fx.emitters.iter().map(|e| e.pool.live.len()).sum()
        }
    }
}
