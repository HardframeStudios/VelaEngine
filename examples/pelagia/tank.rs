use super::asteroid::Asteroid;
use anyhow::Result;
use std::time::Instant;
use vela::prelude::*;

pub struct Tank {
    pub body: Asteroid,
    pub time: f32,
    pub ticks: usize,
    pub sim_ms: f64,
    pub wave_ms: f64,
    pub paused: bool,
}
impl Tank {
    pub fn new() -> Result<Self> {
        Ok(Self {
            body: Asteroid::new()?,
            time: 0.,
            ticks: 0,
            sim_ms: 0.,
            wave_ms: 0.,
            paused: false,
        })
    }
    pub fn system(world: &mut World) {
        if let Some(tank) = world.resources.get_mut::<Self>()
            && !tank.paused
        {
            let dt = world.time.delta_seconds();
            let start = Instant::now();
            tank.time += dt;
            tank.ticks += 1;
            tank.body.step(dt);
            let wave = Instant::now();
            if !tank.body.cavity.open() {
                tank.body.mass.step(dt);
            }
            tank.wave_ms = wave.elapsed().as_secs_f64() * 1000.;
            tank.sim_ms = start.elapsed().as_secs_f64() * 1000.;
        }
    }
    pub fn live(&self) -> usize {
        self.body
            .fx
            .emitters
            .iter()
            .map(|e| e.pool.live.len())
            .sum::<usize>()
            + self.body.cavity.water.parcels.len()
            + self.body.liquid.parcels.len()
    }
}
