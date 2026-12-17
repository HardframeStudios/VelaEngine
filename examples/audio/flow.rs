//! Normal acoustic intensity sampled at one point on each moving partition.
use super::*;
use vela::audio::room::COURANT;

pub struct Flow {
    pub cell: [usize; 2],
    pub horizontal: bool,
    pub a: usize,
    pub b: usize,
    pub acceleration: f32,
    pub velocity: f32,
    pub power: f32,
    pub history: [f32; STEPS / STRIDE],
}
impl Lab {
    pub fn prepare_flow(&mut self) {
        self.flow.clear();
        for link in &self.room.panels {
            let horizontal = link.b - link.a < W;
            let stride = if horizontal { 1 } else { W };
            let middle = link.a + (maze::HALF_WALL + 1) * stride;
            let cell = [middle % W, middle / W];
            // Offset the sample on closed gates to leave the badge readable.
            let offset = if maze::tile(cell).is_ascii_digit() {
                6
            } else {
                0
            };
            if cell[usize::from(horizontal)] % maze::PITCH != maze::PITCH / 2 + offset {
                continue;
            }
            self.flow.push(Flow {
                cell,
                horizontal,
                a: link.a,
                b: link.b,
                acceleration: COURANT * link.gain_a / self.room.neighbor[link.a],
                velocity: 0.,
                power: 0.,
                history: [0.; STEPS / STRIDE],
            });
        }
    }
}
impl Flow {
    pub fn sample(&mut self, room: &Room, tick: usize, smoothing: f32) {
        // Reconstruct normalized half-step velocity from the same mass law
        // as the pressure update. Average pressure in both space and time
        // before multiplying; smooth signed power over a carrier period.
        let (a, b) = (self.a, self.b);
        let old = &room.previous;
        self.velocity += self.acceleration * (old[a] - old[b]);
        let mean = (old[a] + old[b] + room.pressure[a] + room.pressure[b]) * 0.25;
        self.power += smoothing * (self.velocity * mean - self.power);
        if tick.is_multiple_of(STRIDE) {
            self.history[tick / STRIDE] = self.power;
        }
    }
}
