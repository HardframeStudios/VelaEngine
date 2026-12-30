//! Flight is cheap: trace the centre of a volume parcel, not its constituent
//! grains. Substep emission times avoid visible rings at fixed tick rates.
use crate::{DynamicSand, Grid, Kind, Slide};
use glam::{Vec2, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Pour {
    pub nozzle: Vec3,
    pub velocity: Vec3,
    /// Circular aperture in metres and horizontal divergence in m/s.
    pub radius: f32,
    pub spread: f32,
    pub pigment: u8,
    /// Cubic metres per second, independent of the visual sample count.
    pub rate: f64,
    pub parcels_per_tick: u32,
    /// Fractional height units and unissued volume if the pool is full.
    pub pending: f64,
}
impl Default for Pour {
    fn default() -> Self {
        Self {
            nozzle: Vec3::Y,
            velocity: -Vec3::Y,
            radius: 0.01,
            spread: 0.04,
            pigment: Kind::Sand.grain(180),
            rate: 0.0001,
            parcels_per_tick: 64,
            pending: 0.,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Parcel {
    pub position: Vec3,
    pub velocity: Vec3,
    pub units: u32,
    pub pigment: u8,
    pub id: u32,
}

pub struct Rain {
    pub parcels: Vec<Parcel>,
    pub serial: u32,
    /// Downward acceleration in m/s².
    pub gravity: f32,
    /// Maximum number of rolling edges at impact. Zero deposits at contact.
    pub runout: u32,
}
impl Rain {
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            parcels: Vec::with_capacity(capacity),
            serial: 0,
            gravity: 9.81,
            runout: 32,
        }
    }
    /// Emit before `advance` with the same `dt` in seconds. If capacity is
    /// tight, coalesce volume into fewer parcels rather than allocating.
    pub fn emit(&mut self, grid: Grid, source: &mut Pour, dt: f32) -> u64 {
        if !dt.is_finite()
            || dt <= 0.
            || !source.rate.is_finite()
            || source.rate <= 0.
            || !source.nozzle.is_finite()
            || !source.velocity.is_finite()
            || !source.spread.is_finite()
            || !source.radius.is_finite()
        {
            return 0;
        }
        source.pending += source.rate * f64::from(dt) / grid.unit_volume();
        let free = self.parcels.capacity() - self.parcels.len();
        let n = (source.parcels_per_tick as usize)
            .min(free)
            .min(source.pending as usize) as u32;
        if n == 0 {
            return 0;
        }
        let total = (source.pending as u64).min(u64::from(n) * u64::from(u32::MAX));
        source.pending -= total as f64;
        let base = (total / u64::from(n)) as u32;
        let extra = (total % u64::from(n)) as u32;
        for k in 0..n {
            let id = self.serial;
            self.serial = id.wrapping_add(1);
            // A dense jet core and more widely scattered outliers. No RNG state.
            let fraction = |stride: u32| id.wrapping_mul(stride) as f32 / 4294967296.;
            let r = fraction(0x9e37_79b9);
            let d = Vec2::from_angle(fraction(0x6a09_e667) * std::f32::consts::TAU) * r;
            let radial = Vec3::new(d.x, 0., d.y);
            let velocity = source.velocity + radial * (source.spread * r * r);
            // Integrate backwards to the tick boundary. Advance then places the
            // packet at its exact (staggered) age under constant acceleration.
            let t = (k as f32 + 0.5) * (dt / n as f32);
            self.parcels.push(Parcel {
                position: source.nozzle + radial * source.radius
                    - velocity * t
                    - Vec3::Y * (0.5 * self.gravity * t * t),
                velocity: velocity + Vec3::Y * (self.gravity * t),
                units: base + u32::from(k < extra),
                pigment: source.pigment,
                id,
            });
        }
        total
    }
    /// Settle touching parcels and compact survivors in place. Returns the
    /// number of units rejected at the fixed-point elevation ceiling.
    pub fn advance(
        &mut self,
        field: &mut DynamicSand,
        dt: f32,
        mut trace: impl FnMut(Slide),
    ) -> u64 {
        if !dt.is_finite() || dt <= 0. {
            return 0;
        }
        let gravity = Vec3::Y * (self.gravity * dt);
        let mut rejected = 0;
        self.parcels.retain_mut(|p| {
            p.position += (p.velocity - 0.5 * gravity) * dt;
            p.velocity -= gravity;
            let xz = Vec2::new(p.position.x, p.position.z);
            if p.position.y > field.surface.sample(xz) {
                return true;
            }
            let i = field.surface.grid.index(xz);
            let accepted = field.land(i, p.units, p.pigment, self.runout, &mut trace);
            rejected += u64::from(p.units - accepted);
            false
        });
        rejected
    }
}
