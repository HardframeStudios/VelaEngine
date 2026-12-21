//! Dense, bounded simulation. Metres, seconds, Y up. IDs survive compaction.
use glam::{Vec3, Vec4};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle {
    pub position: Vec3,
    pub age: f32,
    pub velocity: Vec3,
    pub lifetime: f32,
    pub id: u64,
}
impl Particle {
    pub fn phase(&self) -> f32 {
        (self.age / self.lifetime).clamp(0., 1.)
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Shape {
    Point,
    Box {
        half_extent: Vec3,
    },
    Sphere {
        radius: f32,
    },
    /// Uniform in azimuth and squared radius, in the XZ plane.
    Ring {
        inner: f32,
        outer: f32,
    },
}
#[derive(Clone, Copy, Debug)]
pub struct Source {
    pub origin: Vec3,
    pub shape: Shape,
    pub velocity: Vec3,
    pub spread: Vec3,
    pub radial_speed: f32,
    pub lifetime: [f32; 2],
}
impl Default for Source {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            shape: Shape::Point,
            velocity: Vec3::Y,
            spread: Vec3::ZERO,
            radial_speed: 0.,
            lifetime: [1., 1.],
        }
    }
}

/// Linear-light RGBA and radius over normalized life. Out-of-range ages clamp.
#[derive(Clone, Copy, Debug)]
pub struct Style {
    pub start: Vec4,
    pub end: Vec4,
    pub radius: [f32; 2],
    /// Exposure time for velocity-aligned streaks.
    pub shutter: f32,
}
impl Default for Style {
    fn default() -> Self {
        Self {
            start: Vec4::ONE,
            end: Vec4::ZERO,
            radius: [0.04, 0.01],
            shutter: 0.,
        }
    }
}
impl Style {
    pub fn sample(&self, t: f32) -> (Vec4, f32) {
        let t = t.clamp(0., 1.);
        (
            self.start.lerp(self.end, t),
            self.radius[0] + t * (self.radius[1] - self.radius[0]),
        )
    }
}

#[derive(Debug)]
pub struct Pool {
    pub live: Vec<Particle>,
    pub seed: u32,
    pub next_id: u64,
    pub dropped: u64,
}
impl Pool {
    pub fn new(capacity: usize, seed: u32) -> Self {
        Self {
            live: Vec::with_capacity(capacity),
            seed,
            next_id: 0,
            dropped: 0,
        }
    }
    pub fn reset(&mut self) {
        self.live.clear();
        self.next_id = 0;
        self.dropped = 0;
    }
    /// No shared RNG. Even a rejected birth consumes an ID so changing a budget
    /// doesn't change the random samples of subsequent requests.
    pub fn burst(&mut self, source: Source, count: usize) -> usize {
        let n = count.min(self.live.capacity() - self.live.len());
        self.dropped = self.dropped.saturating_add((count - n) as u64);
        let first = self.next_id;
        self.next_id = first.wrapping_add(count as u64);
        let [lo, hi] = source.lifetime;
        for i in 0..n {
            let id = first.wrapping_add(i as u64);
            let mut state = (id as u32).wrapping_mul(747796405) ^ (id >> 32) as u32 ^ self.seed;
            let mut random = || {
                state = state.wrapping_mul(747796405).wrapping_add(2891336453);
                let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277803737);
                (((word >> 22) ^ word) >> 8) as f32 * (1. / 16777216.)
            };
            let offset = match source.shape {
                Shape::Point => Vec3::ZERO,
                Shape::Box { half_extent } => {
                    (Vec3::new(random(), random(), random()) * 2. - Vec3::ONE) * half_extent
                }
                Shape::Sphere { radius } => {
                    let (s, c) = (random() * std::f32::consts::TAU).sin_cos();
                    let y = random() * 2. - 1.;
                    let r = (1. - y * y).sqrt();
                    Vec3::new(c * r, y, s * r) * radius
                }
                Shape::Ring { inner, outer } => {
                    let (s, c) = (random() * std::f32::consts::TAU).sin_cos();
                    Vec3::new(c, 0., s)
                        * (inner * inner + (outer * outer - inner * inner) * random())
                            .max(0.)
                            .sqrt()
                }
            };
            let jitter = Vec3::new(random(), random(), random()) * 2. - Vec3::ONE;
            self.live.push(Particle {
                id,
                age: 0.,
                position: source.origin + offset,
                velocity: source.velocity
                    + jitter * source.spread
                    + offset.normalize_or_zero() * source.radial_speed,
                lifetime: (lo + (hi - lo) * random()).max(1e-6),
            });
        }
        n
    }
    /// Exact uniform acceleration and linear drag; compute coefficients once
    /// per batch. Retain expired rows until the caller has handled deaths.
    pub fn integrate(&mut self, dt: f32, acceleration: Vec3, drag: f32) {
        if !dt.is_finite() || dt <= 0. {
            return;
        }
        let x = drag.max(0.) * dt;
        let (decay, travel, lift) = if x < 0.001 {
            (
                1. - x + x * x * 0.5,
                dt * (1. - 0.5 * x + x * x / 6.),
                dt * dt * (0.5 - x / 6.),
            )
        } else {
            let travel = -(-x).exp_m1() / drag;
            ((-x).exp(), travel, (dt - travel) / drag)
        };
        let shift = acceleration * lift;
        let impulse = acceleration * travel;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use std::arch::aarch64::*;
            // SAFETY: NEON enabled; `Vec3` is 3 contiguous f32s; we read/write only `[x, y, z]`
            // via lane-masked / 3-float load+store without touching adjacent struct fields.
            unsafe {
                let vtravel = vdupq_n_f32(travel);
                let vdecay = vdupq_n_f32(decay);
                let vshift = vld1q_f32([shift.x, shift.y, shift.z, 0.].as_ptr());
                let vimp = vld1q_f32([impulse.x, impulse.y, impulse.z, 0.].as_ptr());
                for p in &mut self.live {
                    let pa = [p.position.x, p.position.y, p.position.z, p.age];
                    let va = [p.velocity.x, p.velocity.y, p.velocity.z, 0.];
                    let pv = vld1q_f32(pa.as_ptr());
                    let vv = vld1q_f32(va.as_ptr());
                    let new_p = vaddq_f32(vfmaq_f32(pv, vv, vtravel), vshift);
                    let new_v = vfmaq_f32(vimp, vv, vdecay);
                    let mut out_p = [0f32; 4];
                    let mut out_v = [0f32; 4];
                    vst1q_f32(out_p.as_mut_ptr(), new_p);
                    vst1q_f32(out_v.as_mut_ptr(), new_v);
                    p.position = Vec3::new(out_p[0], out_p[1], out_p[2]);
                    p.velocity = Vec3::new(out_v[0], out_v[1], out_v[2]);
                    p.age = out_p[3] + dt;
                }
            }
        }
        #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
        for p in &mut self.live {
            p.position += p.velocity * travel + shift;
            p.velocity = p.velocity * decay + impulse;
            p.age += dt;
        }
    }
    pub fn step(&mut self, dt: f32, acceleration: Vec3, drag: f32) {
        self.integrate(dt, acceleration, drag);
        self.live.retain(|p| p.age < p.lifetime);
    }
}
