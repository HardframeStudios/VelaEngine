//! Dense, bounded simulation. Metres, seconds, Y up. IDs survive compaction.
use glam::{Vec3, Vec4};

/// 48-byte, 16-byte-aligned particle laid out for direct SIMD vector load/store of
/// `[position.xyz, age]` and `[velocity.xyz, lifetime]` with zero field-copy overhead.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Particle {
    pub position: Vec3,
    pub age: f32,
    pub velocity: Vec3,
    pub lifetime: f32,
    pub id: u64,
    /// Per-particle radius/size multiplier (default `1.0`).
    pub size: f32,
    /// Per-particle streak/length multiplier (default `1.0`).
    pub length: f32,
}

const _: () = assert!(size_of::<Particle>() == 48);
const _: () = assert!(align_of::<Particle>() == 16);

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
    /// Axis-aligned cube jitter added to `velocity` when `cone_angle == 0.0` (or after cone sampling).
    pub spread: Vec3,
    /// Optional speed-preserving uniform cone half-angle in radians (`0.0` disables cone spread).
    /// Uses Duff et al. (2017) branchless orthonormal basis around `velocity.normalize()`.
    pub cone_angle: f32,
    pub radial_speed: f32,
    pub lifetime: [f32; 2],
    /// Random `[min, max]` range for `Particle::size` (default `[1.0, 1.0]`).
    pub size: [f32; 2],
    /// Random `[min, max]` range for `Particle::length` (default `[1.0, 1.0]`).
    pub length: [f32; 2],
}

impl Default for Source {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            shape: Shape::Point,
            velocity: Vec3::Y,
            spread: Vec3::ZERO,
            cone_angle: 0.,
            radial_speed: 0.,
            lifetime: [1., 1.],
            size: [1., 1.],
            length: [1., 1.],
        }
    }
}

/// Branchless orthonormal basis (Duff et al., JCGT 2017) for unit direction `n`.
#[inline(always)]
pub fn branchless_onb(n: Vec3) -> (Vec3, Vec3) {
    let sign = 1.0f32.copysign(n.z);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    let b1 = Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    let b2 = Vec3::new(b, sign + n.y * n.y * a, -n.y);
    (b1, b2)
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

/// Exact flight over `dt` under uniform acceleration and linear drag.
#[derive(Clone, Copy, Debug)]
pub struct Motion {
    pub dt: f32,
    /// What is left of the velocity.
    pub decay: f32,
    /// Path per unit of the initial velocity, and change of velocity per unit of acceleration.
    pub travel: f32,
    /// Path per unit of acceleration.
    pub lift: f32,
}

impl Motion {
    pub fn new(dt: f32, drag: f32) -> Self {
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
        Self {
            dt,
            decay,
            travel,
            lift,
        }
    }

    pub fn advance(&self, p: &mut Particle, acceleration: Vec3) {
        p.position += p.velocity * self.travel + acceleration * self.lift;
        p.velocity = p.velocity * self.decay + acceleration * self.travel;
        p.age += self.dt;
    }

    /// Undo [`Self::advance`]. A velocity that drag has all but erased stays as it is.
    pub fn rewind(&self, p: &mut Particle, acceleration: Vec3) {
        if self.decay > 1e-3 {
            p.velocity = (p.velocity - acceleration * self.travel) / self.decay;
        }
        p.position -= p.velocity * self.travel + acceleration * self.lift;
        p.age -= self.dt;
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

    #[inline]
    pub fn spawn_range(&mut self, source: Source, first_id: u64, n: usize) {
        let [lo, hi] = source.lifetime;
        let [sz_lo, sz_hi] = source.size;
        let [len_lo, len_hi] = source.length;
        let has_cone = source.cone_angle > 0. && source.cone_angle.is_finite();
        let speed = source.velocity.length();
        let cone_basis = if has_cone && speed > 1e-6 {
            let axis = source.velocity / speed;
            let (b1, b2) = branchless_onb(axis);
            let cos_max = source.cone_angle.clamp(0., std::f32::consts::PI).cos();
            Some((axis, b1, b2, cos_max))
        } else {
            None
        };
        let vary_size = sz_lo != sz_hi;
        let vary_len = len_lo != len_hi;

        for i in 0..n {
            let id = first_id.wrapping_add(i as u64);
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
            let base_vel = if let Some((axis, b1, b2, cos_max)) = cone_basis {
                let cos_theta = 1.0 - random() * (1.0 - cos_max);
                let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
                let (sp, cp) = (random() * std::f32::consts::TAU).sin_cos();
                let dir = axis * cos_theta + (b1 * cp + b2 * sp) * sin_theta;
                let jitter = if source.spread != Vec3::ZERO {
                    (Vec3::new(random(), random(), random()) * 2. - Vec3::ONE) * source.spread
                } else {
                    Vec3::ZERO
                };
                dir * speed + jitter
            } else {
                let jitter = Vec3::new(random(), random(), random()) * 2. - Vec3::ONE;
                source.velocity + jitter * source.spread
            };
            let lifetime = (lo + (hi - lo) * random()).max(1e-6);
            let size = if vary_size {
                sz_lo + (sz_hi - sz_lo) * random()
            } else {
                sz_lo
            };
            let length = if vary_len {
                len_lo + (len_hi - len_lo) * random()
            } else {
                len_lo
            };
            self.live.push(Particle {
                id,
                age: 0.,
                position: source.origin + offset,
                velocity: base_vel + offset.normalize_or_zero() * source.radial_speed,
                lifetime,
                size,
                length,
            });
        }
    }

    /// Spawn up to `count` particles without exceeding `live.capacity()`.
    /// Even a rejected birth consumes an ID so changing a budget never shifts
    /// subsequent deterministic samples.
    pub fn burst(&mut self, source: Source, count: usize) -> usize {
        let n = count.min(self.live.capacity() - self.live.len());
        self.dropped = self.dropped.saturating_add((count - n) as u64);
        let first = self.next_id;
        self.next_id = first.wrapping_add(count as u64);
        self.spawn_range(source, first, n);
        n
    }

    /// Oldest-overwrite ring burst for continuous combat/FX emitters: when capacity is reached,
    /// evicts the oldest live particles in-place (`drain(..evict)`) with zero reallocation so
    /// new births always appear as a contiguous suffix of `self.live`.
    pub fn burst_ring(&mut self, source: Source, count: usize) -> usize {
        let cap = self.live.capacity();
        let first = self.next_id;
        self.next_id = first.wrapping_add(count as u64);
        if cap == 0 || count == 0 {
            self.dropped = self.dropped.saturating_add(count as u64);
            return 0;
        }
        let spawn = count.min(cap);
        let skip = count - spawn;
        if skip > 0 {
            self.dropped = self.dropped.saturating_add(skip as u64);
        }
        let overflow = (self.live.len() + spawn).saturating_sub(cap);
        if overflow > 0 {
            self.live.drain(..overflow);
        }
        self.spawn_range(source, first.wrapping_add(skip as u64), spawn);
        spawn
    }

    /// Scalar reference integration kernel (portable fallback and SIMD parity reference).
    pub fn integrate_scalar(&mut self, dt: f32, acceleration: Vec3, drag: f32) {
        if !dt.is_finite() || dt <= 0. {
            return;
        }
        let Motion {
            decay,
            travel,
            lift,
            ..
        } = Motion::new(dt, drag);
        let shift = acceleration * lift;
        let impulse = acceleration * travel;
        for p in &mut self.live {
            p.position += p.velocity * travel + shift;
            p.velocity = p.velocity * decay + impulse;
            p.age += dt;
        }
    }

    /// Exact uniform acceleration and linear drag; compute coefficients once per batch.
    /// Uses direct 16-byte-aligned NEON / SSE2 loads & stores on `#[repr(C, align(16))]` [`Particle`].
    pub fn integrate(&mut self, dt: f32, acceleration: Vec3, drag: f32) {
        if !dt.is_finite() || dt <= 0. {
            return;
        }
        let Motion {
            decay,
            travel,
            lift,
            ..
        } = Motion::new(dt, drag);
        let shift = acceleration * lift;
        let impulse = acceleration * travel;

        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        {
            use core::arch::aarch64::*;
            // SAFETY: `Particle` is `#[repr(C, align(16))]` with `[position.xyz, age]` at bytes `0..16`
            // and `[velocity.xyz, lifetime]` at bytes `16..32`. Lane 3 of `vv` is zeroed before position
            // FMA and lane 3 of `vdecay`/`vimp` is `(1.0, 0.0)` so `lifetime` is preserved identically.
            unsafe {
                let vtravel = vld1q_f32([travel, travel, travel, 0.0].as_ptr());
                let vdecay = vld1q_f32([decay, decay, decay, 1.0].as_ptr());
                let vshift = vld1q_f32([shift.x, shift.y, shift.z, dt].as_ptr());
                let vimp = vld1q_f32([impulse.x, impulse.y, impulse.z, 0.0].as_ptr());
                for p in &mut self.live {
                    let base = (p as *mut Particle).cast::<f32>();
                    let pv = vld1q_f32(base);
                    let vv = vld1q_f32(base.add(4));
                    let vv_pos = vsetq_lane_f32::<3>(0.0, vv);
                    let new_p = vaddq_f32(vfmaq_f32(pv, vv_pos, vtravel), vshift);
                    let new_v = vfmaq_f32(vimp, vv, vdecay);
                    vst1q_f32(base, new_p);
                    vst1q_f32(base.add(4), new_v);
                }
            }
        }

        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        {
            use core::arch::x86_64::*;
            // SAFETY: SSE2 is guaranteed on x86_64; `Particle` is 16-byte aligned with `[position, age]`
            // at offset 0 and `[velocity, lifetime]` at offset 16.
            unsafe {
                let vtravel = _mm_set_ps(0.0, travel, travel, travel);
                let vdecay = _mm_set_ps(1.0, decay, decay, decay);
                let vshift = _mm_set_ps(dt, shift.z, shift.y, shift.x);
                let vimp = _mm_set_ps(0.0, impulse.z, impulse.y, impulse.x);
                let mask_xyz = _mm_castsi128_ps(_mm_set_epi32(0, -1, -1, -1));
                for p in &mut self.live {
                    let base = (p as *mut Particle).cast::<f32>();
                    let pv = _mm_load_ps(base);
                    let vv = _mm_load_ps(base.add(4));
                    let vv_pos = _mm_and_ps(vv, mask_xyz);
                    let new_p = _mm_add_ps(_mm_add_ps(pv, _mm_mul_ps(vv_pos, vtravel)), vshift);
                    let new_v = _mm_add_ps(_mm_mul_ps(vv, vdecay), vimp);
                    _mm_store_ps(base, new_p);
                    _mm_store_ps(base.add(4), new_v);
                }
            }
        }

        #[cfg(not(any(
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "x86_64", target_feature = "sse2")
        )))]
        self.integrate_scalar(dt, acceleration, drag);
    }

    pub fn step(&mut self, dt: f32, acceleration: Vec3, drag: f32) {
        self.integrate(dt, acceleration, drag);
        self.live.retain(|p| p.age < p.lifetime);
    }
}
