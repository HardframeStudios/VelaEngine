//! Position-based, equal-mass muscle chains. The simulation knows nothing about
//! cameras or paths: supply one world-space goal per fixed tick.
pub mod terrain;
use crate::{Aabb, SphereGrid};
use glam::{Vec3, Vec3A};
use std::f32::consts::TAU;
pub use terrain::{Block, Field};

pub const POINTS: usize = 14;
pub const HZ: f32 = 60.;

/// World units are metres, seconds and radians. Rebuild the colony to change
/// its count, room, seed or bead dimensions. Gait parameters can change live.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub count: usize,
    pub seed: u32,
    pub radius: f32,
    pub link: f32,
    pub limit: f32,
    pub gravity: f32,
    pub speed: f32,
    /// Maximum tangential acceleration of a fully engaged pad.
    pub traction: f32,
    /// Ratio of inward pad speed to the speed pressing into a wall.
    pub adhesion: f32,
    /// Distance in links over which a climbing pad slows down before a rim.
    pub crest_links: f32,
    pub turn_rate: f32,
    /// Fractional shortening under maximum contraction.
    pub contraction: f32,
    pub wave_spacing: f32,
    pub bend: f32,
    pub friction: f32,
    pub scatter_speed: f32,
    pub settle_ticks: u32,
}
impl Default for Settings {
    fn default() -> Self {
        Self {
            count: 600,
            seed: 937,
            radius: 0.047,
            link: 0.111,
            limit: 7.,
            gravity: 11.,
            speed: 5.3,
            traction: 220.,
            adhesion: 0.55,
            crest_links: 4.,
            turn_rate: 12.,
            contraction: 0.135,
            wave_spacing: 0.57,
            bend: 0.39,
            friction: 0.33,
            scatter_speed: 9.,
            settle_ticks: 30,
        }
    }
}

pub struct Worm {
    pub phase: f32,
    pub frequency: f32,
    pub axis: Vec3A,
    pub tint: f32,
    pub heading: Vec3A,
    pub rest: [f32; POINTS - 1],
}

pub struct Colony {
    pub settings: Settings,
    pub blocks: Vec<Block>,
    pub worms: Vec<Worm>,
    pub points: Vec<Vec3A>,
    pub previous: Vec<Vec3A>,
    pub velocities: Vec<Vec3A>,
    pub worm_of: Vec<u16>,
    pub is_head: Vec<u8>,
    pub field: Field,
    pub grid: SphereGrid,
    pub time: f32,
    pub target: Vec3A,
    pub manual: Option<Vec3A>,
    pub blast: Option<(Vec3A, f32)>,
    pub pending_blast: Option<Vec3A>,
    pub center: Vec3A,
    pub pairs: usize,
}
impl Colony {
    pub const MAX_COUNT: usize = 2000;
    /// Returns `None` for invalid geometry, gait or capacity. The spatial
    /// domain covers [-limit, limit] in X/Z, [0, limit] in Y.
    pub fn new(settings: Settings, blocks: &[Block]) -> Option<Self> {
        let Settings {
            count,
            radius,
            limit,
            link,
            ..
        } = settings;
        if !(1..=Self::MAX_COUNT).contains(&count)
            || !settings.crest_links.is_finite()
            || settings.crest_links <= 0.
            || !(0. < radius && radius * 2. < limit)
            || !(radius >= limit / 512. && radius < link && link < limit)
            || !(0. ..=0.4).contains(&settings.contraction)
            || !(0. ..=1.).contains(&settings.bend)
            || ![
                settings.gravity,
                settings.speed,
                settings.traction,
                settings.adhesion,
                settings.turn_rate,
                settings.wave_spacing,
                settings.friction,
                settings.scatter_speed,
            ]
            .into_iter()
            .all(|x| x.is_finite() && x >= 0.)
        {
            return None;
        }
        let field = Field::bake(blocks, limit, radius)?;
        let bounds = Aabb {
            center: Vec3::Y * (limit * 0.5),
            half: Vec3::new(limit, limit * 0.5, limit),
        };
        let mut seed = settings.seed;
        let mut rand = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 16777216.
        };
        let mut worms = Vec::with_capacity(count);
        let mut points = Vec::with_capacity(count * POINTS);
        let extent = link * (POINTS - 1) as f32;
        for _ in 0..count {
            let angle = rand() * TAU;
            let r = rand().sqrt();
            let pos = Vec3A::new(
                r * angle.cos(),
                0.1 + rand() * (1.15 - 0.55 * r),
                r * angle.sin(),
            ) * extent;
            let a = rand() * TAU;
            let axis = Vec3A::new(a.cos(), 0., a.sin());
            let phase = rand() * TAU;
            let heading = Vec3A::Y.cross(axis);
            worms.push(Worm {
                phase,
                frequency: 6. + rand() * 5.,
                axis,
                tint: rand(),
                heading,
                rest: [link; POINTS - 1],
            });
            for i in 0..POINTS {
                let t = i as f32 - (POINTS - 1) as f32 * 0.5;
                points.push(pos - heading * (link * t) + axis * (link * (phase + 0.5 * t).sin()));
            }
        }
        let mut sim = Self {
            settings,
            blocks: blocks.to_vec(),
            worms,
            previous: points.clone(),
            points,
            velocities: vec![Vec3A::ZERO; count * POINTS],
            worm_of: (0..count * POINTS).map(|k| (k / POINTS) as u16).collect(),
            is_head: (0..count * POINTS)
                .map(|k| u8::from(k % POINTS == 0))
                .collect(),
            field,
            grid: SphereGrid::new(bounds, radius, count * POINTS)?,
            time: -(settings.settle_ticks as f32) / HZ,
            target: Vec3A::ZERO,
            manual: None,
            blast: None,
            pending_blast: None,
            center: Vec3A::ZERO,
            pairs: 0,
        };
        sim.center = sim.points.iter().copied().sum::<Vec3A>() / sim.points.len() as f32;
        for _ in 0..settings.settle_ticks {
            sim.step(Vec3A::ZERO);
        }
        sim.time = 0.;
        Some(sim)
    }
    /// An impulse changes velocity, never either of the interpolated poses.
    pub fn scatter(&mut self, origin: Vec3A) {
        self.blast = Some((origin, self.time));
        for ((points, velocity), worm) in self
            .points
            .as_chunks::<POINTS>()
            .0
            .iter()
            .zip(self.velocities.as_chunks_mut::<POINTS>().0)
            .zip(&self.worms)
        {
            let delta = points[POINTS / 2] - origin;
            let impulse = (delta.with_y(0.).normalize_or(worm.axis)
                + worm.axis * 0.36
                + Vec3A::Y * (0.24 + worm.tint * 0.55))
                * (self.settings.scatter_speed * (0.56 + 0.13 * (worm.frequency - 6.))
                    / (1. + 0.28 * delta.length_squared()));
            for v in velocity {
                *v += impulse;
            }
        }
    }
    /// One fixed tick. Only supported pads drive the chain; muscular bending
    /// and inter-body contacts are equal and opposite even during a jump.
    pub fn step(&mut self, goal: Vec3A) {
        if let Some(origin) = self.pending_blast.take() {
            self.scatter(origin);
        }
        self.time += 1. / HZ;
        self.target = self.manual.unwrap_or(goal);
        let cfg = self.settings;
        let (sin_step, cos_step) = cfg.wave_spacing.sin_cos();
        let turn = 1. - (-cfg.turn_rate / HZ).exp();
        let ready = self
            .blast
            .map_or(1., |(_, t)| ((self.time - t - 0.22) * 3.).clamp(0., 1.));
        self.previous.copy_from_slice(&self.points);
        for ((points, velocity), worm) in self
            .points
            .as_chunks_mut::<POINTS>()
            .0
            .iter_mut()
            .zip(self.velocities.as_chunks::<POINTS>().0)
            .zip(&mut self.worms)
        {
            let phase = self.time * worm.frequency + worm.phase;
            let (mut s, mut c) = phase.sin_cos();
            let scout = worm.tint.powi(5);
            let delta = (self.target - points[0]).with_y(0.)
                + worm.axis * (0.28 + scout * (1.05 + 0.34 * c));
            let desired = delta / (0.24 + delta.length_squared()).sqrt();
            worm.heading = worm.heading.lerp(desired, turn);
            let drive = worm.heading * (cfg.speed * ready * (1. - 0.32 * scout));
            let probe = (0.5 + 0.5 * (phase * 0.48 + worm.phase).sin()).powi(3);
            let mut wave = [0.; POINTS];
            let mut ahead = points[0];
            for (i, (p, &v)) in points.iter_mut().zip(velocity).enumerate() {
                wave[i] = s;
                if let Some(rest) = worm.rest.get_mut(i) {
                    *rest = cfg.link * (1. - cfg.contraction * (0.5 + 0.5 * c));
                }
                let mut speed = v - Vec3A::Y * (cfg.gravity / HZ);
                if let Some((normal, rise)) = self.field.support(*p, &self.blocks) {
                    // Move the pad backwards against the surface. Redirect
                    // only the part pushing into a vertical face up the wall.
                    let front = 1. - i as f32 / (POINTS - 1) as f32;
                    let press = (-drive.dot(normal)).max(0.);
                    // Front pads steer; the tail slides along the spine,
                    // resisting sideways skids instead of chasing the bait.
                    let spine = (ahead - *p).normalize_or_zero();
                    let axial = spine * drive.dot(spine).max(0.);
                    let crawl = axial.lerp(drive, 0.15 + 0.85 * front);
                    let crest = (rise / (cfg.crest_links * cfg.link)).clamp(0., 1.);
                    let tread =
                        crawl * (0.72 + 0.68 * front) + Vec3A::Y * (press * (0.58 + 0.74 * crest));
                    let slip = tread - speed;
                    let tangent = slip - normal * slip.dot(normal);
                    let grip = ((0.5 + 0.36 * c) * (0.42 + 0.58 * front) + press * 0.25).min(0.95);
                    speed += (tangent * grip).clamp_length_max(cfg.traction / HZ);
                    // Adhesive pads detach as soon as the chain pulls away.
                    if press > 0. && cfg.adhesion > 0. {
                        speed -= normal * (speed.dot(normal) + press * cfg.adhesion);
                    }
                }
                ahead = *p;
                *p += speed / HZ;
                (s, c) = (cos_step * s - sin_step * c, sin_step * s + cos_step * c);
            }
            // Rest curvature is transverse to the *local* spine. Each triplet
            // redistributes its error internally (weights -1/2, +1, -1/2).
            for i in 1..POINTS - 1 {
                let tangent = (points[i - 1] - points[i + 1]).normalize_or(worm.heading);
                let side = tangent.cross(Vec3A::Y).normalize_or(worm.axis);
                let arch = if i < 4 { 0.23 * probe } else { 0. };
                let target =
                    (side * (wave[i] * 0.20) + Vec3A::Y * (arch + wave[i - 1] * 0.055)) * cfg.link;
                let bend = (points[i - 1] + points[i + 1]) * 0.5 - points[i];
                let error = bend - target;
                let correction = (error - tangent * error.dot(tangent)) * cfg.bend;
                points[i] += correction;
                points[i - 1] -= correction * 0.5;
                points[i + 1] -= correction * 0.5;
            }
            Self::links(points, &worm.rest);
        }
        let previous = self.previous.as_slice();
        let worm_of = self.worm_of.as_slice();
        let is_head = self.is_head.as_slice();
        let worms = self.worms.as_slice();
        let two_r = cfg.radius * 2.;
        let thrust_scale = cfg.speed * ready / HZ;
        let friction = cfg.friction;
        self.pairs = self.grid.project(&mut self.points, |i, j, delta, squared| {
            // SAFETY: `i, j < points.len() == previous.len() == worm_of.len() == is_head.len()`,
            // and `worm_of[k] < worms.len()`.
            unsafe {
                if i == j + 1 && *is_head.get_unchecked(i) == 0 {
                    return Vec3A::ZERO;
                }
                let distance = squared.sqrt();
                let normal = if distance > f32::EPSILON {
                    delta / distance
                } else {
                    Vec3A::Y
                };
                let depth = two_r - distance;
                let mut relative = *previous.get_unchecked(i) - *previous.get_unchecked(j);
                let wi = *worm_of.get_unchecked(i) as usize;
                let wj = *worm_of.get_unchecked(j) as usize;
                if wi != wj {
                    let thrust = if normal.y >= 0. {
                        worms.get_unchecked(wi).heading
                    } else {
                        worms.get_unchecked(wj).heading
                    };
                    relative += thrust * (normal.y * thrust_scale);
                }
                let tangent = relative - normal * normal.dot(relative);
                (normal * depth + tangent.clamp_length_max(friction * depth)) * 0.5
            }
        });
        let mut sum = Vec3A::ZERO;
        for (points, worm) in self
            .points
            .as_chunks_mut::<POINTS>()
            .0
            .iter_mut()
            .zip(&self.worms)
        {
            for p in &mut *points {
                self.field.project(p, &self.blocks);
            }
            Self::links(points, &worm.rest);
            for p in points {
                self.field.project(p, &self.blocks);
                sum += *p;
            }
        }
        for ((v, p), old) in self
            .velocities
            .iter_mut()
            .zip(&self.points)
            .zip(&self.previous)
        {
            *v = ((*p - *old) * HZ).clamp_length_max(cfg.link * HZ * 2.);
        }
        self.center = sum / self.points.len() as f32;
    }
    /// Solve disjoint bonds together before alternating parity. No adjacent
    /// dependencies inside each batch, so the CPU overlaps their square roots.
    pub fn links(points: &mut [Vec3A; POINTS], rest: &[f32; POINTS - 1]) {
        // Explicit 4-wide SIMD batching of disjoint parity bonds (computing 4 sqrts+divs in one vector op).
        for start in [0usize, 1, 0, 1, 0] {
            let mut k = start;
            #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
            {
                use std::arch::aarch64::*;
                // SAFETY: NEON enabled; `k + 7 < POINTS` guarantees all 4 disjoint bond endpoints exist.
                unsafe {
                    let half = vdupq_n_f32(0.5);
                    let eps = vdupq_n_f32(f32::EPSILON);
                    let xyz_mask = vld1q_u32([u32::MAX, u32::MAX, u32::MAX, 0].as_ptr());
                    while k + 7 < POINTS {
                        let ptr = points.as_mut_ptr();
                        let a0 = vld1q_f32(ptr.add(k).cast());
                        let b0 = vld1q_f32(ptr.add(k + 1).cast());
                        let a1 = vld1q_f32(ptr.add(k + 2).cast());
                        let b1 = vld1q_f32(ptr.add(k + 3).cast());
                        let a2 = vld1q_f32(ptr.add(k + 4).cast());
                        let b2 = vld1q_f32(ptr.add(k + 5).cast());
                        let a3 = vld1q_f32(ptr.add(k + 6).cast());
                        let b3 = vld1q_f32(ptr.add(k + 7).cast());
                        let d0 = vreinterpretq_f32_u32(vandq_u32(
                            vreinterpretq_u32_f32(vsubq_f32(b0, a0)),
                            xyz_mask,
                        ));
                        let d1 = vreinterpretq_f32_u32(vandq_u32(
                            vreinterpretq_u32_f32(vsubq_f32(b1, a1)),
                            xyz_mask,
                        ));
                        let d2 = vreinterpretq_f32_u32(vandq_u32(
                            vreinterpretq_u32_f32(vsubq_f32(b2, a2)),
                            xyz_mask,
                        ));
                        let d3 = vreinterpretq_f32_u32(vandq_u32(
                            vreinterpretq_u32_f32(vsubq_f32(b3, a3)),
                            xyz_mask,
                        ));
                        let p01 = vpaddq_f32(vmulq_f32(d0, d0), vmulq_f32(d1, d1));
                        let p23 = vpaddq_f32(vmulq_f32(d2, d2), vmulq_f32(d3, d3));
                        let len = vmaxq_f32(vsqrtq_f32(vpaddq_f32(p01, p23)), eps);
                        let rv = vld1q_f32(
                            [
                                *rest.get_unchecked(k),
                                *rest.get_unchecked(k + 2),
                                *rest.get_unchecked(k + 4),
                                *rest.get_unchecked(k + 6),
                            ]
                            .as_ptr(),
                        );
                        let s = vsubq_f32(half, vdivq_f32(vmulq_f32(half, rv), len));
                        let c0 = vmulq_laneq_f32::<0>(d0, s);
                        let c1 = vmulq_laneq_f32::<1>(d1, s);
                        let c2 = vmulq_laneq_f32::<2>(d2, s);
                        let c3 = vmulq_laneq_f32::<3>(d3, s);
                        vst1q_f32(ptr.add(k).cast(), vaddq_f32(a0, c0));
                        vst1q_f32(ptr.add(k + 1).cast(), vsubq_f32(b0, c0));
                        vst1q_f32(ptr.add(k + 2).cast(), vaddq_f32(a1, c1));
                        vst1q_f32(ptr.add(k + 3).cast(), vsubq_f32(b1, c1));
                        vst1q_f32(ptr.add(k + 4).cast(), vaddq_f32(a2, c2));
                        vst1q_f32(ptr.add(k + 5).cast(), vsubq_f32(b2, c2));
                        vst1q_f32(ptr.add(k + 6).cast(), vaddq_f32(a3, c3));
                        vst1q_f32(ptr.add(k + 7).cast(), vsubq_f32(b3, c3));
                        k += 8;
                    }
                }
            }
            while k + 1 < POINTS {
                // SAFETY: `k + 1 < POINTS` and `k < POINTS - 1 == rest.len()`.
                unsafe {
                    let a = *points.get_unchecked(k);
                    let b = *points.get_unchecked(k + 1);
                    let length = *rest.get_unchecked(k);
                    let d = b - a;
                    let correction = d * (0.5 - 0.5 * length / d.length().max(f32::EPSILON));
                    *points.get_unchecked_mut(k) = a + correction;
                    *points.get_unchecked_mut(k + 1) = b - correction;
                }
                k += 2;
            }
        }
    }
}
