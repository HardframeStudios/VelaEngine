//! Position-based, equal-mass muscle chains. The simulation knows nothing about
//! cameras or paths: supply one world-space goal per fixed tick.
pub mod chain;
pub mod terrain;
use crate::{Aabb, SphereGrid};
pub use chain::*;
use glam::{Vec2, Vec3, Vec3A};
use std::f32::consts::TAU;
pub use terrain::{Block, Field};

pub const POINTS: usize = 14;
pub const HZ: f32 = 60.;

/// World units are metres, seconds and radians. Rebuild the colony to change
/// its count, room, seed or bead dimensions. Gait parameters can change live.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default))]
#[cfg_attr(feature = "serde-strict", serde(deny_unknown_fields))]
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
    /// Optional indoor ceiling height; when set, `Field::project` clamps beads to `ceiling - radius`
    /// before and after the second length-constraint pass so wall-climbing worms stay below the ceiling.
    pub ceiling: Option<f32>,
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
            ceiling: None,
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
    /// Current world-space origin of the arena (`Field` bounds & cell mask live relative to this).
    pub origin: Vec3A,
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
        let field = Field::bake(blocks, limit, radius)?.with_ceiling(settings.ceiling);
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
            origin: Vec3A::ZERO,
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
        self.scatter_scaled(origin, self.settings.scatter_speed);
    }
    /// Scatter worms away from `origin` with an explicit peak impulse `speed`,
    /// avoiding temporary mutations to `self.settings.scatter_speed`.
    pub fn scatter_scaled(&mut self, origin: Vec3A, speed: f32) {
        if !origin.is_finite() || !speed.is_finite() {
            return;
        }
        self.blast = Some((origin, self.time));
        let cfg = chain::ScatterConfig::default();
        for ((points, velocity), worm) in self
            .points
            .as_chunks::<POINTS>()
            .0
            .iter()
            .zip(self.velocities.as_chunks_mut::<POINTS>().0)
            .zip(&self.worms)
        {
            let state = chain::ChainState {
                phase: worm.phase,
                frequency: worm.frequency,
                axis: worm.axis,
                tint: worm.tint,
                heading: worm.heading,
            };
            chain::scatter_chain(points, velocity, &state, origin, speed, &cfg);
        }
    }
    /// Translate every world-space position inside the colony — beads, blocks, arena origin,
    /// spatial grid, and goals — by `delta` for sliding-origin arenas.
    pub fn shift_origin(&mut self, delta: Vec3A) {
        if !delta.is_finite() || delta == Vec3A::ZERO {
            return;
        }
        for p in &mut self.points {
            *p += delta;
        }
        for p in &mut self.previous {
            *p += delta;
        }
        let delta_xz = Vec2::new(delta.x, delta.z);
        for b in &mut self.blocks {
            b.center += delta_xz;
            b.height += delta.y;
        }
        self.origin += delta;
        self.grid.origin += delta;
        self.center += delta;
        self.target += delta;
        if let Some(m) = &mut self.manual {
            *m += delta;
        }
        if let Some((origin, _)) = &mut self.blast {
            *origin += delta;
        }
        if let Some(origin) = &mut self.pending_blast {
            *origin += delta;
        }
    }
    /// World-space surface support query relative to [`Self::origin`].
    #[inline]
    pub fn support_at(
        field: &Field,
        blocks: &[Block],
        origin: Vec3A,
        p: Vec3A,
    ) -> Option<(Vec3A, f32)> {
        let skin = field.radius * 1.045;
        let mut mask = field.mask(p - origin);
        while mask != 0 {
            if let Some(&b) = blocks.get(mask.trailing_zeros() as usize) {
                let (distance, normal) = b.surface(p);
                if distance <= skin {
                    return Some((normal, b.height - p.y));
                }
            }
            mask &= mask - 1;
        }
        (p.y - origin.y <= skin).then_some((Vec3A::Y, 0.))
    }
    /// Clamp and project a world-space bead against the shifted arena walls, ceiling, and blocks.
    #[inline]
    pub fn project_at(field: &Field, blocks: &[Block], origin: Vec3A, p: &mut Vec3A) {
        let wall = field.limit - field.radius;
        let max_y = field
            .ceiling
            .map_or(wall, |c| (c - field.radius).min(wall))
            .max(field.radius);
        *p = p.clamp(
            origin + Vec3A::new(-wall, field.radius, -wall),
            origin + Vec3A::new(wall, max_y, wall),
        );
        let mut mask = field.mask(*p - origin);
        while mask != 0 {
            if let Some(&b) = blocks.get(mask.trailing_zeros() as usize) {
                let (distance, normal) = b.surface(*p);
                *p += normal * (field.radius - distance).max(0.);
            }
            mask &= mask - 1;
        }
    }
    /// One fixed tick. Only supported pads drive the chain; muscular bending
    /// and inter-body contacts are equal and opposite even during a jump.
    ///
    /// # Panics
    /// If `previous` is not as long as `points`, if `worm_of` or `is_head` is
    /// shorter, or if `worm_of` names a worm that is not in `worms`.
    pub fn step(&mut self, goal: Vec3A) {
        let beads = self.points.len();
        assert!(
            self.previous.len() == beads
                && self.worm_of.len() >= beads
                && self.is_head.len() >= beads,
            "a colony needs `previous`, `worm_of` and `is_head` for each of its {beads} points"
        );
        let worms = self.worms.len();
        if let Some(last) = self.worm_of[..beads].iter().copied().max() {
            assert!(
                usize::from(last) < worms,
                "`worm_of` names worm {last}, a colony of {worms} has no such worm"
            );
        }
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
                if let Some((normal, rise)) =
                    Self::support_at(&self.field, &self.blocks, self.origin, *p)
                {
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
            // SAFETY: `project` passes `j < i < points.len()`. The checks at the start of `step`
            // hold here, as nothing in between resizes a list or writes `worm_of`: `previous`,
            // `worm_of` and `is_head` cover every point, and `worm_of[k] < worms.len()`.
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
                Self::project_at(&self.field, &self.blocks, self.origin, p);
            }
            Self::links(points, &worm.rest);
            for p in points {
                Self::project_at(&self.field, &self.blocks, self.origin, p);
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
        chain::solve_chain_links(points, rest, 5);
    }
}
