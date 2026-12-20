//! Equal-volume 3D position-based liquid. Lengths in metres, time in seconds.
//! Kernels operate in units of the smoothing radius (twice the rest spacing).
use glam::{IVec3, Vec3};
use std::f32::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct Parcel {
    pub position: Vec3,
    pub velocity: Vec3,
    pub tag: u64,
}
#[derive(Clone, Copy, Default)]
pub struct Constraint {
    pub cell: IVec3,
    pub next: Option<usize>,
    pub predicted: Vec3,
    pub sum: Vec3,
    pub norm: f32,
    pub density: f32,
    pub lambda: f32,
}
pub struct Pair {
    pub a: usize,
    pub b: usize,
    pub gradient: Vec3,
    pub weight: f32,
}
pub struct Liquid {
    pub parcels: Vec<Parcel>,
    pub scratch: Vec<Constraint>,
    pub buckets: Vec<Option<usize>>,
    pub pairs: Vec<Pair>,
    pub spacing: f32,
    pub iterations: usize,
    pub viscosity: f32,
    /// Attractive acceleration at the free surface in m/s².
    pub cohesion: f32,
    pub dropped_pairs: usize,
}
impl Liquid {
    pub fn new(capacity: usize, spacing: f32) -> Option<Self> {
        if capacity == 0 || !(spacing * 2.).is_finite() || spacing <= 0. {
            return None;
        }
        let pairs = capacity.checked_mul(32)?;
        if pairs > isize::MAX as usize / size_of::<Pair>() {
            return None;
        }
        Some(Self {
            parcels: Vec::with_capacity(capacity),
            scratch: vec![Constraint::default(); capacity],
            buckets: vec![None; capacity.next_power_of_two() * 2],
            pairs: Vec::with_capacity(pairs),
            spacing,
            iterations: 3,
            viscosity: 0.085,
            cohesion: 6.,
            dropped_pairs: 0,
        })
    }
    /// Emit a complete ball or nothing if the remaining capacity is too small.
    /// No shared state between sources;
    /// `tag` survives merging and compaction for per-source hit accounting.
    pub fn ball(&mut self, center: Vec3, radius: f32, velocity: Vec3, tag: u64) -> usize {
        let r = radius / self.spacing;
        if !center.is_finite()
            || !velocity.is_finite()
            || !r.is_finite()
            || r < 0.
            || r > (self.scratch.len() as f32).cbrt()
        {
            return 0;
        }
        let n = r.floor() as i32;
        let first = self.parcels.len();
        for z in -n..=n {
            for y in -n..=n {
                for x in -n..=n {
                    let delta = Vec3::new(x as f32, y as f32, z as f32);
                    if delta.length_squared() <= r * r {
                        if self.parcels.len() == self.scratch.len() {
                            self.parcels.truncate(first);
                            return 0;
                        }
                        self.parcels.push(Parcel {
                            position: center + delta * self.spacing,
                            velocity,
                            tag,
                        });
                    }
                }
            }
        }
        self.parcels.len() - first
    }
    pub fn bucket(cell: IVec3, mask: usize) -> usize {
        let [x, y, z] = cell.to_array().map(|v| v as u32);
        (x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ z.wrapping_mul(83492791)) as usize
            & mask
    }
    /// Each unordered pair occurs once. Resolve hash collisions by comparing
    /// full signed cell coordinates, including across the origin.
    pub fn neighbors(&mut self) {
        if self.scratch.len() < self.parcels.len() {
            self.scratch
                .resize(self.parcels.len(), Constraint::default());
        }
        self.pairs.clear();
        self.buckets.fill(None);
        self.dropped_pairs = 0;
        let mask = self.buckets.len() - 1;
        let h = self.spacing * 2.;
        let h2 = h * h;
        let inv_h = h.recip();
        for i in 0..self.parcels.len() {
            let p = self.scratch[i].predicted;
            let cell = IVec3::from_array((p * inv_h).floor().to_array().map(|v| v as i32));
            for z in -1..=1 {
                for y in -1..=1 {
                    for x in -1..=1 {
                        let key = cell.wrapping_add(IVec3::new(x, y, z));
                        let mut cursor = self.buckets[Self::bucket(key, mask)];
                        while let Some(j) = cursor {
                            let other = &self.scratch[j];
                            cursor = other.next;
                            if other.cell != key || p.distance_squared(other.predicted) >= h2 {
                                continue;
                            }
                            if self.pairs.len() == self.pairs.capacity() {
                                self.dropped_pairs += 1;
                                continue;
                            }
                            self.pairs.push(Pair {
                                a: i,
                                b: j,
                                gradient: Vec3::ZERO,
                                weight: 0.,
                            });
                        }
                    }
                }
            }
            let index = Self::bucket(cell, mask);
            self.scratch[i].cell = cell;
            self.scratch[i].next = self.buckets[index].replace(i);
        }
    }
    /// Rebuild pairs from current positions after compaction or emission.
    pub fn refresh_neighbors(&mut self) {
        if self.scratch.len() < self.parcels.len() {
            self.scratch
                .resize(self.parcels.len(), Constraint::default());
        }
        for (p, s) in self.parcels.iter().zip(&mut self.scratch) {
            s.predicted = p.position;
        }
        self.neighbors();
    }
    /// One fixed substep with a position-only acceleration field.
    /// Apply boundaries to `parcels` after each call.
    pub fn step(&mut self, dt: f32, acceleration: impl Fn(Vec3) -> Vec3) {
        self.step_with_parcel(dt, |p| acceleration(p.position));
    }
    /// One fixed substep with a per-parcel acceleration callback evaluated at
    /// prediction time. Exposes stable `tag`, `position` and `velocity` without
    /// a separate pass or dependence on storage order.
    pub fn step_with_parcel(&mut self, dt: f32, mut acceleration: impl FnMut(&Parcel) -> Vec3) {
        if dt <= 0. || !dt.is_finite() {
            return;
        }
        let n = self.parcels.len();
        if self.scratch.len() < n {
            self.scratch.resize(n, Constraint::default());
        }
        let h = self.spacing * 2.;
        let inv_h = h.recip();
        let inv_dt = dt.recip();
        let inv_spacing = self.spacing.recip();
        for (p, s) in self.parcels.iter_mut().zip(&mut self.scratch[..n]) {
            let accel = acceleration(p);
            p.velocity += accel * dt;
            s.predicted = p.position + p.velocity * dt;
        }
        self.neighbors();
        let rows = &mut self.scratch[..n];
        let rows_ptr = rows.as_mut_ptr();
        // Poly6 density and spiky gradient, with rest volume / h³ = 1/8.
        const POLY: f32 = 315. / (64. * PI * 8.);
        const SPIKY: f32 = 45. / (PI * 8.);
        for _ in 0..self.iterations {
            for row in &mut *rows {
                row.sum = Vec3::ZERO;
                row.density = POLY;
                row.norm = 0.;
            }
            for pair in &mut self.pairs {
                // SAFETY: `self.neighbors()` just populated `self.pairs` with
                // `pair.b < pair.a < n == rows.len()`, so both indices are in
                // bounds and never alias.
                let (ra, rb) = unsafe { (&mut *rows_ptr.add(pair.a), &mut *rows_ptr.add(pair.b)) };
                let delta = (ra.predicted - rb.predicted) * inv_h;
                let r2 = delta.length_squared();
                let r = r2.sqrt();
                let u = (1. - r2).max(0.);
                let w = POLY * u * u * u;
                let v = (1. - r).max(0.);
                let g = delta * (-SPIKY * v * v / r.max(1e-6));
                let g2 = g.length_squared();
                pair.gradient = g;
                pair.weight = w;
                ra.density += w;
                rb.density += w;
                ra.sum += g;
                rb.sum -= g;
                ra.norm += g2;
                rb.norm += g2;
            }
            for s in &mut *rows {
                s.lambda = -(s.density - 1.).max(0.) / (s.sum.length_squared() + s.norm + 0.1);
                s.sum = Vec3::ZERO;
            }
            for pair in &self.pairs {
                // SAFETY: `pair.b < pair.a < n == rows.len()`, disjoint slots.
                let (ra, rb) = unsafe { (&mut *rows_ptr.add(pair.a), &mut *rows_ptr.add(pair.b)) };
                let dp = pair.gradient * ((ra.lambda + rb.lambda) * h);
                ra.sum += dp;
                rb.sum -= dp;
            }
            for (p, s) in self.parcels.iter_mut().zip(&mut *rows) {
                s.predicted += s.sum;
                p.velocity += s.sum * inv_dt;
            }
        }
        for (p, s) in self.parcels.iter_mut().zip(&mut *rows) {
            p.position = s.predicted;
        }
        // A pressure-only free surface can collapse into pairs below rest
        // density. Reverse the attractive force below 0.8 spacing. Accumulate
        // symmetric impulses from the same velocity field (Jacobi XSPH).
        let viscosity = (self.viscosity * dt * 180.).clamp(0., 0.5);
        let cohesion_dt = dt * self.cohesion;
        for s in &mut *rows {
            s.sum = Vec3::ZERO;
        }
        let parcels_ptr = self.parcels.as_ptr();
        for pair in &self.pairs {
            // SAFETY: `pair.b < pair.a < n == rows.len() == self.parcels.len()`;
            // `ra` and `rb` are disjoint, and `parcels_ptr` is read-only here.
            let (ra, rb, va, vb) = unsafe {
                (
                    &mut *rows_ptr.add(pair.a),
                    &mut *rows_ptr.add(pair.b),
                    (*parcels_ptr.add(pair.a)).velocity,
                    (*parcels_ptr.add(pair.b)).velocity,
                )
            };
            let distance = ra.predicted.distance(rb.predicted) * inv_spacing;
            let tension = (5. * (distance - 0.8)).clamp(-1., 1.);
            // Bound the sum of viscosity weights even in a compressed jet.
            // Both endpoints use the same divisor to conserve momentum.
            let density = ra.density.max(rb.density).max(1.);
            let dv = (vb - va) * (pair.weight * viscosity / density)
                + pair.gradient * (cohesion_dt * tension);
            ra.sum += dv;
            rb.sum -= dv;
        }
        for (p, s) in self.parcels.iter_mut().zip(rows) {
            p.velocity += s.sum;
        }
    }
}
