//! Equal-volume 3D position-based liquid. Lengths in metres, time in seconds.
//! Kernels operate in units of the smoothing radius (twice the rest spacing).
use glam::{IVec3, Vec3};
use std::{f32::consts::PI, ops::Range};

#[derive(Clone, Copy, Debug)]
pub struct Parcel {
    pub position: Vec3,
    /// Velocity at the end of the last step, not the mean over it. Water that lies still reads
    /// about half a step of its weight downwards, 0.08 m/s at 60 Hz, and does not move: leave
    /// room for that in a threshold for foam or sleep.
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
pub const LIQUID_BUCKET_EMPTY: u8 = 0;
pub const LIQUID_BUCKET_PURE: u8 = 1;
pub const LIQUID_BUCKET_MIXED: u8 = 2;

pub const LIQUID_FORWARD_OFFSETS: [[i32; 3]; 13] = [
    [1, 0, 0],
    [-1, 1, 0],
    [0, 1, 0],
    [1, 1, 0],
    [-1, -1, 1],
    [0, -1, 1],
    [1, -1, 1],
    [-1, 0, 1],
    [0, 0, 1],
    [1, 0, 1],
    [-1, 1, 1],
    [0, 1, 1],
    [1, 1, 1],
];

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
    /// Compact CSR spatial hash tables for SIMD 14-cell neighbor discovery (zero per-step alloc).
    pub csr_counts: Vec<u32>,
    pub csr_starts: Vec<u32>,
    pub csr_ends: Vec<u32>,
    pub csr_state: Vec<u8>,
    pub csr_cell: Vec<[i32; 3]>,
    pub csr_non_empty: Vec<u32>,
    pub in_bucket: Vec<u32>,
    pub sx: Vec<f32>,
    pub sy: Vec<f32>,
    pub sz: Vec<f32>,
    pub scx: Vec<i32>,
    pub scy: Vec<i32>,
    pub scz: Vec<i32>,
    pub sorig: Vec<u32>,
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
        let table = (capacity.max(8) * 2).next_power_of_two();
        Some(Self {
            parcels: Vec::with_capacity(capacity),
            scratch: vec![Constraint::default(); capacity],
            buckets: Vec::new(),
            pairs: Vec::with_capacity(pairs),
            spacing,
            iterations: 3,
            viscosity: 0.085,
            cohesion: 6.,
            dropped_pairs: 0,
            csr_counts: vec![0; table],
            csr_starts: vec![0; table],
            csr_ends: vec![0; table],
            csr_state: vec![LIQUID_BUCKET_EMPTY; table],
            csr_cell: vec![[0; 3]; table],
            csr_non_empty: Vec::with_capacity(capacity.min(table)),
            in_bucket: Vec::with_capacity(capacity),
            sx: Vec::with_capacity(capacity),
            sy: Vec::with_capacity(capacity),
            sz: Vec::with_capacity(capacity),
            scx: Vec::with_capacity(capacity),
            scy: Vec::with_capacity(capacity),
            scz: Vec::with_capacity(capacity),
            sorig: Vec::with_capacity(capacity),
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
    /// Empty the bucket tables and give them room for `n` parcels, whatever they held before.
    #[inline(never)]
    pub fn clear_tables(&mut self, n: usize) {
        let needed = (n.max(8) * 2).next_power_of_two();
        let table = self.csr_counts.len();
        let ranges = [self.csr_starts.len(), self.csr_ends.len()];
        let fits =
            ranges == [table; 2] && [self.csr_state.len(), self.csr_cell.len()] == [table; 2];
        if table < needed || !fits {
            self.csr_counts.clear();
            self.csr_counts.resize(needed, 0);
            self.csr_starts.clear();
            self.csr_starts.resize(needed, 0);
            self.csr_ends.clear();
            self.csr_ends.resize(needed, 0);
            self.csr_state.clear();
            self.csr_state.resize(needed, LIQUID_BUCKET_EMPTY);
            self.csr_cell.clear();
            self.csr_cell.resize(needed, [0; 3]);
            self.csr_non_empty.clear();
        } else {
            for &b in &self.csr_non_empty {
                let idx = b as usize;
                if idx >= table {
                    continue;
                }
                // SAFETY: `idx < table`, the length of all five tables.
                unsafe {
                    *self.csr_counts.get_unchecked_mut(idx) = 0;
                    *self.csr_starts.get_unchecked_mut(idx) = 0;
                    *self.csr_ends.get_unchecked_mut(idx) = 0;
                }
            }
            self.csr_non_empty.clear();
            // All of them, and not only the listed ones: from here on a bucket that is not empty
            // is one that Pass 1 has listed, so Pass 4 can trust its range.
            self.csr_state.fill(LIQUID_BUCKET_EMPTY);
        }
    }
    /// Each unordered pair occurs once using compact counting-sort CSR + 14-cell
    /// half-neighborhood + SIMD (`NEON`/`SSE2`/`AVX2`) squared-distance filtering.
    /// Resolve hash collisions by comparing full signed cell coordinates.
    ///
    /// # Panics
    /// If `csr_counts` or `csr_non_empty` were changed so that parcels are missing.
    pub fn neighbors(&mut self) {
        let n = self.parcels.len();
        if self.scratch.len() < n {
            self.scratch.resize(n, Constraint::default());
        }
        self.pairs.clear();
        self.dropped_pairs = 0;
        if n < 2 {
            return;
        }
        self.clear_tables(n);
        let mask = self.csr_counts.len() - 1;
        let h = self.spacing * 2.;
        let h2 = h * h;
        let inv_h = h.recip();
        self.in_bucket.resize(n, 0);
        self.sx.resize(n, 0.);
        self.sy.resize(n, 0.);
        self.sz.resize(n, 0.);
        self.scx.resize(n, 0);
        self.scy.resize(n, 0);
        self.scz.resize(n, 0);
        self.sorig.resize(n, 0);

        // Pass 1: hash, count, track pure/mixed buckets.
        for i in 0..n {
            // SAFETY: `i < n <= scratch.len()`.
            let p = unsafe { self.scratch.get_unchecked(i).predicted };
            let cx = (p.x * inv_h).floor() as i32;
            let cy = (p.y * inv_h).floor() as i32;
            let cz = (p.z * inv_h).floor() as i32;
            let b = Self::bucket(IVec3::new(cx, cy, cz), mask);
            // SAFETY: `i < n`, which `in_bucket` reaches too, and `b <= mask < table`.
            unsafe {
                self.scratch.get_unchecked_mut(i).cell = IVec3::new(cx, cy, cz);
                *self.in_bucket.get_unchecked_mut(i) = b as u32;
                let st = self.csr_state.get_unchecked_mut(b);
                let count = self.csr_counts.get_unchecked_mut(b);
                // By the count, not by the state: Pass 2 then finds every parcel or panics.
                if *count == 0 {
                    *st = LIQUID_BUCKET_PURE;
                    *self.csr_cell.get_unchecked_mut(b) = [cx, cy, cz];
                    self.csr_non_empty.push(b as u32);
                } else if *st == LIQUID_BUCKET_PURE
                    && *self.csr_cell.get_unchecked(b) != [cx, cy, cz]
                {
                    *st = LIQUID_BUCKET_MIXED;
                }
                *count += 1;
            }
        }

        // Pass 2: sparse prefix sum over occupied buckets.
        let mut cursor = 0u32;
        for &b in &self.csr_non_empty {
            let idx = b as usize;
            // SAFETY: Pass 1 has pushed only buckets `<= mask`.
            unsafe {
                let c = *self.csr_counts.get_unchecked(idx);
                *self.csr_starts.get_unchecked_mut(idx) = cursor;
                *self.csr_ends.get_unchecked_mut(idx) = cursor;
                cursor += c;
            }
        }
        // Each listed bucket was counted from zero, so the sum is `n` only if no parcel fell into
        // a bucket that is not listed. Then the ranges split `0..n` without gaps.
        assert!(
            cursor as usize == n,
            "the buckets of a liquid do not hold its parcels"
        );

        // Pass 3: scatter to cache-contiguous SoA arrays.
        for i in 0..n {
            // SAFETY: `i < n`, `b <= mask`, and `dst` runs through the range of its bucket in
            // `0..n`, the length of all sorted arrays.
            unsafe {
                let b = *self.in_bucket.get_unchecked(i) as usize;
                let dst = *self.csr_ends.get_unchecked(b) as usize;
                *self.csr_ends.get_unchecked_mut(b) = (dst + 1) as u32;
                let s = self.scratch.get_unchecked(i);
                *self.sx.get_unchecked_mut(dst) = s.predicted.x;
                *self.sy.get_unchecked_mut(dst) = s.predicted.y;
                *self.sz.get_unchecked_mut(dst) = s.predicted.z;
                *self.scx.get_unchecked_mut(dst) = s.cell.x;
                *self.scy.get_unchecked_mut(dst) = s.cell.y;
                *self.scz.get_unchecked_mut(dst) = s.cell.z;
                *self.sorig.get_unchecked_mut(dst) = i as u32;
            }
        }

        // SAFETY: the passes above have just filled the tables with this `mask`.
        unsafe { self.pair_buckets(mask, h2) }
    }

    /// The last pass of [`Self::neighbors`]: pairs of parcels in the same or in adjacent cells.
    /// A function of its own, so that the work on the tables does not cost its loops registers.
    ///
    /// # Safety
    /// The other passes of [`Self::neighbors`] have run with this `mask`, and nothing has changed
    /// the tables or the sorted arrays since.
    #[inline(never)]
    pub unsafe fn pair_buckets(&mut self, mask: usize, h2: f32) {
        // Pass 4: 14-cell half-neighborhood SIMD scan.
        let cap = self.pairs.capacity();
        let pairs_vec = &mut self.pairs;
        let dropped = &mut self.dropped_pairs;
        let mut push_pair = |ia: usize, ib: usize| {
            if pairs_vec.len() == cap {
                *dropped += 1;
                return;
            }
            pairs_vec.push(Pair {
                a: ia,
                b: ib,
                gradient: Vec3::ZERO,
                weight: 0.,
            });
        };

        let sx = self.sx.as_slice();
        let sy = self.sy.as_slice();
        let sz = self.sz.as_slice();
        let scx = self.scx.as_slice();
        let scy = self.scy.as_slice();
        let scz = self.scz.as_slice();
        let sorig = self.sorig.as_slice();

        // SAFETY of the blocks below: `nh <= mask`, as is every listed bucket, and a bucket whose
        // state is not empty is listed. Pass 2 and Pass 3 have split the sorted arrays between the
        // listed ones, so every `a` and `j` is inside of all of these arrays. A parcel never
        // meets itself: two buckets share none, and in its own one a neighbor cell does not match.
        for &b_u32 in &self.csr_non_empty {
            let b_idx = b_u32 as usize;
            let (start, end, st) = unsafe {
                (
                    *self.csr_starts.get_unchecked(b_idx) as usize,
                    *self.csr_ends.get_unchecked(b_idx) as usize,
                    *self.csr_state.get_unchecked(b_idx),
                )
            };
            if st == LIQUID_BUCKET_PURE {
                let [cx, cy, cz] = unsafe { *self.csr_cell.get_unchecked(b_idx) };
                for a in start..end.saturating_sub(1) {
                    let (pa, ia) = unsafe {
                        (
                            [
                                *sx.get_unchecked(a),
                                *sy.get_unchecked(a),
                                *sz.get_unchecked(a),
                            ],
                            *sorig.get_unchecked(a) as usize,
                        )
                    };
                    unsafe {
                        scan_liquid_pure_unchecked(pa, h2, a + 1..end, sx, sy, sz, |j| {
                            let ib = *sorig.get_unchecked(j) as usize;
                            push_pair(ia, ib);
                        });
                    }
                }
                for [ox, oy, oz] in LIQUID_FORWARD_OFFSETS {
                    let nc = [
                        cx.wrapping_add(ox),
                        cy.wrapping_add(oy),
                        cz.wrapping_add(oz),
                    ];
                    let nh = Self::bucket(IVec3::from_array(nc), mask);
                    let nst = unsafe { *self.csr_state.get_unchecked(nh) };
                    if nst == LIQUID_BUCKET_EMPTY {
                        continue;
                    }
                    let nstart = unsafe { *self.csr_starts.get_unchecked(nh) } as usize;
                    let nend = unsafe { *self.csr_ends.get_unchecked(nh) } as usize;
                    if nst == LIQUID_BUCKET_PURE {
                        if unsafe { *self.csr_cell.get_unchecked(nh) } != nc {
                            continue;
                        }
                        for a in start..end {
                            let (pa, ia) = unsafe {
                                (
                                    [
                                        *sx.get_unchecked(a),
                                        *sy.get_unchecked(a),
                                        *sz.get_unchecked(a),
                                    ],
                                    *sorig.get_unchecked(a) as usize,
                                )
                            };
                            unsafe {
                                scan_liquid_pure_unchecked(pa, h2, nstart..nend, sx, sy, sz, |j| {
                                    let ib = *sorig.get_unchecked(j) as usize;
                                    push_pair(ia, ib);
                                });
                            }
                        }
                    } else {
                        for a in start..end {
                            let (pa, ia) = unsafe {
                                (
                                    [
                                        *sx.get_unchecked(a),
                                        *sy.get_unchecked(a),
                                        *sz.get_unchecked(a),
                                    ],
                                    *sorig.get_unchecked(a) as usize,
                                )
                            };
                            for j in nstart..nend {
                                unsafe {
                                    if *scx.get_unchecked(j) != nc[0]
                                        || *scy.get_unchecked(j) != nc[1]
                                        || *scz.get_unchecked(j) != nc[2]
                                    {
                                        continue;
                                    }
                                    let dx = pa[0] - *sx.get_unchecked(j);
                                    let dy = pa[1] - *sy.get_unchecked(j);
                                    let dz = pa[2] - *sz.get_unchecked(j);
                                    if dx * dx + dy * dy + dz * dz < h2 {
                                        push_pair(ia, *sorig.get_unchecked(j) as usize);
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                for a in start..end {
                    let (pa, cell, ia) = unsafe {
                        (
                            [
                                *sx.get_unchecked(a),
                                *sy.get_unchecked(a),
                                *sz.get_unchecked(a),
                            ],
                            [
                                *scx.get_unchecked(a),
                                *scy.get_unchecked(a),
                                *scz.get_unchecked(a),
                            ],
                            *sorig.get_unchecked(a) as usize,
                        )
                    };
                    for j in a + 1..end {
                        unsafe {
                            if *scx.get_unchecked(j) != cell[0]
                                || *scy.get_unchecked(j) != cell[1]
                                || *scz.get_unchecked(j) != cell[2]
                            {
                                continue;
                            }
                            let dx = pa[0] - *sx.get_unchecked(j);
                            let dy = pa[1] - *sy.get_unchecked(j);
                            let dz = pa[2] - *sz.get_unchecked(j);
                            if dx * dx + dy * dy + dz * dz < h2 {
                                push_pair(ia, *sorig.get_unchecked(j) as usize);
                            }
                        }
                    }
                    for [ox, oy, oz] in LIQUID_FORWARD_OFFSETS {
                        let nc = [
                            cell[0].wrapping_add(ox),
                            cell[1].wrapping_add(oy),
                            cell[2].wrapping_add(oz),
                        ];
                        let nh = Self::bucket(IVec3::from_array(nc), mask);
                        let nst = unsafe { *self.csr_state.get_unchecked(nh) };
                        if nst == LIQUID_BUCKET_EMPTY {
                            continue;
                        }
                        let nstart = unsafe { *self.csr_starts.get_unchecked(nh) } as usize;
                        let nend = unsafe { *self.csr_ends.get_unchecked(nh) } as usize;
                        if nst == LIQUID_BUCKET_PURE {
                            if unsafe { *self.csr_cell.get_unchecked(nh) } != nc {
                                continue;
                            }
                            unsafe {
                                scan_liquid_pure_unchecked(pa, h2, nstart..nend, sx, sy, sz, |j| {
                                    let ib = *sorig.get_unchecked(j) as usize;
                                    push_pair(ia, ib);
                                });
                            }
                        } else {
                            for j in nstart..nend {
                                unsafe {
                                    if *scx.get_unchecked(j) != nc[0]
                                        || *scy.get_unchecked(j) != nc[1]
                                        || *scz.get_unchecked(j) != nc[2]
                                    {
                                        continue;
                                    }
                                    let dx = pa[0] - *sx.get_unchecked(j);
                                    let dy = pa[1] - *sy.get_unchecked(j);
                                    let dz = pa[2] - *sz.get_unchecked(j);
                                    if dx * dx + dy * dy + dz * dz < h2 {
                                        push_pair(ia, *sorig.get_unchecked(j) as usize);
                                    }
                                }
                            }
                        }
                    }
                }
            }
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
    ///
    /// Deep water of small parcels wants a small `dt`, as pressure climbs a few layers in a step.
    /// Eight layers stand 14 % lower at `0.6 * spacing / (g * depth).sqrt()` than at a fine step,
    /// and 30 % lower without the 0.6.
    pub fn step(&mut self, dt: f32, acceleration: impl Fn(Vec3) -> Vec3) {
        self.step_with_parcel(dt, |p| acceleration(p.position));
    }
    /// One fixed substep with a per-parcel acceleration callback evaluated once,
    /// in the middle of the step: `position` is half a step ahead. Exposes stable
    /// `tag`, `position` and `velocity` without a separate pass or dependence on
    /// storage order.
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
        // Half of the path before the push and half after it: a throw lands on its parabola at any
        // `dt`, and a field that pulls back, like a spring or a planet, adds no energy.
        let half = 0.5 * dt;
        for (p, s) in self.parcels.iter_mut().zip(&mut self.scratch[..n]) {
            p.position += p.velocity * half;
            p.velocity += acceleration(p) * dt;
            s.predicted = p.position + p.velocity * half;
        }
        self.neighbors();
        let rows = &mut self.scratch[..n];
        // Poly6 density and spiky gradient, with rest volume / h³ = 1/8.
        const POLY: f32 = 315. / (64. * PI * 8.);
        const SPIKY: f32 = 45. / (PI * 8.);
        for _ in 0..self.iterations {
            for row in &mut *rows {
                row.sum = Vec3::ZERO;
                row.density = POLY;
                row.norm = 0.;
            }
            // Taken anew for each pass over the pairs: a loop over `rows` ends the life of a pointer
            // from before it.
            let rows_ptr = rows.as_mut_ptr();
            for pair in &mut self.pairs {
                // SAFETY: `self.neighbors()` just populated `self.pairs` with
                // `pair.a != pair.b`, both below `n == rows.len()`, so both
                // indices are in bounds and never alias.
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
            let rows_ptr = rows.as_mut_ptr();
            for pair in &self.pairs {
                // SAFETY: `pair.a != pair.b`, both below `n == rows.len()`, disjoint slots.
                let (ra, rb) = unsafe { (&mut *rows_ptr.add(pair.a), &mut *rows_ptr.add(pair.b)) };
                let dp = pair.gradient * ((ra.lambda + rb.lambda) * h);
                ra.sum += dp;
                rb.sum -= dp;
            }
            limit_pushes(rows, h);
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
        let rows_ptr = rows.as_mut_ptr();
        let parcels_ptr = self.parcels.as_ptr();
        for pair in &self.pairs {
            // SAFETY: `pair.a != pair.b`, both below `n == rows.len() == self.parcels.len()`;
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

/// Shorten the pushes of a pass, `Constraint::sum`, to `most`.
///
/// Parcels in one point, as a clamp into the corner of a box leaves them, have no gradient between
/// them to bound the push. None is worth more than the kernel is wide: past that the neighbours
/// that pushed are gone. Not inlined: inside the loop that moves the parcels it cost the step 1.7 %,
/// on its own 0.4 %.
#[inline(never)]
pub fn limit_pushes(rows: &mut [Constraint], most: f32) {
    for row in rows {
        let push = row.sum.length_squared();
        if push > most * most {
            row.sum *= most / push.sqrt();
        }
    }
}

/// SIMD (`NEON` / `AVX2` / `SSE2`) squared-distance scan over a contiguous pure bucket slice.
///
/// # Panics
/// If `range` is not inside of `sx`, `sy` and `sz`.
#[inline]
pub fn scan_liquid_pure(
    a: [f32; 3],
    h2: f32,
    range: Range<usize>,
    sx: &[f32],
    sy: &[f32],
    sz: &[f32],
    on_hit: impl FnMut(usize),
) {
    let len = sx.len().min(sy.len()).min(sz.len());
    assert!(
        range.start <= range.end && range.end <= len,
        "a range is not inside of the parcels"
    );
    // SAFETY: checked above.
    unsafe { scan_liquid_pure_unchecked(a, h2, range, sx, sy, sz, on_hit) }
}

/// [`scan_liquid_pure`] without the check.
///
/// # Safety
/// `range.start <= range.end`, and `range.end` does not pass the end of `sx`, `sy` and `sz`.
#[inline(always)]
pub unsafe fn scan_liquid_pure_unchecked(
    a: [f32; 3],
    h2: f32,
    range: Range<usize>,
    sx: &[f32],
    sy: &[f32],
    sz: &[f32],
    mut on_hit: impl FnMut(usize),
) {
    let len = sx.len().min(sy.len()).min(sz.len());
    assert!(
        range.start <= range.end && range.end <= len,
        "liquid scan exceeds its position slices"
    );
    let [ax, ay, az] = a;
    let mut j = range.start;
    let end = range.end;

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON enabled; `j + 4 <= end <= sx.len() == sy.len() == sz.len()`.
        unsafe {
            let vax = vdupq_n_f32(ax);
            let vay = vdupq_n_f32(ay);
            let vaz = vdupq_n_f32(az);
            let vh2 = vdupq_n_f32(h2);
            let weights = vld1q_u32([1u32, 2, 4, 8].as_ptr());
            let px = sx.as_ptr();
            let py = sy.as_ptr();
            let pz = sz.as_ptr();
            while j + 4 <= end {
                let dx = vsubq_f32(vax, vld1q_f32(px.add(j)));
                let dy = vsubq_f32(vay, vld1q_f32(py.add(j)));
                let dz = vsubq_f32(vaz, vld1q_f32(pz.add(j)));
                let d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                let mut mask = vaddvq_u32(vandq_u32(vcltq_f32(d2, vh2), weights));
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    on_hit(j + lane);
                }
                j += 4;
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::*;
        // SAFETY: AVX2 enabled; `j + 8 <= end <= sx.len() == sy.len() == sz.len()`.
        unsafe {
            let vax = _mm256_set1_ps(ax);
            let vay = _mm256_set1_ps(ay);
            let vaz = _mm256_set1_ps(az);
            let vh2 = _mm256_set1_ps(h2);
            let px = sx.as_ptr();
            let py = sy.as_ptr();
            let pz = sz.as_ptr();
            while j + 8 <= end {
                let dx = _mm256_sub_ps(vax, _mm256_loadu_ps(px.add(j)));
                let dy = _mm256_sub_ps(vay, _mm256_loadu_ps(py.add(j)));
                let dz = _mm256_sub_ps(vaz, _mm256_loadu_ps(pz.add(j)));
                let d2 = _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                    _mm256_mul_ps(dz, dz),
                );
                let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(d2, vh2)) as u32;
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    on_hit(j + lane);
                }
                j += 8;
            }
        }
    }

    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        target_feature = "sse2",
        not(target_feature = "avx2")
    ))]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 enabled; `j + 4 <= end <= sx.len() == sy.len() == sz.len()`.
        unsafe {
            let vax = _mm_set1_ps(ax);
            let vay = _mm_set1_ps(ay);
            let vaz = _mm_set1_ps(az);
            let vh2 = _mm_set1_ps(h2);
            let px = sx.as_ptr();
            let py = sy.as_ptr();
            let pz = sz.as_ptr();
            while j + 4 <= end {
                let dx = _mm_sub_ps(vax, _mm_loadu_ps(px.add(j)));
                let dy = _mm_sub_ps(vay, _mm_loadu_ps(py.add(j)));
                let dz = _mm_sub_ps(vaz, _mm_loadu_ps(pz.add(j)));
                let d2 = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)),
                    _mm_mul_ps(dz, dz),
                );
                let mut mask = _mm_movemask_ps(_mm_cmplt_ps(d2, vh2)) as u32;
                while mask != 0 {
                    let lane = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    on_hit(j + lane);
                }
                j += 4;
            }
        }
    }

    while j < end {
        // SAFETY: `j < end <= sx.len() == sy.len() == sz.len()`.
        unsafe {
            let dx = ax - *sx.get_unchecked(j);
            let dy = ay - *sy.get_unchecked(j);
            let dz = az - *sz.get_unchecked(j);
            if dx * dx + dy * dy + dz * dz < h2 {
                on_hit(j);
            }
        }
        j += 1;
    }
}
