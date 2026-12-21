//! Unbounded 3D spatial hash broadphase using compact counting-sort CSR layout,
//! 14-cell half-neighborhood traversal, pure-bucket collision bypass, and SIMD
//! (`NEON` / `SSE2` / `AVX2`) squared-distance filtering.
//!
//! Designed for dense chains, cloth, coils, and arbitrary world coordinates with
//! zero fixed-domain bounds, zero pair capacity limits, and zero steady-state
//! heap allocations.

use glam::{Vec3, Vec3A};
use std::ops::Range;

/// 13 forward half-shell neighbor offsets in 3D (`(dz, dy, dx) > (0, 0, 0)`).
/// Combined with self-cell `b > a`, every unordered pair `(i, j)` in adjacent
/// cells is visited strictly once.
pub const FORWARD_OFFSETS: [[i32; 3]; 13] = [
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

/// Pure/mixed state of a hash bucket to skip cell-coordinate checks in >99% of buckets.
pub const BUCKET_EMPTY: u8 = 0;
pub const BUCKET_PURE: u8 = 1;
pub const BUCKET_MIXED: u8 = 2;

#[inline]
pub fn hash_cell(x: i32, y: i32, z: i32, mask: usize) -> usize {
    let h = (x as u32).wrapping_mul(73_856_093)
        ^ (y as u32).wrapping_mul(19_349_663)
        ^ (z as u32).wrapping_mul(83_492_791);
    (h as usize) & mask
}

/// Reusable unbounded 3D CSR spatial hash for zero-allocation proximity queries.
#[derive(Debug, Default)]
pub struct SpatialHash3D {
    pub cell_size: f32,
    pub inv_cell_size: f32,
    pub mask: usize,
    pub counts: Vec<u32>,
    pub starts: Vec<u32>,
    pub ends: Vec<u32>,
    pub state: Vec<u8>,
    pub bucket_cell: Vec<[i32; 3]>,
    pub non_empty: Vec<u32>,
    pub in_bucket: Vec<u32>,
    pub in_cx: Vec<i32>,
    pub in_cy: Vec<i32>,
    pub in_cz: Vec<i32>,
    pub sx: Vec<f32>,
    pub sy: Vec<f32>,
    pub sz: Vec<f32>,
    pub scx: Vec<i32>,
    pub scy: Vec<i32>,
    pub scz: Vec<i32>,
    pub sorig: Vec<u32>,
}

impl SpatialHash3D {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(particles: usize) -> Self {
        let mut h = Self::default();
        h.reserve(particles);
        h
    }

    pub fn reserve(&mut self, particles: usize) {
        let table = (particles.max(8) * 2).next_power_of_two();
        if self.counts.len() < table {
            self.counts.resize(table, 0);
            self.starts.resize(table, 0);
            self.ends.resize(table, 0);
            self.state.resize(table, BUCKET_EMPTY);
            self.bucket_cell.resize(table, [0; 3]);
            self.mask = table - 1;
        }
        self.non_empty
            .reserve(particles.saturating_sub(self.non_empty.len()));
        for v in [&mut self.in_bucket, &mut self.sorig] {
            v.reserve(particles.saturating_sub(v.len()));
        }
        for v in [
            &mut self.in_cx,
            &mut self.in_cy,
            &mut self.in_cz,
            &mut self.scx,
            &mut self.scy,
            &mut self.scz,
        ] {
            v.reserve(particles.saturating_sub(v.len()));
        }
        for v in [&mut self.sx, &mut self.sy, &mut self.sz] {
            v.reserve(particles.saturating_sub(v.len()));
        }
    }

    #[inline]
    pub fn prepare_table(&mut self, n: usize, cell_size: f32) -> bool {
        if n == 0 || !cell_size.is_finite() || cell_size <= 0. {
            return false;
        }
        self.cell_size = cell_size;
        self.inv_cell_size = cell_size.recip();
        let needed = (n.max(8) * 2).next_power_of_two();
        if self.counts.len() < needed {
            self.counts.clear();
            self.counts.resize(needed, 0);
            self.starts.clear();
            self.starts.resize(needed, 0);
            self.ends.clear();
            self.ends.resize(needed, 0);
            self.state.clear();
            self.state.resize(needed, BUCKET_EMPTY);
            self.bucket_cell.clear();
            self.bucket_cell.resize(needed, [0; 3]);
            self.non_empty.clear();
            self.mask = needed - 1;
        } else {
            for &b in &self.non_empty {
                let idx = b as usize;
                // SAFETY: Every index pushed into `non_empty` is `< self.counts.len()`.
                unsafe {
                    *self.counts.get_unchecked_mut(idx) = 0;
                    *self.starts.get_unchecked_mut(idx) = 0;
                    *self.ends.get_unchecked_mut(idx) = 0;
                    *self.state.get_unchecked_mut(idx) = BUCKET_EMPTY;
                }
            }
            self.non_empty.clear();
            self.mask = self.counts.len() - 1;
        }
        self.in_bucket.resize(n, 0);
        self.in_cx.resize(n, 0);
        self.in_cy.resize(n, 0);
        self.in_cz.resize(n, 0);
        self.sx.resize(n, 0.);
        self.sy.resize(n, 0.);
        self.sz.resize(n, 0.);
        self.scx.resize(n, 0);
        self.scy.resize(n, 0);
        self.scz.resize(n, 0);
        self.sorig.resize(n, 0);
        true
    }

    #[inline]
    pub fn prefix_sum(&mut self) {
        let mut cursor = 0u32;
        for &b in &self.non_empty {
            let h = b as usize;
            // SAFETY: Every `b` in `non_empty` is `< counts.len() == starts.len() == ends.len()`.
            unsafe {
                let c = *self.counts.get_unchecked(h);
                *self.starts.get_unchecked_mut(h) = cursor;
                *self.ends.get_unchecked_mut(h) = cursor;
                cursor += c;
            }
        }
    }

    /// Build the compact CSR structure from `Vec3` positions.
    pub fn build(&mut self, positions: &[Vec3], cell_size: f32) {
        let n = positions.len();
        if !self.prepare_table(n, cell_size) {
            return;
        }
        let inv = self.inv_cell_size;
        let mask = self.mask;
        for (i, &p) in positions.iter().enumerate() {
            let cx = (p.x * inv).floor() as i32;
            let cy = (p.y * inv).floor() as i32;
            let cz = (p.z * inv).floor() as i32;
            let h = hash_cell(cx, cy, cz, mask);
            // SAFETY: `i < n` and `h <= mask < counts.len()`.
            unsafe {
                *self.in_cx.get_unchecked_mut(i) = cx;
                *self.in_cy.get_unchecked_mut(i) = cy;
                *self.in_cz.get_unchecked_mut(i) = cz;
                *self.in_bucket.get_unchecked_mut(i) = h as u32;
                let st = self.state.get_unchecked_mut(h);
                if *st == BUCKET_EMPTY {
                    *st = BUCKET_PURE;
                    *self.bucket_cell.get_unchecked_mut(h) = [cx, cy, cz];
                    self.non_empty.push(h as u32);
                } else if *st == BUCKET_PURE && *self.bucket_cell.get_unchecked(h) != [cx, cy, cz] {
                    *st = BUCKET_MIXED;
                }
                *self.counts.get_unchecked_mut(h) += 1;
            }
        }
        self.prefix_sum();
        for (i, &p) in positions.iter().enumerate() {
            // SAFETY: `i < n`, `h < ends.len()`, and `dst < n` by exact prefix sum.
            unsafe {
                let h = *self.in_bucket.get_unchecked(i) as usize;
                let dst = *self.ends.get_unchecked(h) as usize;
                *self.ends.get_unchecked_mut(h) = (dst + 1) as u32;
                *self.sx.get_unchecked_mut(dst) = p.x;
                *self.sy.get_unchecked_mut(dst) = p.y;
                *self.sz.get_unchecked_mut(dst) = p.z;
                *self.scx.get_unchecked_mut(dst) = *self.in_cx.get_unchecked(i);
                *self.scy.get_unchecked_mut(dst) = *self.in_cy.get_unchecked(i);
                *self.scz.get_unchecked_mut(dst) = *self.in_cz.get_unchecked(i);
                *self.sorig.get_unchecked_mut(dst) = i as u32;
            }
        }
    }

    /// Build the compact CSR structure from `Vec3A` positions.
    pub fn build_a(&mut self, positions: &[Vec3A], cell_size: f32) {
        let n = positions.len();
        if !self.prepare_table(n, cell_size) {
            return;
        }
        let inv = self.inv_cell_size;
        let mask = self.mask;
        for (i, &p) in positions.iter().enumerate() {
            let cx = (p.x * inv).floor() as i32;
            let cy = (p.y * inv).floor() as i32;
            let cz = (p.z * inv).floor() as i32;
            let h = hash_cell(cx, cy, cz, mask);
            // SAFETY: `i < n` and `h <= mask < counts.len()`.
            unsafe {
                *self.in_cx.get_unchecked_mut(i) = cx;
                *self.in_cy.get_unchecked_mut(i) = cy;
                *self.in_cz.get_unchecked_mut(i) = cz;
                *self.in_bucket.get_unchecked_mut(i) = h as u32;
                let st = self.state.get_unchecked_mut(h);
                if *st == BUCKET_EMPTY {
                    *st = BUCKET_PURE;
                    *self.bucket_cell.get_unchecked_mut(h) = [cx, cy, cz];
                    self.non_empty.push(h as u32);
                } else if *st == BUCKET_PURE && *self.bucket_cell.get_unchecked(h) != [cx, cy, cz] {
                    *st = BUCKET_MIXED;
                }
                *self.counts.get_unchecked_mut(h) += 1;
            }
        }
        self.prefix_sum();
        for (i, &p) in positions.iter().enumerate() {
            // SAFETY: `i < n`, `h < ends.len()`, and `dst < n`.
            unsafe {
                let h = *self.in_bucket.get_unchecked(i) as usize;
                let dst = *self.ends.get_unchecked(h) as usize;
                *self.ends.get_unchecked_mut(h) = (dst + 1) as u32;
                *self.sx.get_unchecked_mut(dst) = p.x;
                *self.sy.get_unchecked_mut(dst) = p.y;
                *self.sz.get_unchecked_mut(dst) = p.z;
                *self.scx.get_unchecked_mut(dst) = *self.in_cx.get_unchecked(i);
                *self.scy.get_unchecked_mut(dst) = *self.in_cy.get_unchecked(i);
                *self.scz.get_unchecked_mut(dst) = *self.in_cz.get_unchecked(i);
                *self.sorig.get_unchecked_mut(dst) = i as u32;
            }
        }
    }

    /// Visit every unordered pair `(i, j)` with `|positions[i] - positions[j]| < radius`
    /// strictly once. Passes `(i, j, positions[i] - positions[j], dist_sq)`.
    pub fn for_each_pair(
        &mut self,
        positions: &[Vec3],
        radius: f32,
        mut visit: impl FnMut(usize, usize, Vec3, f32),
    ) -> usize {
        if positions.len() < 2 || !radius.is_finite() || radius <= 0. {
            return 0;
        }
        self.build(positions, radius);
        self.visit_built_pairs(radius * radius, |i, j, d, d2| {
            visit(i, j, Vec3::from_array(d), d2);
        })
    }

    /// `Vec3A` variant of [`Self::for_each_pair`].
    pub fn for_each_pair_a(
        &mut self,
        positions: &[Vec3A],
        radius: f32,
        mut visit: impl FnMut(usize, usize, Vec3A, f32),
    ) -> usize {
        if positions.len() < 2 || !radius.is_finite() || radius <= 0. {
            return 0;
        }
        self.build_a(positions, radius);
        self.visit_built_pairs(radius * radius, |i, j, d, d2| {
            visit(i, j, Vec3A::from_array(d), d2);
        })
    }

    /// Query all built particles within `radius` of `point`.
    pub fn query_radius(&self, point: Vec3, radius: f32, mut visit: impl FnMut(usize, Vec3, f32)) {
        if self.sx.is_empty() || !radius.is_finite() || radius <= 0. || self.inv_cell_size <= 0. {
            return;
        }
        let r2 = radius * radius;
        let inv = self.inv_cell_size;
        let mask = self.mask;
        let p = point.to_array();
        let cx = (p[0] * inv).floor() as i32;
        let cy = (p[1] * inv).floor() as i32;
        let cz = (p[2] * inv).floor() as i32;
        let reach = (radius * inv).ceil() as i32;
        for dz in -reach..=reach {
            for dy in -reach..=reach {
                for dx in -reach..=reach {
                    let cell = [
                        cx.wrapping_add(dx),
                        cy.wrapping_add(dy),
                        cz.wrapping_add(dz),
                    ];
                    let h = hash_cell(cell[0], cell[1], cell[2], mask);
                    // SAFETY: `h <= mask < state.len()`.
                    let st = unsafe { *self.state.get_unchecked(h) };
                    if st == BUCKET_EMPTY {
                        continue;
                    }
                    let range = unsafe {
                        *self.starts.get_unchecked(h) as usize..*self.ends.get_unchecked(h) as usize
                    };
                    if st == BUCKET_PURE {
                        if unsafe { *self.bucket_cell.get_unchecked(h) } != cell {
                            continue;
                        }
                        self.scan_pure_range(p, r2, range, |b, d, d2| {
                            let orig = unsafe { *self.sorig.get_unchecked(b) } as usize;
                            visit(orig, Vec3::from_array(d), d2);
                        });
                    } else {
                        self.scan_mixed_range(p, cell, r2, range, |b, d, d2| {
                            let orig = unsafe { *self.sorig.get_unchecked(b) } as usize;
                            visit(orig, Vec3::from_array(d), d2);
                        });
                    }
                }
            }
        }
    }

    /// Core 14-cell half-neighborhood visitor over an already-built CSR hash.
    pub fn visit_built_pairs(
        &self,
        r2: f32,
        mut visit: impl FnMut(usize, usize, [f32; 3], f32),
    ) -> usize {
        let mask = self.mask;
        let mut pairs = 0usize;

        for &b_u32 in &self.non_empty {
            let h = b_u32 as usize;
            // SAFETY: `h < starts.len() == ends.len() == state.len()`.
            let (start, end, st) = unsafe {
                (
                    *self.starts.get_unchecked(h) as usize,
                    *self.ends.get_unchecked(h) as usize,
                    *self.state.get_unchecked(h),
                )
            };
            if st == BUCKET_PURE {
                // SAFETY: `h < bucket_cell.len()`.
                let [cx, cy, cz] = unsafe { *self.bucket_cell.get_unchecked(h) };
                for a in start..end.saturating_sub(1) {
                    // SAFETY: `a < end <= sx.len()`.
                    let (pa, ia) = unsafe {
                        (
                            [
                                *self.sx.get_unchecked(a),
                                *self.sy.get_unchecked(a),
                                *self.sz.get_unchecked(a),
                            ],
                            *self.sorig.get_unchecked(a) as usize,
                        )
                    };
                    self.scan_pure_range(pa, r2, a + 1..end, |b, d, d2| {
                        let ib = unsafe { *self.sorig.get_unchecked(b) as usize };
                        pairs += 1;
                        visit(ia, ib, d, d2);
                    });
                }
                for [ox, oy, oz] in FORWARD_OFFSETS {
                    let ncell = [
                        cx.wrapping_add(ox),
                        cy.wrapping_add(oy),
                        cz.wrapping_add(oz),
                    ];
                    let nh = hash_cell(ncell[0], ncell[1], ncell[2], mask);
                    let nst = unsafe { *self.state.get_unchecked(nh) };
                    if nst == BUCKET_EMPTY {
                        continue;
                    }
                    let nrange = unsafe {
                        *self.starts.get_unchecked(nh) as usize
                            ..*self.ends.get_unchecked(nh) as usize
                    };
                    if nst == BUCKET_PURE {
                        if unsafe { *self.bucket_cell.get_unchecked(nh) } != ncell {
                            continue;
                        }
                        for a in start..end {
                            let (pa, ia) = unsafe {
                                (
                                    [
                                        *self.sx.get_unchecked(a),
                                        *self.sy.get_unchecked(a),
                                        *self.sz.get_unchecked(a),
                                    ],
                                    *self.sorig.get_unchecked(a) as usize,
                                )
                            };
                            self.scan_pure_range(pa, r2, nrange.clone(), |b, d, d2| {
                                let ib = unsafe { *self.sorig.get_unchecked(b) as usize };
                                pairs += 1;
                                visit(ia, ib, d, d2);
                            });
                        }
                    } else {
                        for a in start..end {
                            let (pa, ia) = unsafe {
                                (
                                    [
                                        *self.sx.get_unchecked(a),
                                        *self.sy.get_unchecked(a),
                                        *self.sz.get_unchecked(a),
                                    ],
                                    *self.sorig.get_unchecked(a) as usize,
                                )
                            };
                            self.scan_mixed_range(pa, ncell, r2, nrange.clone(), |b, d, d2| {
                                let ib = unsafe { *self.sorig.get_unchecked(b) as usize };
                                pairs += 1;
                                visit(ia, ib, d, d2);
                            });
                        }
                    }
                }
            } else {
                for a in start..end {
                    let (pa, cell, ia) = unsafe {
                        (
                            [
                                *self.sx.get_unchecked(a),
                                *self.sy.get_unchecked(a),
                                *self.sz.get_unchecked(a),
                            ],
                            [
                                *self.scx.get_unchecked(a),
                                *self.scy.get_unchecked(a),
                                *self.scz.get_unchecked(a),
                            ],
                            *self.sorig.get_unchecked(a) as usize,
                        )
                    };
                    self.scan_mixed_range(pa, cell, r2, a + 1..end, |b, d, d2| {
                        let ib = unsafe { *self.sorig.get_unchecked(b) as usize };
                        pairs += 1;
                        visit(ia, ib, d, d2);
                    });
                    for [ox, oy, oz] in FORWARD_OFFSETS {
                        let ncell = [
                            cell[0].wrapping_add(ox),
                            cell[1].wrapping_add(oy),
                            cell[2].wrapping_add(oz),
                        ];
                        let nh = hash_cell(ncell[0], ncell[1], ncell[2], mask);
                        let nst = unsafe { *self.state.get_unchecked(nh) };
                        if nst == BUCKET_EMPTY {
                            continue;
                        }
                        let nrange = unsafe {
                            *self.starts.get_unchecked(nh) as usize
                                ..*self.ends.get_unchecked(nh) as usize
                        };
                        if nst == BUCKET_PURE {
                            if unsafe { *self.bucket_cell.get_unchecked(nh) } != ncell {
                                continue;
                            }
                            self.scan_pure_range(pa, r2, nrange, |b, d, d2| {
                                let ib = unsafe { *self.sorig.get_unchecked(b) as usize };
                                pairs += 1;
                                visit(ia, ib, d, d2);
                            });
                        } else {
                            self.scan_mixed_range(pa, ncell, r2, nrange, |b, d, d2| {
                                let ib = unsafe { *self.sorig.get_unchecked(b) as usize };
                                pairs += 1;
                                visit(ia, ib, d, d2);
                            });
                        }
                    }
                }
            }
        }
        pairs
    }

    /// SIMD squared-distance scan over a contiguous pure bucket slice `range`.
    #[inline(always)]
    pub fn scan_pure_range(
        &self,
        a: [f32; 3],
        r2: f32,
        range: Range<usize>,
        mut on_hit: impl FnMut(usize, [f32; 3], f32),
    ) {
        let [ax, ay, az] = a;
        let mut b = range.start;
        let end = range.end;
        let sx = self.sx.as_slice();
        let sy = self.sy.as_slice();
        let sz = self.sz.as_slice();

        #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
        {
            use std::arch::aarch64::*;
            // SAFETY: NEON is enabled at compile time; `b + 4 <= end <= sx.len() == sy.len() == sz.len()`.
            unsafe {
                let vax = vdupq_n_f32(ax);
                let vay = vdupq_n_f32(ay);
                let vaz = vdupq_n_f32(az);
                let vr2 = vdupq_n_f32(r2);
                let weights: uint32x4_t = vld1q_u32([1u32, 2, 4, 8].as_ptr());
                let px = sx.as_ptr();
                let py = sy.as_ptr();
                let pz = sz.as_ptr();
                while b + 4 <= end {
                    let dx = vsubq_f32(vax, vld1q_f32(px.add(b)));
                    let dy = vsubq_f32(vay, vld1q_f32(py.add(b)));
                    let dz = vsubq_f32(vaz, vld1q_f32(pz.add(b)));
                    let d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                    let mut mask = vaddvq_u32(vandq_u32(vcltq_f32(d2, vr2), weights));
                    if mask != 0 {
                        let mut adx = [0.0f32; 4];
                        let mut ady = [0.0f32; 4];
                        let mut adz = [0.0f32; 4];
                        let mut ad2 = [0.0f32; 4];
                        vst1q_f32(adx.as_mut_ptr(), dx);
                        vst1q_f32(ady.as_mut_ptr(), dy);
                        vst1q_f32(adz.as_mut_ptr(), dz);
                        vst1q_f32(ad2.as_mut_ptr(), d2);
                        while mask != 0 {
                            let lane = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            on_hit(b + lane, [adx[lane], ady[lane], adz[lane]], ad2[lane]);
                        }
                    }
                    b += 4;
                }
            }
        }

        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "avx2"))]
        {
            use std::arch::x86_64::*;
            // SAFETY: AVX2 is enabled at compile time; `b + 8 <= end <= sx.len() == sy.len() == sz.len()`.
            unsafe {
                let vax = _mm256_set1_ps(ax);
                let vay = _mm256_set1_ps(ay);
                let vaz = _mm256_set1_ps(az);
                let vr2 = _mm256_set1_ps(r2);
                let px = sx.as_ptr();
                let py = sy.as_ptr();
                let pz = sz.as_ptr();
                while b + 8 <= end {
                    let dx = _mm256_sub_ps(vax, _mm256_loadu_ps(px.add(b)));
                    let dy = _mm256_sub_ps(vay, _mm256_loadu_ps(py.add(b)));
                    let dz = _mm256_sub_ps(vaz, _mm256_loadu_ps(pz.add(b)));
                    let d2 = _mm256_add_ps(
                        _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                        _mm256_mul_ps(dz, dz),
                    );
                    let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(d2, vr2)) as u32;
                    if mask != 0 {
                        let mut adx = [0.0f32; 8];
                        let mut ady = [0.0f32; 8];
                        let mut adz = [0.0f32; 8];
                        let mut ad2 = [0.0f32; 8];
                        _mm256_storeu_ps(adx.as_mut_ptr(), dx);
                        _mm256_storeu_ps(ady.as_mut_ptr(), dy);
                        _mm256_storeu_ps(adz.as_mut_ptr(), dz);
                        _mm256_storeu_ps(ad2.as_mut_ptr(), d2);
                        while mask != 0 {
                            let lane = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            on_hit(b + lane, [adx[lane], ady[lane], adz[lane]], ad2[lane]);
                        }
                    }
                    b += 8;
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
            // SAFETY: SSE2 is enabled at compile time; `b + 4 <= end <= sx.len() == sy.len() == sz.len()`.
            unsafe {
                let vax = _mm_set1_ps(ax);
                let vay = _mm_set1_ps(ay);
                let vaz = _mm_set1_ps(az);
                let vr2 = _mm_set1_ps(r2);
                let px = sx.as_ptr();
                let py = sy.as_ptr();
                let pz = sz.as_ptr();
                while b + 4 <= end {
                    let dx = _mm_sub_ps(vax, _mm_loadu_ps(px.add(b)));
                    let dy = _mm_sub_ps(vay, _mm_loadu_ps(py.add(b)));
                    let dz = _mm_sub_ps(vaz, _mm_loadu_ps(pz.add(b)));
                    let d2 = _mm_add_ps(
                        _mm_add_ps(_mm_mul_ps(dx, dx), _mm_mul_ps(dy, dy)),
                        _mm_mul_ps(dz, dz),
                    );
                    let mut mask = _mm_movemask_ps(_mm_cmplt_ps(d2, vr2)) as u32;
                    if mask != 0 {
                        let mut adx = [0.0f32; 4];
                        let mut ady = [0.0f32; 4];
                        let mut adz = [0.0f32; 4];
                        let mut ad2 = [0.0f32; 4];
                        _mm_storeu_ps(adx.as_mut_ptr(), dx);
                        _mm_storeu_ps(ady.as_mut_ptr(), dy);
                        _mm_storeu_ps(adz.as_mut_ptr(), dz);
                        _mm_storeu_ps(ad2.as_mut_ptr(), d2);
                        while mask != 0 {
                            let lane = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            on_hit(b + lane, [adx[lane], ady[lane], adz[lane]], ad2[lane]);
                        }
                    }
                    b += 4;
                }
            }
        }

        while b < end {
            // SAFETY: `b < end <= sx.len() == sy.len() == sz.len()`.
            unsafe {
                let dx = ax - *sx.get_unchecked(b);
                let dy = ay - *sy.get_unchecked(b);
                let dz = az - *sz.get_unchecked(b);
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < r2 {
                    on_hit(b, [dx, dy, dz], d2);
                }
            }
            b += 1;
        }
    }

    /// Cell-checked distance scan for rare hash-collision (`BUCKET_MIXED`) buckets.
    #[inline(always)]
    pub fn scan_mixed_range(
        &self,
        a: [f32; 3],
        cell: [i32; 3],
        r2: f32,
        range: Range<usize>,
        mut on_hit: impl FnMut(usize, [f32; 3], f32),
    ) {
        let [ax, ay, az] = a;
        let [nx, ny, nz] = cell;
        for b in range {
            // SAFETY: `b < end <= all SoA slices`.
            unsafe {
                if *self.scx.get_unchecked(b) != nx
                    || *self.scy.get_unchecked(b) != ny
                    || *self.scz.get_unchecked(b) != nz
                {
                    continue;
                }
                let dx = ax - *self.sx.get_unchecked(b);
                let dy = ay - *self.sy.get_unchecked(b);
                let dz = az - *self.sz.get_unchecked(b);
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < r2 {
                    on_hit(b, [dx, dy, dz], d2);
                }
            }
        }
    }
}
