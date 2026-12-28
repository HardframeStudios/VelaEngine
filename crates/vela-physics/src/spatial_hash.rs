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

/// Vectorized coordinate flooring + Teschner cell hashing for `Vec3A` positions.
///
/// # Panics
/// If an output slice is shorter than `positions`.
#[inline]
pub fn hash_positions_a(
    positions: &[Vec3A],
    inv_cell: f32,
    mask: usize,
    out_cx: &mut [i32],
    out_cy: &mut [i32],
    out_cz: &mut [i32],
    out_bucket: &mut [u32],
) {
    let n = positions.len();
    assert!(
        out_cx.len() >= n && out_cy.len() >= n && out_cz.len() >= n && out_bucket.len() >= n,
        "each output slice needs room for {n} positions"
    );
    let mut i = 0usize;

    #[cfg(all(feature = "simd", target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n` keeps all loads/stores in bounds,
        // and `Vec3A` is 16-byte aligned with 4 `f32` lanes.
        unsafe {
            let vinv = vdupq_n_f32(inv_cell);
            let vp1 = vdupq_n_u32(73_856_093);
            let vp2 = vdupq_n_u32(19_349_663);
            let vp3 = vdupq_n_u32(83_492_791);
            let vmask = vdupq_n_u32(mask as u32);
            let p_ptr = positions.as_ptr();
            let cx_ptr = out_cx.as_mut_ptr();
            let cy_ptr = out_cy.as_mut_ptr();
            let cz_ptr = out_cz.as_mut_ptr();
            let b_ptr = out_bucket.as_mut_ptr();
            while i + 4 <= n {
                let p0 = vld1q_f32(p_ptr.add(i).cast());
                let p1 = vld1q_f32(p_ptr.add(i + 1).cast());
                let p2 = vld1q_f32(p_ptr.add(i + 2).cast());
                let p3 = vld1q_f32(p_ptr.add(i + 3).cast());
                let c0 = vcvtq_s32_f32(vrndmq_f32(vmulq_f32(p0, vinv)));
                let c1 = vcvtq_s32_f32(vrndmq_f32(vmulq_f32(p1, vinv)));
                let c2 = vcvtq_s32_f32(vrndmq_f32(vmulq_f32(p2, vinv)));
                let c3 = vcvtq_s32_f32(vrndmq_f32(vmulq_f32(p3, vinv)));
                let t0 = vzip1q_s32(c0, c2);
                let t1 = vzip2q_s32(c0, c2);
                let t2 = vzip1q_s32(c1, c3);
                let t3 = vzip2q_s32(c1, c3);
                let xs = vzip1q_s32(t0, t2);
                let ys = vzip2q_s32(t0, t2);
                let zs = vzip1q_s32(t1, t3);
                vst1q_s32(cx_ptr.add(i), xs);
                vst1q_s32(cy_ptr.add(i), ys);
                vst1q_s32(cz_ptr.add(i), zs);
                let h = vandq_u32(
                    veorq_u32(
                        veorq_u32(
                            vmulq_u32(vreinterpretq_u32_s32(xs), vp1),
                            vmulq_u32(vreinterpretq_u32_s32(ys), vp2),
                        ),
                        vmulq_u32(vreinterpretq_u32_s32(zs), vp3),
                    ),
                    vmask,
                );
                vst1q_u32(b_ptr.add(i), h);
                i += 4;
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse4.1"))]
    {
        use core::arch::x86_64::*;
        // SAFETY: SSE4.1 is enabled via cfg; `i + 4 <= n` keeps all loads/stores in bounds.
        unsafe {
            let vinv = _mm_set1_ps(inv_cell);
            let vp1 = _mm_set1_epi32(73_856_093_u32 as i32);
            let vp2 = _mm_set1_epi32(19_349_663_u32 as i32);
            let vp3 = _mm_set1_epi32(83_492_791_u32 as i32);
            let vmask = _mm_set1_epi32(mask as u32 as i32);
            let p_ptr = positions.as_ptr();
            let cx_ptr = out_cx.as_mut_ptr();
            let cy_ptr = out_cy.as_mut_ptr();
            let cz_ptr = out_cz.as_mut_ptr();
            let b_ptr = out_bucket.as_mut_ptr();
            while i + 4 <= n {
                let p0 = _mm_loadu_ps(p_ptr.add(i).cast());
                let p1 = _mm_loadu_ps(p_ptr.add(i + 1).cast());
                let p2 = _mm_loadu_ps(p_ptr.add(i + 2).cast());
                let p3 = _mm_loadu_ps(p_ptr.add(i + 3).cast());
                let c0 = _mm_cvtps_epi32(_mm_floor_ps(_mm_mul_ps(p0, vinv)));
                let c1 = _mm_cvtps_epi32(_mm_floor_ps(_mm_mul_ps(p1, vinv)));
                let c2 = _mm_cvtps_epi32(_mm_floor_ps(_mm_mul_ps(p2, vinv)));
                let c3 = _mm_cvtps_epi32(_mm_floor_ps(_mm_mul_ps(p3, vinv)));
                let t0 = _mm_unpacklo_epi32(c0, c2);
                let t1 = _mm_unpackhi_epi32(c0, c2);
                let t2 = _mm_unpacklo_epi32(c1, c3);
                let t3 = _mm_unpackhi_epi32(c1, c3);
                let xs = _mm_unpacklo_epi32(t0, t2);
                let ys = _mm_unpackhi_epi32(t0, t2);
                let zs = _mm_unpacklo_epi32(t1, t3);
                _mm_storeu_si128(cx_ptr.add(i).cast(), xs);
                _mm_storeu_si128(cy_ptr.add(i).cast(), ys);
                _mm_storeu_si128(cz_ptr.add(i).cast(), zs);
                let h = _mm_and_si128(
                    _mm_xor_si128(
                        _mm_xor_si128(_mm_mullo_epi32(xs, vp1), _mm_mullo_epi32(ys, vp2)),
                        _mm_mullo_epi32(zs, vp3),
                    ),
                    vmask,
                );
                _mm_storeu_si128(b_ptr.add(i).cast(), h);
                i += 4;
            }
        }
    }

    #[cfg(all(
        feature = "simd",
        target_arch = "x86_64",
        target_feature = "sse2",
        not(target_feature = "sse4.1")
    ))]
    {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is guaranteed on x86_64; `i + 4 <= n` keeps all loads/stores in bounds.
        unsafe {
            let floor_i32 = |v: __m128| -> __m128i {
                let t = _mm_cvttps_epi32(v);
                let f = _mm_cvtepi32_ps(t);
                // `f > v` gives 0xFFFFFFFF (-1 in i32) for negative non-integers; adding adjusts to floor.
                _mm_add_epi32(t, _mm_castps_si128(_mm_cmpgt_ps(f, v)))
            };
            let mullo_i32 = |a: __m128i, b: __m128i| -> __m128i {
                let even = _mm_mul_epu32(a, b);
                let odd = _mm_mul_epu32(_mm_srli_si128(a, 4), _mm_srli_si128(b, 4));
                _mm_unpacklo_epi32(
                    _mm_shuffle_epi32(even, 0b00_00_10_00),
                    _mm_shuffle_epi32(odd, 0b00_00_10_00),
                )
            };
            let vinv = _mm_set1_ps(inv_cell);
            let vp1 = _mm_set1_epi32(73_856_093_u32 as i32);
            let vp2 = _mm_set1_epi32(19_349_663_u32 as i32);
            let vp3 = _mm_set1_epi32(83_492_791_u32 as i32);
            let vmask = _mm_set1_epi32(mask as u32 as i32);
            let p_ptr = positions.as_ptr();
            let cx_ptr = out_cx.as_mut_ptr();
            let cy_ptr = out_cy.as_mut_ptr();
            let cz_ptr = out_cz.as_mut_ptr();
            let b_ptr = out_bucket.as_mut_ptr();
            while i + 4 <= n {
                let p0 = _mm_loadu_ps(p_ptr.add(i).cast());
                let p1 = _mm_loadu_ps(p_ptr.add(i + 1).cast());
                let p2 = _mm_loadu_ps(p_ptr.add(i + 2).cast());
                let p3 = _mm_loadu_ps(p_ptr.add(i + 3).cast());
                let c0 = floor_i32(_mm_mul_ps(p0, vinv));
                let c1 = floor_i32(_mm_mul_ps(p1, vinv));
                let c2 = floor_i32(_mm_mul_ps(p2, vinv));
                let c3 = floor_i32(_mm_mul_ps(p3, vinv));
                let t0 = _mm_unpacklo_epi32(c0, c2);
                let t1 = _mm_unpackhi_epi32(c0, c2);
                let t2 = _mm_unpacklo_epi32(c1, c3);
                let t3 = _mm_unpackhi_epi32(c1, c3);
                let xs = _mm_unpacklo_epi32(t0, t2);
                let ys = _mm_unpackhi_epi32(t0, t2);
                let zs = _mm_unpacklo_epi32(t1, t3);
                _mm_storeu_si128(cx_ptr.add(i).cast(), xs);
                _mm_storeu_si128(cy_ptr.add(i).cast(), ys);
                _mm_storeu_si128(cz_ptr.add(i).cast(), zs);
                let h = _mm_and_si128(
                    _mm_xor_si128(
                        _mm_xor_si128(mullo_i32(xs, vp1), mullo_i32(ys, vp2)),
                        mullo_i32(zs, vp3),
                    ),
                    vmask,
                );
                _mm_storeu_si128(b_ptr.add(i).cast(), h);
                i += 4;
            }
        }
    }

    while i < n {
        // SAFETY: `i < n` and all output slices have length >= `n`.
        unsafe {
            let p = *positions.get_unchecked(i);
            let cx = (p.x * inv_cell).floor() as i32;
            let cy = (p.y * inv_cell).floor() as i32;
            let cz = (p.z * inv_cell).floor() as i32;
            *out_cx.get_unchecked_mut(i) = cx;
            *out_cy.get_unchecked_mut(i) = cy;
            *out_cz.get_unchecked_mut(i) = cz;
            *out_bucket.get_unchecked_mut(i) = hash_cell(cx, cy, cz, mask) as u32;
        }
        i += 1;
    }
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
        let table = self.counts.len();
        // The fields are public: start over if the tables no longer match.
        let whole = self.starts.len() == table
            && self.ends.len() == table
            && self.state.len() == table
            && self.bucket_cell.len() == table;
        if table < needed || !whole {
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
                if idx >= table {
                    continue;
                }
                // SAFETY: `idx < table`, the length of all four.
                unsafe {
                    *self.counts.get_unchecked_mut(idx) = 0;
                    *self.starts.get_unchecked_mut(idx) = 0;
                    *self.ends.get_unchecked_mut(idx) = 0;
                    *self.state.get_unchecked_mut(idx) = BUCKET_EMPTY;
                }
            }
            self.non_empty.clear();
            self.mask = table - 1;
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
            self.starts[h] = cursor;
            self.ends[h] = cursor;
            cursor += self.counts[h];
        }
    }

    /// Build the compact CSR structure from `Vec3` positions.
    pub fn build(&mut self, positions: &[Vec3], cell_size: f32) {
        if !self.prepare_table(positions.len(), cell_size) {
            return;
        }
        let inv = self.inv_cell_size;
        let xy = self.in_cx.iter_mut().zip(&mut self.in_cy);
        let cells = xy.zip(&mut self.in_cz).zip(&mut self.in_bucket);
        for ((((x, y), z), h), &p) in cells.zip(positions) {
            *x = (p.x * inv).floor() as i32;
            *y = (p.y * inv).floor() as i32;
            *z = (p.z * inv).floor() as i32;
            *h = hash_cell(*x, *y, *z, self.mask) as u32;
        }
        self.place(positions.iter().map(|p| p.to_array()));
    }

    /// Build the compact CSR structure from `Vec3A` positions.
    pub fn build_a(&mut self, positions: &[Vec3A], cell_size: f32) {
        if !self.prepare_table(positions.len(), cell_size) {
            return;
        }
        hash_positions_a(
            positions,
            self.inv_cell_size,
            self.mask,
            &mut self.in_cx,
            &mut self.in_cy,
            &mut self.in_cz,
            &mut self.in_bucket,
        );
        self.place(positions.iter().map(|p| p.to_array()));
    }

    /// Sort the positions, whose cells and buckets are in the `in_*` arrays, into empty tables.
    ///
    /// # Panics
    /// If the tables or arrays do not match the positions.
    #[inline]
    pub fn place(&mut self, positions: impl ExactSizeIterator<Item = [f32; 3]>) {
        let n = positions.len();
        let cells = self.in_cx.len().min(self.in_cy.len()).min(self.in_cz.len());
        let room = cells.min(self.in_bucket.len()).min(self.sorted_len());
        assert!(n <= room, "a hash has no room for its particles");
        let states = self.state.len().min(self.bucket_cell.len());
        let table = self.counts.len().min(states);
        for i in 0..n {
            // SAFETY: `i < n`, which all `in_*` arrays reach, and `h < table` is checked.
            unsafe {
                let cx = *self.in_cx.get_unchecked(i);
                let cy = *self.in_cy.get_unchecked(i);
                let cz = *self.in_cz.get_unchecked(i);
                let h = *self.in_bucket.get_unchecked(i) as usize;
                assert!(h < table, "a hash has no such bucket");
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
        let ends = self.ends.as_mut_slice();
        for (i, p) in positions.take(n).enumerate() {
            // SAFETY: `i < n`, and `dst < n` is checked: a count that was changed from outside
            // would move it. All arrays reach `n`.
            unsafe {
                let end = &mut ends[*self.in_bucket.get_unchecked(i) as usize];
                let dst = *end as usize;
                assert!(dst < n, "the counts of a hash do not match its particles");
                *end += 1;
                *self.sx.get_unchecked_mut(dst) = p[0];
                *self.sy.get_unchecked_mut(dst) = p[1];
                *self.sz.get_unchecked_mut(dst) = p[2];
                *self.scx.get_unchecked_mut(dst) = *self.in_cx.get_unchecked(i);
                *self.scy.get_unchecked_mut(dst) = *self.in_cy.get_unchecked(i);
                *self.scz.get_unchecked_mut(dst) = *self.in_cz.get_unchecked(i);
                *self.sorig.get_unchecked_mut(dst) = i as u32;
            }
        }
    }

    /// Visit every unordered pair `(i, j)` with `|positions[i] - positions[j]| < radius`
    /// strictly once. Passes `(i, j, positions[i] - positions[j], dist_sq)`.
    ///
    /// Note: pair order follows hash buckets, not particle indices (`i < j` is not guaranteed);
    /// bonded chain neighbors should be skipped symmetrically via `i.abs_diff(j) == 1`.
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

    /// In-place Gauss-Seidel pair projection over an already-built CSR hash.
    ///
    /// Mirrors [`crate::SphereGrid::project`] for unbounded 3D coordinates without a dense grid:
    /// uses SIMD [`Self::visit_built_pairs`] as broadphase candidate filtering (using `query_radius`,
    /// e.g. `diameter * 1.15` or `diameter`), re-evaluates live `delta = points[i] - points[j]`,
    /// and when `delta.length_squared() < diameter * diameter` applies
    /// `points[i] += push; points[j] -= push;` from `correction(i, j, delta, d2)`.
    ///
    /// Because pairs arrive in hash-bucket order (`i < j` is not guaranteed), `correction` must
    /// skip bonded chain neighbors symmetrically (e.g. `i.abs_diff(j) == 1 && chain_of[i] == chain_of[j]`).
    pub fn project_built(
        &self,
        points: &mut [Vec3A],
        diameter: f32,
        query_radius: f32,
        mut correction: impl FnMut(usize, usize, Vec3A, f32) -> Vec3A,
    ) -> usize {
        if diameter <= 0.
            || !diameter.is_finite()
            || query_radius <= 0.
            || !query_radius.is_finite()
        {
            return 0;
        }
        let d2_limit = diameter * diameter;
        let query_r2 = query_radius.max(diameter).powi(2);
        let len = points.len();
        let ptr = points.as_mut_ptr();
        let mut active = 0usize;
        self.visit_built_pairs(query_r2, |i, j, _, _| {
            if i == j || i >= len || j >= len {
                return;
            }
            // SAFETY: `i != j` and both indices are strictly `< points.len()`.
            unsafe {
                let pi = *ptr.add(i);
                let pj = *ptr.add(j);
                let delta = pi - pj;
                let d2 = delta.length_squared();
                if d2 < d2_limit {
                    let push = correction(i, j, delta, d2);
                    if push != Vec3A::ZERO {
                        *ptr.add(i) = pi + push;
                        *ptr.add(j) = pj - push;
                        active += 1;
                    }
                }
            }
        });
        active
    }

    /// Length that all sorted arrays reach.
    #[inline]
    pub fn sorted_len(&self) -> usize {
        let cells = self.scx.len().min(self.scy.len()).min(self.scz.len());
        let points = self.sx.len().min(self.sy.len()).min(self.sz.len());
        points.min(cells).min(self.sorig.len())
    }

    /// [`Self::sorted_len`] of a hash whose tables have a bucket for every masked cell.
    ///
    /// # Panics
    /// If a table is shorter than `mask` allows.
    #[inline]
    pub fn checked_len(&self) -> usize {
        let ranges = self.starts.len().min(self.ends.len());
        let tables = ranges.min(self.state.len()).min(self.bucket_cell.len());
        assert!(self.mask < tables, "a hash table is shorter than its mask");
        self.sorted_len()
    }

    /// Particles of bucket `h`, if it can hold any of `cell`, and whether it holds no others.
    /// The range is as the tables have it: compare its end with [`Self::checked_len`].
    ///
    /// # Safety
    /// `h <= self.mask`, and [`Self::checked_len`] has returned.
    #[inline(always)]
    pub unsafe fn bucket(&self, h: usize, cell: [i32; 3]) -> Option<(Range<usize>, bool)> {
        // SAFETY: promised by the caller.
        unsafe {
            let st = *self.state.get_unchecked(h);
            let pure = st == BUCKET_PURE;
            if st == BUCKET_EMPTY || (pure && *self.bucket_cell.get_unchecked(h) != cell) {
                return None;
            }
            let start = *self.starts.get_unchecked(h) as usize;
            Some((start..*self.ends.get_unchecked(h) as usize, pure))
        }
    }

    /// Position and original index of the sorted particle `k`.
    ///
    /// # Safety
    /// `k < self.sorted_len()`.
    #[inline(always)]
    pub unsafe fn particle(&self, k: usize) -> ([f32; 3], usize) {
        // SAFETY: promised by the caller.
        unsafe {
            (
                [
                    *self.sx.get_unchecked(k),
                    *self.sy.get_unchecked(k),
                    *self.sz.get_unchecked(k),
                ],
                *self.sorig.get_unchecked(k) as usize,
            )
        }
    }

    /// Query all built particles within `radius` of `point`.
    pub fn query_radius(&self, point: Vec3, radius: f32, mut visit: impl FnMut(usize, Vec3, f32)) {
        if self.sx.is_empty() || !radius.is_finite() || radius <= 0. || self.inv_cell_size <= 0. {
            return;
        }
        let r2 = radius * radius;
        let inv = self.inv_cell_size;
        let mask = self.mask;
        let len = self.checked_len();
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
                    // SAFETY: `h <= mask` and `checked_len` ran. `range` ends by `len`.
                    unsafe {
                        let Some((range, pure)) = self.bucket(h, cell) else {
                            continue;
                        };
                        assert!(range.end <= len, "a bucket ends past its particles");
                        if pure {
                            self.scan_pure_range_unchecked(p, r2, range, |b, d, d2| {
                                let orig = *self.sorig.get_unchecked(b) as usize;
                                visit(orig, Vec3::from_array(d), d2);
                            });
                        } else {
                            self.scan_mixed_range_unchecked(p, cell, r2, range, |b, d, d2| {
                                let orig = *self.sorig.get_unchecked(b) as usize;
                                visit(orig, Vec3::from_array(d), d2);
                            });
                        }
                    }
                }
            }
        }
    }

    /// Core 14-cell half-neighborhood visitor over an already-built CSR hash.
    ///
    /// Pairs `(i, j)` are emitted in hash-sorted bucket order rather than particle
    /// index order (`i < j` is not guaranteed). Chains or springs must skip bonded
    /// neighbors symmetrically (e.g. `i.abs_diff(j) == 1 && chain_of[i] == chain_of[j]`),
    /// unlike [`crate::SphereGrid::project`] which always visits `j < i`.
    pub fn visit_built_pairs(
        &self,
        r2: f32,
        mut visit: impl FnMut(usize, usize, [f32; 3], f32),
    ) -> usize {
        if self.non_empty.is_empty() {
            return 0;
        }
        let mask = self.mask;
        let len = self.checked_len();
        let mut pairs = 0usize;

        for &b_u32 in &self.non_empty {
            let h = b_u32 as usize;
            assert!(h <= mask, "a hash lists a bucket that it does not have");
            // SAFETY: `h` and every `nh` are `<= mask` and `checked_len` ran. `end` and
            // `near.end` do not pass `len`, so every `a` and `b` is below it.
            unsafe {
                let home = *self.bucket_cell.get_unchecked(h);
                let start = *self.starts.get_unchecked(h) as usize;
                let end = *self.ends.get_unchecked(h) as usize;
                assert!(end <= len, "a bucket ends past its particles");
                if *self.state.get_unchecked(h) == BUCKET_PURE {
                    for a in start..end.saturating_sub(1) {
                        let (pa, ia) = self.particle(a);
                        self.scan_pure_range_unchecked(pa, r2, a + 1..end, |b, d, d2| {
                            pairs += 1;
                            visit(ia, *self.sorig.get_unchecked(b) as usize, d, d2);
                        });
                    }
                    for [ox, oy, oz] in FORWARD_OFFSETS {
                        let ncell = [
                            home[0].wrapping_add(ox),
                            home[1].wrapping_add(oy),
                            home[2].wrapping_add(oz),
                        ];
                        let nh = hash_cell(ncell[0], ncell[1], ncell[2], mask);
                        let Some((near, pure)) = self.bucket(nh, ncell) else {
                            continue;
                        };
                        // Cut, not refused: a panic here made the whole visit 4 % slower.
                        let near = near.start..near.end.min(len);
                        if pure {
                            for a in start..end {
                                let (pa, ia) = self.particle(a);
                                self.scan_pure_range_unchecked(pa, r2, near.clone(), |b, d, d2| {
                                    pairs += 1;
                                    visit(ia, *self.sorig.get_unchecked(b) as usize, d, d2);
                                });
                            }
                        } else {
                            for a in start..end {
                                let (pa, ia) = self.particle(a);
                                let near = near.clone();
                                self.scan_mixed_range_unchecked(pa, ncell, r2, near, |b, d, d2| {
                                    pairs += 1;
                                    visit(ia, *self.sorig.get_unchecked(b) as usize, d, d2);
                                });
                            }
                        }
                    }
                    continue;
                }
                for a in start..end {
                    let (pa, ia) = self.particle(a);
                    let cell = [
                        *self.scx.get_unchecked(a),
                        *self.scy.get_unchecked(a),
                        *self.scz.get_unchecked(a),
                    ];
                    self.scan_mixed_range_unchecked(pa, cell, r2, a + 1..end, |b, d, d2| {
                        pairs += 1;
                        visit(ia, *self.sorig.get_unchecked(b) as usize, d, d2);
                    });
                    for [ox, oy, oz] in FORWARD_OFFSETS {
                        let ncell = [
                            cell[0].wrapping_add(ox),
                            cell[1].wrapping_add(oy),
                            cell[2].wrapping_add(oz),
                        ];
                        let nh = hash_cell(ncell[0], ncell[1], ncell[2], mask);
                        let Some((near, pure)) = self.bucket(nh, ncell) else {
                            continue;
                        };
                        let near = near.start..near.end.min(len);
                        if pure {
                            self.scan_pure_range_unchecked(pa, r2, near, |b, d, d2| {
                                pairs += 1;
                                visit(ia, *self.sorig.get_unchecked(b) as usize, d, d2);
                            });
                        } else {
                            self.scan_mixed_range_unchecked(pa, ncell, r2, near, |b, d, d2| {
                                pairs += 1;
                                visit(ia, *self.sorig.get_unchecked(b) as usize, d, d2);
                            });
                        }
                    }
                }
            }
        }
        pairs
    }

    /// SIMD squared-distance scan over a contiguous pure bucket slice `range`.
    ///
    /// # Panics
    /// If `range` ends past the sorted particles.
    #[inline(always)]
    pub fn scan_pure_range(
        &self,
        a: [f32; 3],
        r2: f32,
        range: Range<usize>,
        on_hit: impl FnMut(usize, [f32; 3], f32),
    ) {
        let len = self.sorted_len();
        assert!(range.end <= len, "a range ends past the particles");
        // SAFETY: checked above.
        unsafe { self.scan_pure_range_unchecked(a, r2, range, on_hit) }
    }

    /// [`Self::scan_pure_range`] without the check, for a loop that has made it.
    ///
    /// # Safety
    /// `range.end <= self.sorted_len()`.
    #[inline(always)]
    pub unsafe fn scan_pure_range_unchecked(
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
            // SAFETY: NEON is enabled at compile time; `b + 4 <= end`, and the caller keeps `end` within all three.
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
            // SAFETY: AVX2 is enabled at compile time; `b + 8 <= end`, and the caller keeps `end` within all three.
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
            // SAFETY: SSE2 is enabled at compile time; `b + 4 <= end`, and the caller keeps `end` within all three.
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
            // SAFETY: `b < end`, and the caller keeps `end` within all three.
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
    ///
    /// # Panics
    /// If `range` ends past the sorted particles.
    #[inline(always)]
    pub fn scan_mixed_range(
        &self,
        a: [f32; 3],
        cell: [i32; 3],
        r2: f32,
        range: Range<usize>,
        on_hit: impl FnMut(usize, [f32; 3], f32),
    ) {
        let len = self.sorted_len();
        assert!(range.end <= len, "a range ends past the particles");
        // SAFETY: checked above.
        unsafe { self.scan_mixed_range_unchecked(a, cell, r2, range, on_hit) }
    }

    /// [`Self::scan_mixed_range`] without the check, for a loop that has made it.
    ///
    /// # Safety
    /// `range.end <= self.sorted_len()`.
    #[inline(always)]
    pub unsafe fn scan_mixed_range_unchecked(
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
            // SAFETY: `b < range.end`, which the caller keeps within all sorted arrays.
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
