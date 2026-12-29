//! SIMD distance scans over a run of sorted particles.

use super::SpatialHash3D;
use std::ops::Range;

impl SpatialHash3D {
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
        let start = range.start.min(range.end);
        // SAFETY: checked above, and `start` is no larger than `len`.
        unsafe { self.scan_pure_range_unchecked(a, r2, start..range.end, on_hit) }
    }

    /// [`Self::scan_pure_range`] without the check, for a loop that has made it.
    ///
    /// # Safety
    /// `range.end <= self.sorted_len()`, and `range.start + 8` does not overflow.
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
