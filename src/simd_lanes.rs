//! Portable register abstraction [`Lanes`] with ISA backends for scalar `f32`,
//! x86_64 SSE2 (`__m128`) & AVX2 (`__m256`), aarch64 NEON (`float32x4_t`), and
//! wasm32 `simd128` (`v128`).

/// One register of `N` floats.
///
/// # Safety
/// Every method requires a CPU that supports the instruction set of `Self`.
/// `load` also requires `N` readable floats at `src`.
pub trait Lanes: Copy {
    const N: usize;
    type Mask: Copy;
    /// # Safety
    /// See [`Lanes`].
    unsafe fn splat(v: f32) -> Self;
    /// # Safety
    /// See [`Lanes`]. `src` must point to `N` readable floats.
    unsafe fn load(src: *const f32) -> Self;
    /// # Safety
    /// See [`Lanes`]. `dst` must point to `N` writable floats.
    unsafe fn store(self, dst: *mut f32);
    /// # Safety
    /// See [`Lanes`].
    unsafe fn add(self, o: Self) -> Self;
    /// # Safety
    /// See [`Lanes`].
    unsafe fn sub(self, o: Self) -> Self;
    /// # Safety
    /// See [`Lanes`].
    unsafe fn mul(self, o: Self) -> Self;
    /// Fused or unfused multiply-add: `self * a + b`.
    ///
    /// # Safety
    /// See [`Lanes`].
    #[inline(always)]
    unsafe fn mul_add(self, a: Self, b: Self) -> Self {
        // SAFETY: caller upholds [`Lanes`].
        unsafe { self.mul(a).add(b) }
    }
    /// Mask with every lane set true.
    ///
    /// # Safety
    /// See [`Lanes`].
    unsafe fn all_true_mask() -> Self::Mask;
    /// Per-lane `self >= o` mask (false for NaN).
    ///
    /// # Safety
    /// See [`Lanes`].
    unsafe fn ge_mask(self, o: Self) -> Self::Mask;
    /// Lane-wise logical AND of two masks.
    ///
    /// # Safety
    /// See [`Lanes`].
    unsafe fn and_mask(a: Self::Mask, b: Self::Mask) -> Self::Mask;
    /// Pack lane mask bits into bit `0..N` of a `u32`.
    ///
    /// # Safety
    /// See [`Lanes`].
    unsafe fn movemask(m: Self::Mask) -> u32;
    /// Fast predicate: true if any lane in `m` is true.
    ///
    /// # Safety
    /// See [`Lanes`].
    #[inline(always)]
    unsafe fn any_true(m: Self::Mask) -> bool {
        // SAFETY: caller upholds [`Lanes`].
        unsafe { Self::movemask(m) != 0 }
    }
    /// Bit `i` is set when lane `i` of `self` is `>=` lane `i` of `o`. False for NaN.
    ///
    /// # Safety
    /// See [`Lanes`].
    #[inline(always)]
    unsafe fn ge(self, o: Self) -> u32 {
        // SAFETY: caller upholds [`Lanes`].
        unsafe { Self::movemask(self.ge_mask(o)) }
    }
}

/// `a * b + c`, rounded as [`Lanes::mul_add`] of the vectors of the target rounds it: once on
/// aarch64, where NEON fuses the two, and twice elsewhere.
#[inline(always)]
pub fn mul_add(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_arch = "aarch64") {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Scalar lanes: the reference instantiation and the fallback for other targets.
impl Lanes for f32 {
    const N: usize = 1;
    type Mask = bool;
    #[inline(always)]
    unsafe fn splat(v: f32) -> Self {
        v
    }
    #[inline(always)]
    unsafe fn load(src: *const f32) -> Self {
        // SAFETY: the caller provides one readable float.
        unsafe { *src }
    }
    #[inline(always)]
    unsafe fn store(self, dst: *mut f32) {
        // SAFETY: the caller provides one writable float.
        unsafe { *dst = self }
    }
    #[inline(always)]
    unsafe fn add(self, o: Self) -> Self {
        self + o
    }
    #[inline(always)]
    unsafe fn sub(self, o: Self) -> Self {
        self - o
    }
    #[inline(always)]
    unsafe fn mul(self, o: Self) -> Self {
        self * o
    }
    #[inline(always)]
    unsafe fn mul_add(self, a: Self, b: Self) -> Self {
        mul_add(self, a, b)
    }
    #[inline(always)]
    unsafe fn all_true_mask() -> Self::Mask {
        true
    }
    #[inline(always)]
    unsafe fn ge_mask(self, o: Self) -> Self::Mask {
        self >= o
    }
    #[inline(always)]
    unsafe fn and_mask(a: Self::Mask, b: Self::Mask) -> Self::Mask {
        a & b
    }
    #[inline(always)]
    unsafe fn movemask(m: Self::Mask) -> u32 {
        u32::from(m)
    }
}

#[cfg(target_arch = "x86_64")]
pub mod x86 {
    use super::Lanes;
    use core::arch::x86_64::{
        __m128, __m256, _CMP_GE_OQ, _mm_add_ps, _mm_and_ps, _mm_castsi128_ps, _mm_cmpge_ps,
        _mm_loadu_ps, _mm_movemask_ps, _mm_mul_ps, _mm_set1_epi32, _mm_set1_ps, _mm_storeu_ps,
        _mm_sub_ps, _mm256_add_ps, _mm256_and_ps, _mm256_castsi256_ps, _mm256_cmp_ps,
        _mm256_loadu_ps, _mm256_movemask_ps, _mm256_mul_ps, _mm256_set1_epi32, _mm256_set1_ps,
        _mm256_storeu_ps, _mm256_sub_ps,
    };
    impl Lanes for __m128 {
        const N: usize = 4;
        type Mask = __m128;
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe { _mm_set1_ps(v) }
        }
        #[inline(always)]
        unsafe fn load(src: *const f32) -> Self {
            // SAFETY: SSE2 as above; the caller provides four readable floats; unaligned load.
            unsafe { _mm_loadu_ps(src) }
        }
        #[inline(always)]
        unsafe fn store(self, dst: *mut f32) {
            // SAFETY: SSE2 as above; the caller provides four writable floats; unaligned store.
            unsafe { _mm_storeu_ps(dst, self) }
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe { _mm_add_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe { _mm_sub_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe { _mm_mul_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn all_true_mask() -> Self::Mask {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe { _mm_castsi128_ps(_mm_set1_epi32(-1)) }
        }
        #[inline(always)]
        unsafe fn ge_mask(self, o: Self) -> Self::Mask {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe { _mm_cmpge_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn and_mask(a: Self::Mask, b: Self::Mask) -> Self::Mask {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe { _mm_and_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn movemask(m: Self::Mask) -> u32 {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            unsafe { _mm_movemask_ps(m) as u32 }
        }
    }
    impl Lanes for __m256 {
        const N: usize = 8;
        type Mask = __m256;
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            // SAFETY: the caller guarantees AVX2, which includes AVX.
            unsafe { _mm256_set1_ps(v) }
        }
        #[inline(always)]
        unsafe fn load(src: *const f32) -> Self {
            // SAFETY: AVX as above; the caller provides eight readable floats; unaligned load.
            unsafe { _mm256_loadu_ps(src) }
        }
        #[inline(always)]
        unsafe fn store(self, dst: *mut f32) {
            // SAFETY: AVX as above; the caller provides eight writable floats; unaligned store.
            unsafe { _mm256_storeu_ps(dst, self) }
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            // SAFETY: the caller guarantees AVX2, which includes AVX.
            unsafe { _mm256_add_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            // SAFETY: the caller guarantees AVX2, which includes AVX.
            unsafe { _mm256_sub_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            // SAFETY: the caller guarantees AVX2, which includes AVX.
            unsafe { _mm256_mul_ps(self, o) }
        }
        #[inline(always)]
        unsafe fn all_true_mask() -> Self::Mask {
            // SAFETY: the caller guarantees AVX2, which includes AVX.
            unsafe { _mm256_castsi256_ps(_mm256_set1_epi32(-1)) }
        }
        #[inline(always)]
        unsafe fn ge_mask(self, o: Self) -> Self::Mask {
            // SAFETY: the caller guarantees AVX2, which includes AVX.
            unsafe { _mm256_cmp_ps::<_CMP_GE_OQ>(self, o) }
        }
        #[inline(always)]
        unsafe fn and_mask(a: Self::Mask, b: Self::Mask) -> Self::Mask {
            // SAFETY: the caller guarantees AVX2, which includes AVX.
            unsafe { _mm256_and_ps(a, b) }
        }
        #[inline(always)]
        unsafe fn movemask(m: Self::Mask) -> u32 {
            // SAFETY: the caller guarantees AVX2, which includes AVX.
            unsafe { _mm256_movemask_ps(m) as u32 }
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub mod neon {
    use super::Lanes;
    use core::arch::aarch64::{
        float32x4_t, uint32x4_t, vaddq_f32, vaddvq_u32, vandq_u32, vcgeq_f32, vdupq_n_f32,
        vdupq_n_u32, vfmaq_f32, vld1q_f32, vld1q_u32, vmaxvq_u32, vmulq_f32, vst1q_f32, vsubq_f32,
    };
    pub const LANE_BITS: [u32; 4] = [1, 2, 4, 8];
    impl Lanes for float32x4_t {
        const N: usize = 4;
        type Mask = uint32x4_t;
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { vdupq_n_f32(v) }
        }
        #[inline(always)]
        unsafe fn load(src: *const f32) -> Self {
            // SAFETY: the caller provides four readable floats.
            unsafe { vld1q_f32(src) }
        }
        #[inline(always)]
        unsafe fn store(self, dst: *mut f32) {
            // SAFETY: NEON is mandatory on aarch64; the caller provides four writable floats.
            unsafe { vst1q_f32(dst, self) }
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { vaddq_f32(self, o) }
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { vsubq_f32(self, o) }
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { vmulq_f32(self, o) }
        }
        #[inline(always)]
        unsafe fn mul_add(self, a: Self, b: Self) -> Self {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { vfmaq_f32(b, self, a) }
        }
        #[inline(always)]
        unsafe fn all_true_mask() -> Self::Mask {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { vdupq_n_u32(u32::MAX) }
        }
        #[inline(always)]
        unsafe fn ge_mask(self, o: Self) -> Self::Mask {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { vcgeq_f32(self, o) }
        }
        #[inline(always)]
        unsafe fn and_mask(a: Self::Mask, b: Self::Mask) -> Self::Mask {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { vandq_u32(a, b) }
        }
        #[inline(always)]
        unsafe fn movemask(m: Self::Mask) -> u32 {
            // SAFETY: NEON is mandatory on aarch64; `LANE_BITS` is four readable `u32`.
            unsafe { vaddvq_u32(vandq_u32(m, vld1q_u32(LANE_BITS.as_ptr()))) }
        }
        #[inline(always)]
        unsafe fn any_true(m: Self::Mask) -> bool {
            // SAFETY: NEON is mandatory on aarch64.
            unsafe { vmaxvq_u32(m) != 0 }
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub mod wasm {
    use super::Lanes;
    use core::arch::wasm32::{
        f32x4_add, f32x4_ge, f32x4_mul, f32x4_splat, f32x4_sub, i32x4_bitmask, u32x4_splat, v128,
        v128_and, v128_load, v128_store,
    };
    impl Lanes for v128 {
        const N: usize = 4;
        type Mask = v128;
        #[inline(always)]
        unsafe fn splat(v: f32) -> Self {
            f32x4_splat(v)
        }
        #[inline(always)]
        unsafe fn load(src: *const f32) -> Self {
            // SAFETY: the caller provides four readable floats; unaligned load.
            unsafe { v128_load(src.cast()) }
        }
        #[inline(always)]
        unsafe fn store(self, dst: *mut f32) {
            // SAFETY: the caller provides four writable floats; unaligned store.
            unsafe { v128_store(dst.cast(), self) }
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            f32x4_add(self, o)
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            f32x4_sub(self, o)
        }
        #[inline(always)]
        unsafe fn mul(self, o: Self) -> Self {
            f32x4_mul(self, o)
        }
        #[inline(always)]
        unsafe fn all_true_mask() -> Self::Mask {
            u32x4_splat(u32::MAX)
        }
        #[inline(always)]
        unsafe fn ge_mask(self, o: Self) -> Self::Mask {
            f32x4_ge(self, o)
        }
        #[inline(always)]
        unsafe fn and_mask(a: Self::Mask, b: Self::Mask) -> Self::Mask {
            v128_and(a, b)
        }
        #[inline(always)]
        unsafe fn movemask(m: Self::Mask) -> u32 {
            i32x4_bitmask(m) as u32
        }
    }
}
