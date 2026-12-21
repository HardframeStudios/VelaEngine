//! `x86_64` AVX2+FMA (8-wide) and SSE2 (4-wide) fog transcendentals.

use super::{CODY_WAITE_C1, CODY_WAITE_C2, LOG2_E};
use core::arch::x86_64::{
    __m128, __m256, _CMP_GT_OQ, _CMP_LT_OQ, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT,
    _mm_add_epi32, _mm_add_ps, _mm_and_ps, _mm_and_si128, _mm_andnot_ps, _mm_castps_si128,
    _mm_castsi128_ps, _mm_cmpgt_ps, _mm_cmplt_ps, _mm_cvtepi32_ps, _mm_cvtps_epi32, _mm_div_ps,
    _mm_max_ps, _mm_min_ps, _mm_mul_ps, _mm_or_ps, _mm_or_si128, _mm_rsqrt_ps, _mm_set1_epi32,
    _mm_set1_ps, _mm_slli_epi32, _mm_srai_epi32, _mm_sub_epi32, _mm_sub_ps, _mm256_add_epi32,
    _mm256_add_ps, _mm256_and_ps, _mm256_and_si256, _mm256_blendv_ps, _mm256_castps_si256,
    _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_cvtepi32_ps, _mm256_cvtps_epi32, _mm256_div_ps,
    _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_or_ps,
    _mm256_or_si256, _mm256_round_ps, _mm256_rsqrt_ps, _mm256_set1_epi32, _mm256_set1_ps,
    _mm256_slli_epi32, _mm256_srai_epi32, _mm256_storeu_ps, _mm256_sub_epi32, _mm256_sub_ps,
};

/// 8-wide AVX2+FMA `2^x`.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are enabled.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn exp2_avx2(x: __m256) -> __m256 {
    let min_x = _mm256_set1_ps(-126.0);
    let max_x = _mm256_set1_ps(127.0);
    let valid = _mm256_cmp_ps::<_CMP_GT_OQ>(x, min_x);
    let xc = _mm256_min_ps(_mm256_max_ps(x, min_x), max_x);
    let nf = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(xc);
    let f = _mm256_sub_ps(xc, nf);
    let mut p = _mm256_fmadd_ps(
        f,
        _mm256_set1_ps(0.009_618_129),
        _mm256_set1_ps(0.055_504_11),
    );
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(0.240_226_5));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(core::f32::consts::LN_2));
    p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(1.0));
    let ni = _mm256_cvtps_epi32(nf);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        ni,
        _mm256_set1_epi32(127),
    )));
    _mm256_and_ps(valid, _mm256_mul_ps(p, pow2n))
}

/// [`exp2_avx2`] over the common prefix of two slices, eight floats per step.
/// Returns how many floats it wrote: a multiple of eight. The loop sits inside
/// the feature boundary so the kernel inlines into it; called per register from
/// baseline code, each step is an opaque call with its vector passed in memory.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are enabled.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn exp2_slice_avx2(src: &[f32], dst: &mut [f32]) -> usize {
    let (src, _) = src.as_chunks::<8>();
    let (dst, _) = dst.as_chunks_mut::<8>();
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        // SAFETY: each chunk is eight readable or writable floats; unaligned access.
        unsafe { _mm256_storeu_ps(d.as_mut_ptr(), exp2_avx2(_mm256_loadu_ps(s.as_ptr()))) };
    }
    8 * src.len().min(dst.len())
}

/// [`erf_avx2`] over the common prefix of two slices, as [`exp2_slice_avx2`].
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are enabled.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn erf_slice_avx2(src: &[f32], dst: &mut [f32]) -> usize {
    let (src, _) = src.as_chunks::<8>();
    let (dst, _) = dst.as_chunks_mut::<8>();
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        // SAFETY: each chunk is eight readable or writable floats; unaligned access.
        unsafe { _mm256_storeu_ps(d.as_mut_ptr(), erf_avx2(_mm256_loadu_ps(s.as_ptr()))) };
    }
    8 * src.len().min(dst.len())
}

/// 8-wide AVX2+FMA `e^x` using Cody-Waite + Cephes degree-7 FMA.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are enabled.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn exp_avx2(x: __m256) -> __m256 {
    let min_x = _mm256_set1_ps(-87.336_55);
    let max_x = _mm256_set1_ps(88.722_84);
    let valid = _mm256_cmp_ps::<_CMP_GT_OQ>(x, min_x);
    let xc = _mm256_min_ps(_mm256_max_ps(x, min_x), max_x);
    let fx = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        xc,
        _mm256_set1_ps(LOG2_E),
    ));
    let neg_fx = _mm256_sub_ps(_mm256_set1_ps(0.0), fx);
    let r1 = _mm256_fmadd_ps(neg_fx, _mm256_set1_ps(CODY_WAITE_C1), xc);
    let r = _mm256_fmadd_ps(neg_fx, _mm256_set1_ps(CODY_WAITE_C2), r1);
    let mut q = _mm256_fmadd_ps(
        r,
        _mm256_set1_ps(1.987_569_1e-4),
        _mm256_set1_ps(1.398_199_9e-3),
    );
    q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(8.333_452e-3));
    q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(4.166_579_6e-2));
    q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(1.666_666_6e-1));
    q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(0.5));
    let y = _mm256_fmadd_ps(
        _mm256_mul_ps(r, r),
        q,
        _mm256_add_ps(r, _mm256_set1_ps(1.0)),
    );
    let ni = _mm256_cvtps_epi32(fx);
    let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        ni,
        _mm256_set1_epi32(127),
    )));
    _mm256_and_ps(valid, _mm256_mul_ps(y, pow2n))
}

/// 8-wide AVX2+FMA `log2(x)`.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are enabled.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn log2_avx2(x: __m256) -> __m256 {
    let xs = _mm256_max_ps(x, _mm256_set1_ps(f32::MIN_POSITIVE));
    let bits = _mm256_castps_si256(xs);
    let exp_f = _mm256_cvtepi32_ps(_mm256_sub_epi32(
        _mm256_srai_epi32::<23>(bits),
        _mm256_set1_epi32(127),
    ));
    let mant = _mm256_castsi256_ps(_mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi32(0x007F_FFFF)),
        _mm256_set1_epi32(0x3F80_0000),
    ));
    let one = _mm256_set1_ps(1.0);
    let t = _mm256_div_ps(_mm256_sub_ps(mant, one), _mm256_add_ps(mant, one));
    let t2 = _mm256_mul_ps(t, t);
    let mut p = _mm256_fmadd_ps(t2, _mm256_set1_ps(0.412_198_6), _mm256_set1_ps(0.577_078));
    p = _mm256_fmadd_ps(t2, p, _mm256_set1_ps(0.961_796_7));
    p = _mm256_fmadd_ps(t2, p, _mm256_set1_ps(2.885_39));
    _mm256_fmadd_ps(t, p, exp_f)
}

/// 8-wide AVX2+FMA `1 / sqrt(x)` with 1 Newton-Raphson FMA step (~23 bits).
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are enabled.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn rsqrt_avx2(x: __m256) -> __m256 {
    let xs = _mm256_max_ps(x, _mm256_set1_ps(f32::MIN_POSITIVE));
    let y = _mm256_rsqrt_ps(xs);
    let half_x = _mm256_mul_ps(_mm256_set1_ps(-0.5), xs);
    _mm256_mul_ps(
        y,
        _mm256_fmadd_ps(half_x, _mm256_mul_ps(y, y), _mm256_set1_ps(1.5)),
    )
}

/// 8-wide AVX2+FMA `erf(x)` (Abramowitz & Stegun 7.1.26).
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are enabled.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn erf_avx2(x: __m256) -> __m256 {
    let sign_mask = _mm256_set1_ps(-0.0);
    let sign = _mm256_and_ps(x, sign_mask);
    let ax = _mm256_min_ps(
        _mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF))),
        _mm256_set1_ps(4.0),
    );
    let one = _mm256_set1_ps(1.0);
    let t = _mm256_div_ps(one, _mm256_fmadd_ps(ax, _mm256_set1_ps(0.327_591_1), one));
    let mut p = _mm256_fmadd_ps(t, _mm256_set1_ps(1.061_405_4), _mm256_set1_ps(-1.453_152));
    p = _mm256_fmadd_ps(t, p, _mm256_set1_ps(1.421_413_7));
    p = _mm256_fmadd_ps(t, p, _mm256_set1_ps(-0.284_496_72));
    p = _mm256_fmadd_ps(t, p, _mm256_set1_ps(0.254_829_6));
    p = _mm256_mul_ps(p, t);
    let e = unsafe { exp_avx2(_mm256_sub_ps(_mm256_set1_ps(0.0), _mm256_mul_ps(ax, ax))) };
    let y = _mm256_sub_ps(one, _mm256_mul_ps(p, e));
    _mm256_or_ps(y, sign)
}

/// 8-wide AVX2+FMA branchless `phi1(-u)`.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are enabled.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn phi1_neg_avx2(u: __m256) -> __m256 {
    let abs_u = _mm256_and_ps(u, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF)));
    let small = _mm256_cmp_ps::<_CMP_LT_OQ>(abs_u, _mm256_set1_ps(1e-2));
    let one = _mm256_set1_ps(1.0);
    let mut poly = _mm256_fmadd_ps(u, _mm256_set1_ps(-1.0 / 24.0), _mm256_set1_ps(1.0 / 6.0));
    poly = _mm256_fmadd_ps(u, poly, _mm256_set1_ps(-0.5));
    poly = _mm256_fmadd_ps(u, poly, one);
    let u_safe = _mm256_blendv_ps(u, one, small);
    let neg_u = _mm256_min_ps(
        _mm256_max_ps(_mm256_sub_ps(_mm256_set1_ps(0.0), u), _mm256_set1_ps(-85.0)),
        _mm256_set1_ps(40.0),
    );
    let exact = _mm256_div_ps(_mm256_sub_ps(one, unsafe { exp_avx2(neg_u) }), u_safe);
    _mm256_blendv_ps(exact, poly, small)
}

/// SSE2 kernel `sse2_select` (4 lanes).
///
/// # Safety
/// Sound on every `x86_64` CPU: SSE2 is part of the baseline ISA, so callers carry no extra
/// feature-detection obligation.
#[inline]
pub unsafe fn sse2_select(mask: __m128, a: __m128, b: __m128) -> __m128 {
    // SAFETY: SSE2 is mandatory on x86_64.
    unsafe { _mm_or_ps(_mm_and_ps(mask, a), _mm_andnot_ps(mask, b)) }
}

/// SSE2 kernel `exp2_sse2` (4 lanes).
///
/// # Safety
/// Sound on every `x86_64` CPU: SSE2 is part of the baseline ISA, so callers carry no extra
/// feature-detection obligation.
#[inline]
pub unsafe fn exp2_sse2(x: __m128) -> __m128 {
    // SAFETY: SSE2 is mandatory on x86_64.
    unsafe {
        let min_x = _mm_set1_ps(-126.0);
        let max_x = _mm_set1_ps(127.0);
        let valid = _mm_cmpgt_ps(x, min_x);
        let xc = _mm_min_ps(_mm_max_ps(x, min_x), max_x);
        let ni = _mm_cvtps_epi32(xc);
        let nf = _mm_cvtepi32_ps(ni);
        let f = _mm_sub_ps(xc, nf);
        let mut p = _mm_add_ps(
            _mm_mul_ps(f, _mm_set1_ps(0.009_618_129)),
            _mm_set1_ps(0.055_504_11),
        );
        p = _mm_add_ps(_mm_mul_ps(f, p), _mm_set1_ps(0.240_226_5));
        p = _mm_add_ps(_mm_mul_ps(f, p), _mm_set1_ps(core::f32::consts::LN_2));
        p = _mm_add_ps(_mm_mul_ps(f, p), _mm_set1_ps(1.0));
        let pow2n = _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(ni, _mm_set1_epi32(127))));
        _mm_and_ps(valid, _mm_mul_ps(p, pow2n))
    }
}

/// SSE2 kernel `exp_sse2` (4 lanes).
///
/// # Safety
/// Sound on every `x86_64` CPU: SSE2 is part of the baseline ISA, so callers carry no extra
/// feature-detection obligation.
#[inline]
pub unsafe fn exp_sse2(x: __m128) -> __m128 {
    // SAFETY: SSE2 is mandatory on x86_64.
    unsafe {
        let min_x = _mm_set1_ps(-87.336_55);
        let max_x = _mm_set1_ps(88.722_84);
        let valid = _mm_cmpgt_ps(x, min_x);
        let xc = _mm_min_ps(_mm_max_ps(x, min_x), max_x);
        let ni = _mm_cvtps_epi32(_mm_mul_ps(xc, _mm_set1_ps(LOG2_E)));
        let fx = _mm_cvtepi32_ps(ni);
        let r1 = _mm_sub_ps(xc, _mm_mul_ps(fx, _mm_set1_ps(CODY_WAITE_C1)));
        let r = _mm_sub_ps(r1, _mm_mul_ps(fx, _mm_set1_ps(CODY_WAITE_C2)));
        let mut q = _mm_add_ps(
            _mm_mul_ps(r, _mm_set1_ps(1.987_569_1e-4)),
            _mm_set1_ps(1.398_199_9e-3),
        );
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(8.333_452e-3));
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(4.166_579_6e-2));
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(1.666_666_6e-1));
        q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(0.5));
        let y = _mm_add_ps(
            _mm_mul_ps(_mm_mul_ps(r, r), q),
            _mm_add_ps(r, _mm_set1_ps(1.0)),
        );
        let pow2n = _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(ni, _mm_set1_epi32(127))));
        _mm_and_ps(valid, _mm_mul_ps(y, pow2n))
    }
}

/// SSE2 kernel `log2_sse2` (4 lanes).
///
/// # Safety
/// Sound on every `x86_64` CPU: SSE2 is part of the baseline ISA, so callers carry no extra
/// feature-detection obligation.
#[inline]
pub unsafe fn log2_sse2(x: __m128) -> __m128 {
    // SAFETY: SSE2 is mandatory on x86_64.
    unsafe {
        let xs = _mm_max_ps(x, _mm_set1_ps(f32::MIN_POSITIVE));
        let bits = _mm_castps_si128(xs);
        let exp_f = _mm_cvtepi32_ps(_mm_sub_epi32(
            _mm_srai_epi32::<23>(bits),
            _mm_set1_epi32(127),
        ));
        let mant = _mm_castsi128_ps(_mm_or_si128(
            _mm_and_si128(bits, _mm_set1_epi32(0x007F_FFFF)),
            _mm_set1_epi32(0x3F80_0000),
        ));
        let one = _mm_set1_ps(1.0);
        let t = _mm_div_ps(_mm_sub_ps(mant, one), _mm_add_ps(mant, one));
        let t2 = _mm_mul_ps(t, t);
        let mut p = _mm_add_ps(
            _mm_mul_ps(t2, _mm_set1_ps(0.412_198_6)),
            _mm_set1_ps(0.577_078),
        );
        p = _mm_add_ps(_mm_mul_ps(t2, p), _mm_set1_ps(0.961_796_7));
        p = _mm_add_ps(_mm_mul_ps(t2, p), _mm_set1_ps(2.885_39));
        _mm_add_ps(exp_f, _mm_mul_ps(t, p))
    }
}

/// SSE2 kernel `rsqrt_sse2` (4 lanes).
///
/// # Safety
/// Sound on every `x86_64` CPU: SSE2 is part of the baseline ISA, so callers carry no extra
/// feature-detection obligation.
#[inline]
pub unsafe fn rsqrt_sse2(x: __m128) -> __m128 {
    // SAFETY: SSE2 is mandatory on x86_64.
    unsafe {
        let xs = _mm_max_ps(x, _mm_set1_ps(f32::MIN_POSITIVE));
        let y = _mm_rsqrt_ps(xs);
        let step = _mm_sub_ps(
            _mm_set1_ps(1.5),
            _mm_mul_ps(_mm_mul_ps(_mm_set1_ps(0.5), xs), _mm_mul_ps(y, y)),
        );
        _mm_mul_ps(y, step)
    }
}

/// SSE2 kernel `erf_sse2` (4 lanes).
///
/// # Safety
/// Sound on every `x86_64` CPU: SSE2 is part of the baseline ISA, so callers carry no extra
/// feature-detection obligation.
#[inline]
pub unsafe fn erf_sse2(x: __m128) -> __m128 {
    // SAFETY: SSE2 is mandatory on x86_64.
    unsafe {
        let sign = _mm_and_ps(x, _mm_set1_ps(-0.0));
        let ax = _mm_min_ps(
            _mm_and_ps(x, _mm_castsi128_ps(_mm_set1_epi32(0x7FFF_FFFF))),
            _mm_set1_ps(4.0),
        );
        let one = _mm_set1_ps(1.0);
        let t = _mm_div_ps(
            one,
            _mm_add_ps(one, _mm_mul_ps(ax, _mm_set1_ps(0.327_591_1))),
        );
        let mut p = _mm_add_ps(
            _mm_mul_ps(t, _mm_set1_ps(1.061_405_4)),
            _mm_set1_ps(-1.453_152),
        );
        p = _mm_add_ps(_mm_mul_ps(t, p), _mm_set1_ps(1.421_413_7));
        p = _mm_add_ps(_mm_mul_ps(t, p), _mm_set1_ps(-0.284_496_72));
        p = _mm_add_ps(_mm_mul_ps(t, p), _mm_set1_ps(0.254_829_6));
        p = _mm_mul_ps(p, t);
        let e = exp_sse2(_mm_sub_ps(_mm_set1_ps(0.0), _mm_mul_ps(ax, ax)));
        _mm_or_ps(_mm_sub_ps(one, _mm_mul_ps(p, e)), sign)
    }
}

/// SSE2 kernel `phi1_neg_sse2` (4 lanes).
///
/// # Safety
/// Sound on every `x86_64` CPU: SSE2 is part of the baseline ISA, so callers carry no extra
/// feature-detection obligation.
/// Compute both `(phi1(-u), exp(-u))` from a single SSE2 `exp_sse2(-u)` evaluation.
///
/// # Safety
/// SSE2 is mandatory on `x86_64`.
#[inline]
pub unsafe fn phi1_and_exp_neg_sse2(u: __m128) -> (__m128, __m128) {
    // SAFETY: SSE2 is mandatory on x86_64.
    unsafe {
        let abs_u = _mm_and_ps(u, _mm_castsi128_ps(_mm_set1_epi32(0x7FFF_FFFF)));
        let small = _mm_cmplt_ps(abs_u, _mm_set1_ps(1e-2));
        let one = _mm_set1_ps(1.0);
        let mut poly = _mm_add_ps(
            _mm_mul_ps(u, _mm_set1_ps(-1.0 / 24.0)),
            _mm_set1_ps(1.0 / 6.0),
        );
        poly = _mm_add_ps(_mm_mul_ps(u, poly), _mm_set1_ps(-0.5));
        poly = _mm_add_ps(_mm_mul_ps(u, poly), one);
        let u_safe = sse2_select(small, one, u);
        let neg_u = _mm_min_ps(
            _mm_max_ps(_mm_sub_ps(_mm_set1_ps(0.0), u), _mm_set1_ps(-85.0)),
            _mm_set1_ps(40.0),
        );
        let e = exp_sse2(neg_u);
        let exact = _mm_div_ps(_mm_sub_ps(one, e), u_safe);
        (sse2_select(small, poly, exact), e)
    }
}

/// Evaluate `phi1(-u)` via SSE2.
///
/// # Safety
/// Requires SSE2 (mandatory on `x86_64`).
#[inline]
pub unsafe fn phi1_neg_sse2(u: __m128) -> __m128 {
    // SAFETY: SSE2 is mandatory on x86_64.
    unsafe { phi1_and_exp_neg_sse2(u).0 }
}
