//! `x86_64` AVX2+FMA (8-wide) and SSE2 (4-wide) fog transcendentals.

use super::{CODY_WAITE_C1, CODY_WAITE_C2, EXP_MAX_X, LOG2_E};
use crate::volumetric::{
    FogSettings, INV_FOUR_PI, PHASE_CORNETTE_SHANKS, PHASE_DUAL_LOBE_HG, PHASE_HG, PHASE_ISOTROPIC,
    PHASE_RAYLEIGH, PHASE_SCHLICK, PrecomputedPhase, THREE_OVER_SIXTEEN_PI,
};
use core::arch::x86_64::{
    __m128, __m256, _CMP_GT_OQ, _CMP_LT_OQ, _CMP_UNORD_Q, _MM_FROUND_NO_EXC,
    _MM_FROUND_TO_NEAREST_INT, _mm_add_epi32, _mm_add_ps, _mm_and_ps, _mm_and_si128, _mm_andnot_ps,
    _mm_castps_si128, _mm_castsi128_ps, _mm_cmpgt_ps, _mm_cmplt_ps, _mm_cvtepi32_ps,
    _mm_cvtps_epi32, _mm_div_ps, _mm_max_ps, _mm_min_ps, _mm_mul_ps, _mm_or_ps, _mm_or_si128,
    _mm_rsqrt_ps, _mm_set1_epi32, _mm_set1_ps, _mm_slli_epi32, _mm_srai_epi32, _mm_sub_epi32,
    _mm_sub_ps, _mm256_add_epi32, _mm256_add_ps, _mm256_and_ps, _mm256_and_si256, _mm256_blendv_ps,
    _mm256_castps_si256, _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_cvtepi32_ps,
    _mm256_cvtps_epi32, _mm256_div_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_max_ps,
    _mm256_min_ps, _mm256_mul_ps, _mm256_or_ps, _mm256_or_si256, _mm256_round_ps, _mm256_rsqrt_ps,
    _mm256_set1_epi32, _mm256_set1_ps, _mm256_slli_epi32, _mm256_srai_epi32, _mm256_storeu_ps,
    _mm256_sub_epi32, _mm256_sub_ps,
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
    let max_x = _mm256_set1_ps(EXP_MAX_X);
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
    // SAFETY: both kernels have the same feature requirements.
    unsafe { phi1_and_exp_neg_avx2(u).0 }
}

/// Return the exponential as well for front-to-back integration.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are enabled.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn phi1_and_exp_neg_avx2(u: __m256) -> (__m256, __m256) {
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
    // SAFETY: the enclosing kernel enables AVX2 and FMA.
    let e = unsafe { exp_avx2(neg_u) };
    let exact = _mm256_div_ps(_mm256_sub_ps(one, e), u_safe);
    (_mm256_blendv_ps(exact, poly, small), e)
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
        let max_x = _mm_set1_ps(EXP_MAX_X);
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

/// Clamp preserving NaN lanes, matching `f32::clamp`.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are enabled.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn clamp_avx2(x: __m256, lo: __m256, hi: __m256) -> __m256 {
    let clamped = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    let nan = _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x);
    _mm256_blendv_ps(clamped, x, nan)
}

/// Henyey–Greenstein phase for eight scattering angles.
///
/// # Safety
/// Caller must enable AVX2 and FMA.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn hg_phase_avx2(mu: __m256, g: f32) -> __m256 {
    let one_g2 = 1.0 + g * g;
    let two_g = 2.0 * g;
    let num = INV_FOUR_PI * (1.0 - g * g);
    let d = _mm256_max_ps(
        _mm256_sub_ps(
            _mm256_set1_ps(one_g2),
            _mm256_mul_ps(_mm256_set1_ps(two_g), mu),
        ),
        _mm256_set1_ps(1e-4),
    );
    let r = unsafe { rsqrt_avx2(d) };
    _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(num), r), r), r)
}

/// 8-wide AVX2+FMA normalized phase evaluation matching [`PrecomputedPhase::evaluate_scalar`].
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are enabled.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn eval_phase_avx2(phase: &PrecomputedPhase, cos_theta: __m256) -> __m256 {
    let one = _mm256_set1_ps(1.0);
    let mu = unsafe { clamp_avx2(cos_theta, _mm256_set1_ps(-1.0), one) };
    match phase.mode {
        PHASE_ISOTROPIC => _mm256_set1_ps(INV_FOUR_PI),
        PHASE_RAYLEIGH => _mm256_mul_ps(
            _mm256_set1_ps(THREE_OVER_SIXTEEN_PI),
            _mm256_add_ps(one, _mm256_mul_ps(mu, mu)),
        ),
        PHASE_SCHLICK => {
            let k = _mm256_set1_ps(phase.g1);
            let num = _mm256_set1_ps(INV_FOUR_PI * (1.0 - phase.g1 * phase.g1));
            let d = _mm256_max_ps(
                _mm256_sub_ps(one, _mm256_mul_ps(k, mu)),
                _mm256_set1_ps(1e-4),
            );
            _mm256_div_ps(num, _mm256_mul_ps(d, d))
        }
        PHASE_HG => unsafe { hg_phase_avx2(mu, phase.g1) },
        PHASE_CORNETTE_SHANKS => {
            let g = phase.g1;
            let one_g2 = 1.0 + g * g;
            let two_g = 2.0 * g;
            let d = _mm256_max_ps(
                _mm256_sub_ps(
                    _mm256_set1_ps(one_g2),
                    _mm256_mul_ps(_mm256_set1_ps(two_g), mu),
                ),
                _mm256_set1_ps(1e-4),
            );
            let r = unsafe { rsqrt_avx2(d) };
            let weighted = _mm256_mul_ps(
                _mm256_set1_ps(phase.norm_draine),
                _mm256_add_ps(one, _mm256_mul_ps(mu, mu)),
            );
            _mm256_mul_ps(_mm256_mul_ps(_mm256_mul_ps(weighted, r), r), r)
        }
        PHASE_DUAL_LOBE_HG => {
            let pf = unsafe { hg_phase_avx2(mu, phase.g1) };
            let pb = unsafe { hg_phase_avx2(mu, phase.g2) };
            let w = _mm256_set1_ps(phase.weight);
            let iw = _mm256_set1_ps(1.0 - phase.weight);
            _mm256_add_ps(_mm256_mul_ps(pf, iw), _mm256_mul_ps(pb, w))
        }
        _ => {
            let p_hg = unsafe { hg_phase_avx2(mu, phase.g1) };
            let p_d_base = unsafe { hg_phase_avx2(mu, phase.g2) };
            let w = _mm256_set1_ps(phase.weight);
            let iw = _mm256_set1_ps(1.0 - phase.weight);
            let nd = _mm256_set1_ps(phase.norm_draine);
            let alpha = _mm256_set1_ps(phase.alpha);
            let mu2 = _mm256_mul_ps(mu, mu);
            let draine = _mm256_mul_ps(
                _mm256_mul_ps(
                    _mm256_mul_ps(p_d_base, _mm256_add_ps(one, _mm256_mul_ps(alpha, mu2))),
                    nd,
                ),
                w,
            );
            _mm256_add_ps(_mm256_mul_ps(p_hg, iw), draine)
        }
    }
}

/// 8-wide AVX2+FMA optical depth for finite height fog segments.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are enabled.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn height_depth_avx2(
    fog: &FogSettings,
    eye: __m256,
    dy: __m256,
    a: __m256,
    b: __m256,
) -> __m256 {
    let zero = _mm256_set1_ps(0.0);
    let dt = _mm256_max_ps(_mm256_sub_ps(b, a), zero);
    let neg_dy = _mm256_cmp_ps::<_CMP_LT_OQ>(dy, zero);
    let low = _mm256_fmadd_ps(dy, _mm256_blendv_ps(a, b, neg_dy), eye);
    let abs_dy = _mm256_and_ps(dy, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF)));
    let mut tau = zero;
    for layer in &fog.layers {
        if layer.density > 0.0 {
            let f = layer.falloff.max(0.0);
            let arg = unsafe {
                clamp_avx2(
                    _mm256_mul_ps(
                        _mm256_set1_ps(-f),
                        _mm256_sub_ps(low, _mm256_set1_ps(layer.height)),
                    ),
                    _mm256_set1_ps(-85.0),
                    _mm256_set1_ps(40.0),
                )
            };
            let e = unsafe { exp_avx2(arg) };
            let u = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(f), abs_dy), dt);
            let phi = unsafe { phi1_neg_avx2(u) };
            let term = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(layer.density), e), dt);
            tau = _mm256_fmadd_ps(term, phi, tau);
        }
    }
    tau
}

/// 8-wide AVX2+FMA total, pre-shaft and lit-segment optical depths sharing the
/// denser-endpoint exponentials between the three segments.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are enabled.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn height_depth_split_avx2(
    fog: &FogSettings,
    eye: __m256,
    dy: __m256,
    start: __m256,
    lit: __m256,
    end: __m256,
) -> (__m256, __m256, __m256) {
    let zero = _mm256_set1_ps(0.0);
    let neg_dy = _mm256_cmp_ps::<_CMP_LT_OQ>(dy, zero);
    let dt_total = _mm256_max_ps(_mm256_sub_ps(end, start), zero);
    let dt_prior = _mm256_max_ps(_mm256_sub_ps(lit, start), zero);
    let dt_lit = _mm256_max_ps(_mm256_sub_ps(end, lit), zero);
    let low_total = _mm256_fmadd_ps(dy, _mm256_blendv_ps(start, end, neg_dy), eye);
    let low_mid = _mm256_fmadd_ps(dy, lit, eye);
    let abs_dy = _mm256_and_ps(dy, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF)));
    let mut tau = zero;
    let mut prior = zero;
    let mut lit_tau = zero;
    for layer in &fog.layers {
        if layer.density > 0.0 {
            let f = layer.falloff.max(0.0);
            let height = _mm256_set1_ps(layer.height);
            let neg_f = _mm256_set1_ps(-f);
            let e_total = unsafe {
                exp_avx2(clamp_avx2(
                    _mm256_mul_ps(neg_f, _mm256_sub_ps(low_total, height)),
                    _mm256_set1_ps(-85.0),
                    _mm256_set1_ps(40.0),
                ))
            };
            let e_mid = unsafe {
                exp_avx2(clamp_avx2(
                    _mm256_mul_ps(neg_f, _mm256_sub_ps(low_mid, height)),
                    _mm256_set1_ps(-85.0),
                    _mm256_set1_ps(40.0),
                ))
            };
            let e_prior = _mm256_blendv_ps(e_total, e_mid, neg_dy);
            let e_lit = _mm256_blendv_ps(e_mid, e_total, neg_dy);
            let f_abs = _mm256_mul_ps(_mm256_set1_ps(f), abs_dy);
            let density = _mm256_set1_ps(layer.density);
            let phi_total = unsafe { phi1_neg_avx2(_mm256_mul_ps(f_abs, dt_total)) };
            let phi_prior = unsafe { phi1_neg_avx2(_mm256_mul_ps(f_abs, dt_prior)) };
            let phi_lit = unsafe { phi1_neg_avx2(_mm256_mul_ps(f_abs, dt_lit)) };
            let total_term = _mm256_mul_ps(_mm256_mul_ps(density, e_total), dt_total);
            let prior_term = _mm256_mul_ps(_mm256_mul_ps(density, e_prior), dt_prior);
            let lit_term = _mm256_mul_ps(_mm256_mul_ps(density, e_lit), dt_lit);
            tau = _mm256_fmadd_ps(total_term, phi_total, tau);
            prior = _mm256_fmadd_ps(prior_term, phi_prior, prior);
            lit_tau = _mm256_fmadd_ps(lit_term, phi_lit, lit_tau);
        }
    }
    (tau, prior, lit_tau)
}
