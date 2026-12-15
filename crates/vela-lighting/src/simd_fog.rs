//! Explicit `unsafe` SIMD transcendental and participating-media kernels for volumetric & fog
//! rendering across `aarch64` NEON, `x86_64` AVX2+FMA / SSE2, `wasm32` `simd128`, and scalar.
//!
//! All `unsafe` blocks carry documented safety invariants; portable fallbacks preserve parity
//! on every architecture without any `#[allow(...)]` suppressions.

use crate::volumetric::{
    FogFalloffCurve, FogSettings, INV_FOUR_PI, LocalFogShape, LocalFogVolume, PHASE_CORNETTE_SHANKS,
    PHASE_DUAL_LOBE_HG, PHASE_HG, PHASE_ISOTROPIC, PHASE_RAYLEIGH, PHASE_SCHLICK,
    PrecomputedPhase, SQRT_PI_OVER_2, THREE_OVER_SIXTEEN_PI, erf_scalar, phi1_neg_scalar,
};
use glam::{Affine3A, Vec3};

pub const LOG2_E: f32 = core::f32::consts::LOG2_E;
pub const CODY_WAITE_C1: f32 = 0.693_359_375;
pub const CODY_WAITE_C2: f32 = -2.121_944_4e-4;

/// Active hardware SIMD ISA detected for volumetric fog kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VolumetricSimdIsa {
    Neon,
    Avx2Fma,
    Sse2,
    Wasm128,
    Scalar,
}

impl VolumetricSimdIsa {
    #[inline]
    pub fn active() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self::Neon
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                Self::Avx2Fma
            } else {
                Self::Sse2
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            Self::Wasm128
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            Self::Scalar
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Neon => "ARM64 NEON",
            Self::Avx2Fma => "x86_64 AVX2+FMA",
            Self::Sse2 => "x86_64 SSE2",
            Self::Wasm128 => "WASM SIMD128",
            Self::Scalar => "Scalar",
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware SIMD Intrinsics: aarch64 NEON
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
pub mod neon {
    use super::{CODY_WAITE_C1, CODY_WAITE_C2, LOG2_E};
    use core::arch::aarch64::{
        float32x4_t, vabsq_f32, vaddq_f32, vaddq_s32, vandq_u32, vbslq_f32, vcgtq_f32, vcltq_f32,
        vcvtq_f32_s32, vcvtq_s32_f32, vdivq_f32, vdupq_n_f32, vdupq_n_s32, vdupq_n_u32, vfmaq_f32,
        vmaxq_f32, vminq_f32, vmulq_f32, vnegq_f32, vorrq_u32, vreinterpretq_f32_s32,
        vreinterpretq_f32_u32, vreinterpretq_s32_f32, vreinterpretq_u32_f32, vrndnq_f32,
        vrsqrteq_f32, vrsqrtsq_f32, vshlq_n_s32, vshrq_n_s32, vsubq_f32, vsubq_s32,
    };

    /// Vectorized `2^x` using `vrndnq_f32` range reduction, degree-4 minimax Horner FMA,
    /// integer IEEE-754 exponent shift `(n + 127) << 23`, and zero-subnormal underflow mask.
    ///
    /// # Safety
    /// Caller must run on `aarch64` (NEON is mandatory on all AArch64 targets).
    #[inline]
    pub unsafe fn exp2q(x: float32x4_t) -> float32x4_t {
        // SAFETY: NEON is mandatory on aarch64; all intrinsics operate strictly on registers.
        unsafe {
            let min_x = vdupq_n_f32(-126.0);
            let max_x = vdupq_n_f32(127.0);
            let valid = vcgtq_f32(x, min_x);
            let xc = vminq_f32(vmaxq_f32(x, min_x), max_x);
            let nf = vrndnq_f32(xc);
            let f = vsubq_f32(xc, nf);
            let mut p = vfmaq_f32(vdupq_n_f32(0.055_504_11), f, vdupq_n_f32(0.009_618_129));
            p = vfmaq_f32(vdupq_n_f32(0.240_226_51), f, p);
            p = vfmaq_f32(vdupq_n_f32(0.693_147_18), f, p);
            p = vfmaq_f32(vdupq_n_f32(1.0), f, p);
            let ni = vcvtq_s32_f32(nf);
            let pow2n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ni, vdupq_n_s32(127))));
            let res = vmulq_f32(p, pow2n);
            vbslq_f32(valid, res, vdupq_n_f32(0.0))
        }
    }

    /// Vectorized `e^x` using two-step Cody-Waite reduction and Cephes degree-7 FMA (`<= 1.5` ULP).
    ///
    /// # Safety
    /// Caller must run on `aarch64`.
    #[inline]
    pub unsafe fn expq(x: float32x4_t) -> float32x4_t {
        // SAFETY: NEON is mandatory on aarch64; register-only math.
        unsafe {
            let min_x = vdupq_n_f32(-87.336_55);
            let max_x = vdupq_n_f32(88.722_84);
            let valid = vcgtq_f32(x, min_x);
            let xc = vminq_f32(vmaxq_f32(x, min_x), max_x);
            let fx = vrndnq_f32(vmulq_f32(xc, vdupq_n_f32(LOG2_E)));
            let neg_fx = vnegq_f32(fx);
            let r1 = vfmaq_f32(xc, neg_fx, vdupq_n_f32(CODY_WAITE_C1));
            let r = vfmaq_f32(r1, neg_fx, vdupq_n_f32(CODY_WAITE_C2));
            let mut q = vfmaq_f32(
                vdupq_n_f32(1.398_199_95e-3),
                r,
                vdupq_n_f32(1.987_569_15e-4),
            );
            q = vfmaq_f32(vdupq_n_f32(8.333_451_91e-3), r, q);
            q = vfmaq_f32(vdupq_n_f32(4.166_579_59e-2), r, q);
            q = vfmaq_f32(vdupq_n_f32(1.666_666_55e-1), r, q);
            q = vfmaq_f32(vdupq_n_f32(5.000_000_12e-1), r, q);
            let y = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.0)), vmulq_f32(r, r), q);
            let ni = vcvtq_s32_f32(fx);
            let pow2n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ni, vdupq_n_s32(127))));
            vbslq_f32(valid, vmulq_f32(y, pow2n), vdupq_n_f32(0.0))
        }
    }

    /// Vectorized `log2(x)` via IEEE-754 exponent extraction + Padé-style `t = (m - 1)/(m + 1)` FMA.
    ///
    /// # Safety
    /// Caller must run on `aarch64`.
    #[inline]
    pub unsafe fn log2q(x: float32x4_t) -> float32x4_t {
        // SAFETY: NEON is mandatory on aarch64; register-only math.
        unsafe {
            let xs = vmaxq_f32(x, vdupq_n_f32(f32::MIN_POSITIVE));
            let bits = vreinterpretq_s32_f32(xs);
            let exp_f = vcvtq_f32_s32(vsubq_s32(vshrq_n_s32::<23>(bits), vdupq_n_s32(127)));
            let mant_u = vorrq_u32(
                vandq_u32(vreinterpretq_u32_f32(xs), vdupq_n_u32(0x007F_FFFF)),
                vdupq_n_u32(0x3F80_0000),
            );
            let m = vreinterpretq_f32_u32(mant_u);
            let one = vdupq_n_f32(1.0);
            let t = vdivq_f32(vsubq_f32(m, one), vaddq_f32(m, one));
            let t2 = vmulq_f32(t, t);
            let mut p = vfmaq_f32(vdupq_n_f32(0.577_078), t2, vdupq_n_f32(0.412_198_6));
            p = vfmaq_f32(vdupq_n_f32(0.961_796_7), t2, p);
            p = vfmaq_f32(vdupq_n_f32(2.885_39), t2, p);
            vfmaq_f32(exp_f, t, p)
        }
    }

    /// Vectorized `1 / sqrt(x)` using hardware `vrsqrteq_f32` + 2 Newton-Raphson `vrsqrtsq_f32` steps.
    ///
    /// # Safety
    /// Caller must run on `aarch64`.
    #[inline]
    pub unsafe fn rsqrtq(x: float32x4_t) -> float32x4_t {
        // SAFETY: NEON is mandatory on aarch64; register-only math.
        unsafe {
            let xs = vmaxq_f32(x, vdupq_n_f32(f32::MIN_POSITIVE));
            let mut y = vrsqrteq_f32(xs);
            y = vmulq_f32(y, vrsqrtsq_f32(vmulq_f32(xs, y), y));
            vmulq_f32(y, vrsqrtsq_f32(vmulq_f32(xs, y), y))
        }
    }

    /// Vectorized `erf(x)` using Abramowitz & Stegun 7.1.26 degree-5 Horner FMA + `expq(-ax^2)`.
    ///
    /// # Safety
    /// Caller must run on `aarch64`.
    #[inline]
    pub unsafe fn erfq(x: float32x4_t) -> float32x4_t {
        // SAFETY: NEON is mandatory on aarch64; register-only math.
        unsafe {
            let sign = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x8000_0000));
            let ax = vminq_f32(vabsq_f32(x), vdupq_n_f32(4.0));
            let one = vdupq_n_f32(1.0);
            let t = vdivq_f32(one, vfmaq_f32(one, ax, vdupq_n_f32(0.327_591_1)));
            let mut p = vfmaq_f32(vdupq_n_f32(-1.453_152), t, vdupq_n_f32(1.061_405_4));
            p = vfmaq_f32(vdupq_n_f32(1.421_413_7), t, p);
            p = vfmaq_f32(vdupq_n_f32(-0.284_496_72), t, p);
            p = vfmaq_f32(vdupq_n_f32(0.254_829_6), t, p);
            p = vmulq_f32(p, t);
            let e = expq(vnegq_f32(vmulq_f32(ax, ax)));
            let y = vsubq_f32(one, vmulq_f32(p, e));
            vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(y), sign))
        }
    }

    /// Branchless removable-singularity `phi1(-u) = (1 - exp(-u)) / u` using degree-3 Horner
    /// Maclaurin on `|u| < 1e-2` and safe non-zero denominator masking.
    ///
    /// # Safety
    /// Caller must run on `aarch64`.
    #[inline]
    pub unsafe fn phi1_negq(u: float32x4_t) -> float32x4_t {
        // SAFETY: NEON is mandatory on aarch64; register-only math.
        unsafe {
            let small = vcltq_f32(vabsq_f32(u), vdupq_n_f32(1e-2));
            let one = vdupq_n_f32(1.0);
            let mut poly = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), u, vdupq_n_f32(-1.0 / 24.0));
            poly = vfmaq_f32(vdupq_n_f32(-0.5), u, poly);
            poly = vfmaq_f32(one, u, poly);
            let u_safe = vbslq_f32(small, one, u);
            let neg_u = vminq_f32(vmaxq_f32(vnegq_f32(u), vdupq_n_f32(-85.0)), vdupq_n_f32(40.0));
            let exact = vdivq_f32(vsubq_f32(one, expq(neg_u)), u_safe);
            vbslq_f32(small, poly, exact)
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware SIMD Intrinsics: x86_64 AVX2+FMA (8-wide) & SSE2 (4-wide)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
pub mod x86 {
    use super::{CODY_WAITE_C1, CODY_WAITE_C2, LOG2_E};
    use core::arch::x86_64::{
        __m128, __m256, _MM_FROUND_NO_EXC, _MM_FROUND_TO_NEAREST_INT, _mm_add_epi32, _mm_add_ps,
        _mm_and_ps, _mm_and_si128, _mm_andnot_ps, _mm_castps_si128, _mm_castsi128_ps,
        _mm_cmpgt_ps, _mm_cmplt_ps, _mm_cvtepi32_ps, _mm_cvtps_epi32, _mm_div_ps, _mm_max_ps,
        _mm_min_ps, _mm_mul_ps, _mm_or_ps, _mm_or_si128, _mm_rsqrt_ps, _mm_set1_epi32,
        _mm_set1_ps, _mm_slli_epi32, _mm_srai_epi32, _mm_sub_epi32, _mm_sub_ps, _mm256_add_epi32,
        _mm256_add_ps, _mm256_and_ps, _mm256_and_si256, _mm256_blendv_ps, _mm256_castps_si256,
        _mm256_castsi256_ps, _mm256_cmp_ps, _mm256_cvtepi32_ps, _mm256_cvtps_epi32, _mm256_div_ps,
        _mm256_fmadd_ps, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_or_ps,
        _mm256_or_si256, _mm256_round_ps, _mm256_rsqrt_ps, _mm256_set1_epi32, _mm256_set1_ps,
        _mm256_slli_epi32, _mm256_srai_epi32, _mm256_sub_epi32, _mm256_sub_ps, _CMP_GT_OQ,
        _CMP_LT_OQ,
    };

    /// 8-wide AVX2+FMA `2^x`.
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` CPU features are enabled.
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
        p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(0.240_226_51));
        p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(0.693_147_18));
        p = _mm256_fmadd_ps(f, p, _mm256_set1_ps(1.0));
        let ni = _mm256_cvtps_epi32(nf);
        let pow2n = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
            ni,
            _mm256_set1_epi32(127),
        )));
        _mm256_and_ps(valid, _mm256_mul_ps(p, pow2n))
    }

    /// 8-wide AVX2+FMA `e^x` using Cody-Waite + Cephes degree-7 FMA.
    ///
    /// # Safety
    /// Caller must ensure `avx2` and `fma` CPU features are enabled.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exp_avx2(x: __m256) -> __m256 {
        let min_x = _mm256_set1_ps(-87.336_55);
        let max_x = _mm256_set1_ps(88.722_84);
        let valid = _mm256_cmp_ps::<_CMP_GT_OQ>(x, min_x);
        let xc = _mm256_min_ps(_mm256_max_ps(x, min_x), max_x);
        let fx = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(xc, _mm256_set1_ps(LOG2_E)),
        );
        let neg_fx = _mm256_sub_ps(_mm256_set1_ps(0.0), fx);
        let r1 = _mm256_fmadd_ps(neg_fx, _mm256_set1_ps(CODY_WAITE_C1), xc);
        let r = _mm256_fmadd_ps(neg_fx, _mm256_set1_ps(CODY_WAITE_C2), r1);
        let mut q = _mm256_fmadd_ps(
            r,
            _mm256_set1_ps(1.987_569_15e-4),
            _mm256_set1_ps(1.398_199_95e-3),
        );
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(8.333_451_91e-3));
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(4.166_579_59e-2));
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(1.666_666_55e-1));
        q = _mm256_fmadd_ps(r, q, _mm256_set1_ps(5.000_000_12e-1));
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
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn erf_avx2(x: __m256) -> __m256 {
        let sign_mask = _mm256_set1_ps(-0.0);
        let sign = _mm256_and_ps(x, sign_mask);
        let ax = _mm256_min_ps(_mm256_and_ps(x, _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF))), _mm256_set1_ps(4.0));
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

    #[inline]
    pub unsafe fn sse2_select(mask: __m128, a: __m128, b: __m128) -> __m128 {
        // SAFETY: SSE2 is mandatory on x86_64.
        unsafe { _mm_or_ps(_mm_and_ps(mask, a), _mm_andnot_ps(mask, b)) }
    }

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
            let mut p = _mm_add_ps(_mm_mul_ps(f, _mm_set1_ps(0.009_618_129)), _mm_set1_ps(0.055_504_11));
            p = _mm_add_ps(_mm_mul_ps(f, p), _mm_set1_ps(0.240_226_51));
            p = _mm_add_ps(_mm_mul_ps(f, p), _mm_set1_ps(0.693_147_18));
            p = _mm_add_ps(_mm_mul_ps(f, p), _mm_set1_ps(1.0));
            let pow2n = _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(ni, _mm_set1_epi32(127))));
            _mm_and_ps(valid, _mm_mul_ps(p, pow2n))
        }
    }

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
            let mut q = _mm_add_ps(_mm_mul_ps(r, _mm_set1_ps(1.987_569_15e-4)), _mm_set1_ps(1.398_199_95e-3));
            q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(8.333_451_91e-3));
            q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(4.166_579_59e-2));
            q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(1.666_666_55e-1));
            q = _mm_add_ps(_mm_mul_ps(r, q), _mm_set1_ps(5.000_000_12e-1));
            let y = _mm_add_ps(_mm_mul_ps(_mm_mul_ps(r, r), q), _mm_add_ps(r, _mm_set1_ps(1.0)));
            let pow2n = _mm_castsi128_ps(_mm_slli_epi32::<23>(_mm_add_epi32(ni, _mm_set1_epi32(127))));
            _mm_and_ps(valid, _mm_mul_ps(y, pow2n))
        }
    }

    #[inline]
    pub unsafe fn log2_sse2(x: __m128) -> __m128 {
        // SAFETY: SSE2 is mandatory on x86_64.
        unsafe {
            let xs = _mm_max_ps(x, _mm_set1_ps(f32::MIN_POSITIVE));
            let bits = _mm_castps_si128(xs);
            let exp_f = _mm_cvtepi32_ps(_mm_sub_epi32(_mm_srai_epi32::<23>(bits), _mm_set1_epi32(127)));
            let mant = _mm_castsi128_ps(_mm_or_si128(
                _mm_and_si128(bits, _mm_set1_epi32(0x007F_FFFF)),
                _mm_set1_epi32(0x3F80_0000),
            ));
            let one = _mm_set1_ps(1.0);
            let t = _mm_div_ps(_mm_sub_ps(mant, one), _mm_add_ps(mant, one));
            let t2 = _mm_mul_ps(t, t);
            let mut p = _mm_add_ps(_mm_mul_ps(t2, _mm_set1_ps(0.412_198_6)), _mm_set1_ps(0.577_078));
            p = _mm_add_ps(_mm_mul_ps(t2, p), _mm_set1_ps(0.961_796_7));
            p = _mm_add_ps(_mm_mul_ps(t2, p), _mm_set1_ps(2.885_39));
            _mm_add_ps(exp_f, _mm_mul_ps(t, p))
        }
    }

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
            let t = _mm_div_ps(one, _mm_add_ps(one, _mm_mul_ps(ax, _mm_set1_ps(0.327_591_1))));
            let mut p = _mm_add_ps(_mm_mul_ps(t, _mm_set1_ps(1.061_405_4)), _mm_set1_ps(-1.453_152));
            p = _mm_add_ps(_mm_mul_ps(t, p), _mm_set1_ps(1.421_413_7));
            p = _mm_add_ps(_mm_mul_ps(t, p), _mm_set1_ps(-0.284_496_72));
            p = _mm_add_ps(_mm_mul_ps(t, p), _mm_set1_ps(0.254_829_6));
            p = _mm_mul_ps(p, t);
            let e = exp_sse2(_mm_sub_ps(_mm_set1_ps(0.0), _mm_mul_ps(ax, ax)));
            _mm_or_ps(_mm_sub_ps(one, _mm_mul_ps(p, e)), sign)
        }
    }

    #[inline]
    pub unsafe fn phi1_neg_sse2(u: __m128) -> __m128 {
        // SAFETY: SSE2 is mandatory on x86_64.
        unsafe {
            let abs_u = _mm_and_ps(u, _mm_castsi128_ps(_mm_set1_epi32(0x7FFF_FFFF)));
            let small = _mm_cmplt_ps(abs_u, _mm_set1_ps(1e-2));
            let one = _mm_set1_ps(1.0);
            let mut poly = _mm_add_ps(_mm_mul_ps(u, _mm_set1_ps(-1.0 / 24.0)), _mm_set1_ps(1.0 / 6.0));
            poly = _mm_add_ps(_mm_mul_ps(u, poly), _mm_set1_ps(-0.5));
            poly = _mm_add_ps(_mm_mul_ps(u, poly), one);
            let u_safe = sse2_select(small, one, u);
            let neg_u = _mm_min_ps(_mm_max_ps(_mm_sub_ps(_mm_set1_ps(0.0), u), _mm_set1_ps(-85.0)), _mm_set1_ps(40.0));
            let exact = _mm_div_ps(_mm_sub_ps(one, exp_sse2(neg_u)), u_safe);
            sse2_select(small, poly, exact)
        }
    }
}

// ---------------------------------------------------------------------------
// Portable 4-Wide Public SIMD Primitives (NEON / SSE2 / WASM128 / Scalar)
// ---------------------------------------------------------------------------

#[inline]
pub fn fast_exp2_x4(x: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; `[f32; 4]` has 4 contiguous floats.
        unsafe {
            let mut out = [0.0f32; 4];
            let v = core::arch::aarch64::vld1q_f32(x.as_ptr());
            core::arch::aarch64::vst1q_f32(out.as_mut_ptr(), neon::exp2q(v));
            out
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64; `[f32; 4]` has 4 contiguous floats.
        unsafe {
            let mut out = [0.0f32; 4];
            let v = core::arch::x86_64::_mm_loadu_ps(x.as_ptr());
            core::arch::x86_64::_mm_storeu_ps(out.as_mut_ptr(), x86::exp2_sse2(v));
            out
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        [
            if x[0] <= -126.0 { 0.0 } else { x[0].min(127.0).exp2() },
            if x[1] <= -126.0 { 0.0 } else { x[1].min(127.0).exp2() },
            if x[2] <= -126.0 { 0.0 } else { x[2].min(127.0).exp2() },
            if x[3] <= -126.0 { 0.0 } else { x[3].min(127.0).exp2() },
        ]
    }
}

#[inline]
pub fn fast_exp_x4(x: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; `[f32; 4]` has 4 contiguous floats.
        unsafe {
            let mut out = [0.0f32; 4];
            let v = core::arch::aarch64::vld1q_f32(x.as_ptr());
            core::arch::aarch64::vst1q_f32(out.as_mut_ptr(), neon::expq(v));
            out
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64.
        unsafe {
            let mut out = [0.0f32; 4];
            let v = core::arch::x86_64::_mm_loadu_ps(x.as_ptr());
            core::arch::x86_64::_mm_storeu_ps(out.as_mut_ptr(), x86::exp_sse2(v));
            out
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        [
            if x[0] <= -87.336_55 { 0.0 } else { x[0].min(88.722_84).exp() },
            if x[1] <= -87.336_55 { 0.0 } else { x[1].min(88.722_84).exp() },
            if x[2] <= -87.336_55 { 0.0 } else { x[2].min(88.722_84).exp() },
            if x[3] <= -87.336_55 { 0.0 } else { x[3].min(88.722_84).exp() },
        ]
    }
}

#[inline]
pub fn fast_log2_x4(x: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            let mut out = [0.0f32; 4];
            let v = core::arch::aarch64::vld1q_f32(x.as_ptr());
            core::arch::aarch64::vst1q_f32(out.as_mut_ptr(), neon::log2q(v));
            out
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64.
        unsafe {
            let mut out = [0.0f32; 4];
            let v = core::arch::x86_64::_mm_loadu_ps(x.as_ptr());
            core::arch::x86_64::_mm_storeu_ps(out.as_mut_ptr(), x86::log2_sse2(v));
            out
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        [
            x[0].max(f32::MIN_POSITIVE).log2(),
            x[1].max(f32::MIN_POSITIVE).log2(),
            x[2].max(f32::MIN_POSITIVE).log2(),
            x[3].max(f32::MIN_POSITIVE).log2(),
        ]
    }
}

#[inline]
pub fn fast_rsqrt_x4(x: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            let mut out = [0.0f32; 4];
            let v = core::arch::aarch64::vld1q_f32(x.as_ptr());
            core::arch::aarch64::vst1q_f32(out.as_mut_ptr(), neon::rsqrtq(v));
            out
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64.
        unsafe {
            let mut out = [0.0f32; 4];
            let v = core::arch::x86_64::_mm_loadu_ps(x.as_ptr());
            core::arch::x86_64::_mm_storeu_ps(out.as_mut_ptr(), x86::rsqrt_sse2(v));
            out
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        [
            1.0 / x[0].max(f32::MIN_POSITIVE).sqrt(),
            1.0 / x[1].max(f32::MIN_POSITIVE).sqrt(),
            1.0 / x[2].max(f32::MIN_POSITIVE).sqrt(),
            1.0 / x[3].max(f32::MIN_POSITIVE).sqrt(),
        ]
    }
}

#[inline]
pub fn fast_erf_x4(x: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            let mut out = [0.0f32; 4];
            let v = core::arch::aarch64::vld1q_f32(x.as_ptr());
            core::arch::aarch64::vst1q_f32(out.as_mut_ptr(), neon::erfq(v));
            out
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64.
        unsafe {
            let mut out = [0.0f32; 4];
            let v = core::arch::x86_64::_mm_loadu_ps(x.as_ptr());
            core::arch::x86_64::_mm_storeu_ps(out.as_mut_ptr(), x86::erf_sse2(v));
            out
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        [
            erf_scalar(x[0]),
            erf_scalar(x[1]),
            erf_scalar(x[2]),
            erf_scalar(x[3]),
        ]
    }
}

#[inline]
pub fn phi1_neg_x4(u: [f32; 4]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            let mut out = [0.0f32; 4];
            let v = core::arch::aarch64::vld1q_f32(u.as_ptr());
            core::arch::aarch64::vst1q_f32(out.as_mut_ptr(), neon::phi1_negq(v));
            out
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64.
        unsafe {
            let mut out = [0.0f32; 4];
            let v = core::arch::x86_64::_mm_loadu_ps(u.as_ptr());
            core::arch::x86_64::_mm_storeu_ps(out.as_mut_ptr(), x86::phi1_neg_sse2(v));
            out
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        [
            phi1_neg_scalar(u[0]),
            phi1_neg_scalar(u[1]),
            phi1_neg_scalar(u[2]),
            phi1_neg_scalar(u[3]),
        ]
    }
}

/// High-throughput 2x-unrolled NEON / 8-wide AVX2 batch `exp2`, `erf`, and `phi1_neg` kernels.
pub fn fast_exp2_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; loop condition guarantees `i + 8 <= n`.
        unsafe {
            use core::arch::aarch64::{vld1q_f32, vst1q_f32};
            while i + 8 <= n {
                let a = neon::exp2q(vld1q_f32(src.as_ptr().add(i)));
                let b = neon::exp2q(vld1q_f32(src.as_ptr().add(i + 4)));
                vst1q_f32(dst.as_mut_ptr().add(i), a);
                vst1q_f32(dst.as_mut_ptr().add(i + 4), b);
                i += 8;
            }
            while i + 4 <= n {
                let a = neon::exp2q(vld1q_f32(src.as_ptr().add(i)));
                vst1q_f32(dst.as_mut_ptr().add(i), a);
                i += 4;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2+FMA verified at runtime; `i + 8 <= n` verified.
            unsafe {
                use core::arch::x86_64::{_mm256_loadu_ps, _mm256_storeu_ps};
                while i + 8 <= n {
                    let v = _mm256_loadu_ps(src.as_ptr().add(i));
                    _mm256_storeu_ps(dst.as_mut_ptr().add(i), x86::exp2_avx2(v));
                    i += 8;
                }
            }
        }
        // SAFETY: SSE2 is mandatory on x86_64; `i + 4 <= n` verified.
        unsafe {
            use core::arch::x86_64::{_mm_loadu_ps, _mm_storeu_ps};
            while i + 4 <= n {
                let v = _mm_loadu_ps(src.as_ptr().add(i));
                _mm_storeu_ps(dst.as_mut_ptr().add(i), x86::exp2_sse2(v));
                i += 4;
            }
        }
    }
    while i < n {
        let x = src[i];
        dst[i] = if x <= -126.0 { 0.0 } else { x.min(127.0).exp2() };
        i += 1;
    }
}

/// High-throughput batch `erf` + `phi1_neg` evaluation for benchmarks and Gaussian/Height fog.
pub fn fast_erf_slice(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; `i + 8 <= n` verified.
        unsafe {
            use core::arch::aarch64::{vld1q_f32, vst1q_f32};
            while i + 8 <= n {
                let a = neon::erfq(vld1q_f32(src.as_ptr().add(i)));
                let b = neon::erfq(vld1q_f32(src.as_ptr().add(i + 4)));
                vst1q_f32(dst.as_mut_ptr().add(i), a);
                vst1q_f32(dst.as_mut_ptr().add(i + 4), b);
                i += 8;
            }
            while i + 4 <= n {
                vst1q_f32(
                    dst.as_mut_ptr().add(i),
                    neon::erfq(vld1q_f32(src.as_ptr().add(i))),
                );
                i += 4;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // SAFETY: AVX2+FMA checked at runtime; `i + 8 <= n` verified.
            unsafe {
                use core::arch::x86_64::{_mm256_loadu_ps, _mm256_storeu_ps};
                while i + 8 <= n {
                    let v = _mm256_loadu_ps(src.as_ptr().add(i));
                    _mm256_storeu_ps(dst.as_mut_ptr().add(i), x86::erf_avx2(v));
                    i += 8;
                }
            }
        }
        // SAFETY: SSE2 is mandatory on x86_64; `i + 4 <= n`.
        unsafe {
            use core::arch::x86_64::{_mm_loadu_ps, _mm_storeu_ps};
            while i + 4 <= n {
                let v = _mm_loadu_ps(src.as_ptr().add(i));
                _mm_storeu_ps(dst.as_mut_ptr().add(i), x86::erf_sse2(v));
                i += 4;
            }
        }
    }
    while i < n {
        dst[i] = erf_scalar(src[i]);
        i += 1;
    }
}

/// Evaluate any normalized phase model across 4 rays simultaneously using `rsqrt^3`
/// (zero `pow`, zero `sqrt`, zero `div` in HG / Cornette-Shanks / Dual-Lobe / Jendersie-d'Eon Mie).
#[inline]
pub fn eval_phase_simd_x4(phase: &PrecomputedPhase, cos_theta: [f32; 4]) -> [f32; 4] {
    let mu = [
        cos_theta[0].clamp(-1.0, 1.0),
        cos_theta[1].clamp(-1.0, 1.0),
        cos_theta[2].clamp(-1.0, 1.0),
        cos_theta[3].clamp(-1.0, 1.0),
    ];
    match phase.mode {
        PHASE_ISOTROPIC => [INV_FOUR_PI; 4],
        PHASE_RAYLEIGH => [
            THREE_OVER_SIXTEEN_PI * (1.0 + mu[0] * mu[0]),
            THREE_OVER_SIXTEEN_PI * (1.0 + mu[1] * mu[1]),
            THREE_OVER_SIXTEEN_PI * (1.0 + mu[2] * mu[2]),
            THREE_OVER_SIXTEEN_PI * (1.0 + mu[3] * mu[3]),
        ],
        PHASE_SCHLICK => {
            let k = phase.g1;
            let num = INV_FOUR_PI * (1.0 - k * k);
            let mut out = [0.0f32; 4];
            for i in 0..4 {
                let d = (1.0 - k * mu[i]).max(1e-4);
                out[i] = num / (d * d);
            }
            out
        }
        PHASE_HG => hg_phase_x4(mu, phase.g1),
        PHASE_CORNETTE_SHANKS => {
            let g = phase.g1;
            let one_g2 = 1.0 + g * g;
            let two_g = 2.0 * g;
            let denom = [
                (one_g2 - two_g * mu[0]).max(1e-4),
                (one_g2 - two_g * mu[1]).max(1e-4),
                (one_g2 - two_g * mu[2]).max(1e-4),
                (one_g2 - two_g * mu[3]).max(1e-4),
            ];
            let r = fast_rsqrt_x4(denom);
            [
                phase.norm_draine * (1.0 + mu[0] * mu[0]) * r[0] * r[0] * r[0],
                phase.norm_draine * (1.0 + mu[1] * mu[1]) * r[1] * r[1] * r[1],
                phase.norm_draine * (1.0 + mu[2] * mu[2]) * r[2] * r[2] * r[2],
                phase.norm_draine * (1.0 + mu[3] * mu[3]) * r[3] * r[3] * r[3],
            ]
        }
        PHASE_DUAL_LOBE_HG => {
            let pf = hg_phase_x4(mu, phase.g1);
            let pb = hg_phase_x4(mu, phase.g2);
            let w = phase.weight;
            let iw = 1.0 - w;
            [
                pf[0] * iw + pb[0] * w,
                pf[1] * iw + pb[1] * w,
                pf[2] * iw + pb[2] * w,
                pf[3] * iw + pb[3] * w,
            ]
        }
        _ => {
            let p_hg = hg_phase_x4(mu, phase.g1);
            let p_d_base = hg_phase_x4(mu, phase.g2);
            let w = phase.weight;
            let iw = 1.0 - w;
            let a = phase.alpha;
            let nd = phase.norm_draine;
            [
                p_hg[0] * iw + p_d_base[0] * (1.0 + a * mu[0] * mu[0]) * nd * w,
                p_hg[1] * iw + p_d_base[1] * (1.0 + a * mu[1] * mu[1]) * nd * w,
                p_hg[2] * iw + p_d_base[2] * (1.0 + a * mu[2] * mu[2]) * nd * w,
                p_hg[3] * iw + p_d_base[3] * (1.0 + a * mu[3] * mu[3]) * nd * w,
            ]
        }
    }
}

#[inline]
pub fn hg_phase_x4(mu: [f32; 4], g: f32) -> [f32; 4] {
    let one_g2 = 1.0 + g * g;
    let two_g = 2.0 * g;
    let num = INV_FOUR_PI * (1.0 - g * g);
    let d = [
        (one_g2 - two_g * mu[0]).max(1e-4),
        (one_g2 - two_g * mu[1]).max(1e-4),
        (one_g2 - two_g * mu[2]).max(1e-4),
        (one_g2 - two_g * mu[3]).max(1e-4),
    ];
    let r = fast_rsqrt_x4(d);
    [
        num * r[0] * r[0] * r[0],
        num * r[1] * r[1] * r[1],
        num * r[2] * r[2] * r[2],
        num * r[3] * r[3] * r[3],
    ]
}

/// Precomputed per-frame CPU context for SIMD & scalar dual-layer height fog batching.
#[derive(Clone, Copy, Debug)]
pub struct SimdHeightFogCtx {
    pub settings: FogSettings,
    pub phase: PrecomputedPhase,
    pub eye_y: f32,
    pub collapsed: [f32; 2],
    pub sun_dir: Vec3,
    pub sun_radiance: Vec3,
    pub sky_color: Vec3,
    pub exclude_distance: f32,
}

impl SimdHeightFogCtx {
    pub fn new(
        settings: FogSettings,
        eye_y: f32,
        sun_dir: Vec3,
        sun_radiance: Vec3,
        sky_color: Vec3,
        exclude_distance: f32,
    ) -> Self {
        let (collapsed, _) = settings.collapsed_origin_densities(eye_y);
        Self {
            settings,
            phase: PrecomputedPhase::from_model(settings.phase),
            eye_y,
            collapsed,
            sun_dir: sun_dir.normalize_or_zero(),
            sun_radiance,
            sky_color,
            exclude_distance: exclude_distance.max(0.0),
        }
    }
}

/// SoA ray packet for SIMD volumetric/fog batch evaluation.
pub struct SimdRayPacket<'a> {
    pub dir_x: &'a [f32],
    pub dir_y: &'a [f32],
    pub dir_z: &'a [f32],
    pub dist: &'a [f32],
}

/// Scalar reference implementation of dual-layer height fog + Mie phase + sky dissolve.
pub fn eval_height_fog_batch_scalar(
    ctx: &SimdHeightFogCtx,
    rays: &SimdRayPacket<'_>,
    out_inscatter: &mut [[f32; 3]],
    out_transmittance: &mut [f32],
) {
    let n = rays
        .dist
        .len()
        .min(rays.dir_x.len())
        .min(rays.dir_y.len())
        .min(rays.dir_z.len())
        .min(out_inscatter.len())
        .min(out_transmittance.len());
    let s = &ctx.settings;
    let t_start = s.start_distance.max(ctx.exclude_distance).max(0.0);
    let min_t = 1.0 - s.max_opacity.clamp(0.0, 1.0);
    let cutoff = s.cutoff_distance;
    for i in 0..n {
        let d = rays.dist[i];
        if d <= t_start || (cutoff > 0.0 && s.curve != FogFalloffCurve::Linear && d > cutoff) {
            out_inscatter[i] = [0.0; 3];
            out_transmittance[i] = 1.0;
            continue;
        }
        let dx = rays.dir_x[i];
        let dy = rays.dir_y[i];
        let dz = rays.dir_z[i];
        let dt = (d - t_start).max(0.0);
        let y_a = ctx.eye_y + t_start * dy;

        let mut tau = 0.0f32;
        for (k, layer) in s.layers.iter().enumerate() {
            if layer.density <= 0.0 {
                continue;
            }
            let sigma_a = if t_start <= 1e-5 {
                ctx.collapsed[k]
            } else {
                layer.density
                    * (-layer.falloff.max(0.0) * (y_a - layer.height))
                        .clamp(-85.0, 40.0)
                        .exp()
            };
            let u = layer.falloff.max(0.0) * dy * dt;
            tau += (sigma_a * dt * phi1_neg_scalar(u)).max(0.0);
        }

        let trans = match s.curve {
            FogFalloffCurve::Exponential => (-tau).exp(),
            FogFalloffCurve::Gaussian => (-(tau * tau)).exp(),
            FogFalloffCurve::Linear => {
                let end = cutoff.max(t_start + 1.0);
                1.0 - ((d - t_start) / (end - t_start)).clamp(0.0, 1.0)
            }
        }
        .max(min_t)
        .clamp(0.0, 1.0);

        let fog_f = 1.0 - trans;
        let mu = dx * ctx.sun_dir.x + dy * ctx.sun_dir.y + dz * ctx.sun_dir.z;
        let phase = ctx.phase.evaluate_scalar(mu);
        let sun_gate = if d > s.sun_inscatter_start {
            let sun_frac = ((d - s.sun_inscatter_start) / dt.max(1e-4)).clamp(0.0, 1.0);
            1.0 - (-(tau * sun_frac)).exp()
        } else {
            0.0
        };
        let sun_add = ctx.sun_radiance * (s.sun_inscatter_intensity * phase * sun_gate);
        let dissolve = (fog_f * fog_f * s.sky_dissolve).clamp(0.0, 1.0);
        let base_col = s.inscatter_color.lerp(ctx.sky_color, dissolve);
        let inscat = base_col * fog_f + sun_add;
        out_inscatter[i] = inscat.to_array();
        out_transmittance[i] = trans;
    }
}

/// Vectorized 4-wide SIMD dual-layer analytic height fog + Mie (`HG + Draine`) + sky dissolve.
pub fn eval_height_fog_batch_simd(
    ctx: &SimdHeightFogCtx,
    rays: &SimdRayPacket<'_>,
    out_inscatter: &mut [[f32; 3]],
    out_transmittance: &mut [f32],
) {
    let n = rays
        .dist
        .len()
        .min(rays.dir_x.len())
        .min(rays.dir_y.len())
        .min(rays.dir_z.len())
        .min(out_inscatter.len())
        .min(out_transmittance.len());
    let s = &ctx.settings;
    let t_start = s.start_distance.max(ctx.exclude_distance).max(0.0);
    let min_t = 1.0 - s.max_opacity.clamp(0.0, 1.0);
    let cutoff = s.cutoff_distance;
    let l0 = s.layers[0];
    let l1 = s.layers[1];
    let use_origin = t_start <= 1e-5;

    let mut i = 0usize;
    while i + 4 <= n {
        let d = [rays.dist[i], rays.dist[i + 1], rays.dist[i + 2], rays.dist[i + 3]];
        let dx = [rays.dir_x[i], rays.dir_x[i + 1], rays.dir_x[i + 2], rays.dir_x[i + 3]];
        let dy = [rays.dir_y[i], rays.dir_y[i + 1], rays.dir_y[i + 2], rays.dir_y[i + 3]];
        let dz = [rays.dir_z[i], rays.dir_z[i + 1], rays.dir_z[i + 2], rays.dir_z[i + 3]];

        let dt = [
            (d[0] - t_start).max(0.0),
            (d[1] - t_start).max(0.0),
            (d[2] - t_start).max(0.0),
            (d[3] - t_start).max(0.0),
        ];
        let mut tau = [0.0f32; 4];

        for (k, layer) in [l0, l1].iter().enumerate() {
            if layer.density <= 0.0 {
                continue;
            }
            let b = layer.falloff.max(0.0);
            let sigma_a = if use_origin {
                [ctx.collapsed[k]; 4]
            } else {
                let e = fast_exp_x4([
                    (-b * (ctx.eye_y + t_start * dy[0] - layer.height)).clamp(-85.0, 40.0),
                    (-b * (ctx.eye_y + t_start * dy[1] - layer.height)).clamp(-85.0, 40.0),
                    (-b * (ctx.eye_y + t_start * dy[2] - layer.height)).clamp(-85.0, 40.0),
                    (-b * (ctx.eye_y + t_start * dy[3] - layer.height)).clamp(-85.0, 40.0),
                ]);
                [
                    layer.density * e[0],
                    layer.density * e[1],
                    layer.density * e[2],
                    layer.density * e[3],
                ]
            };
            let p1 = phi1_neg_x4([
                b * dy[0] * dt[0],
                b * dy[1] * dt[1],
                b * dy[2] * dt[2],
                b * dy[3] * dt[3],
            ]);
            for lane in 0..4 {
                tau[lane] += (sigma_a[lane] * dt[lane] * p1[lane]).max(0.0);
            }
        }

        let raw_t = match s.curve {
            FogFalloffCurve::Exponential => fast_exp_x4([-tau[0], -tau[1], -tau[2], -tau[3]]),
            FogFalloffCurve::Gaussian => fast_exp_x4([
                -(tau[0] * tau[0]),
                -(tau[1] * tau[1]),
                -(tau[2] * tau[2]),
                -(tau[3] * tau[3]),
            ]),
            FogFalloffCurve::Linear => {
                let inv_span = 1.0 / (cutoff.max(t_start + 1.0) - t_start);
                [
                    1.0 - ((d[0] - t_start) * inv_span).clamp(0.0, 1.0),
                    1.0 - ((d[1] - t_start) * inv_span).clamp(0.0, 1.0),
                    1.0 - ((d[2] - t_start) * inv_span).clamp(0.0, 1.0),
                    1.0 - ((d[3] - t_start) * inv_span).clamp(0.0, 1.0),
                ]
            }
        };

        let mu = [
            dx[0] * ctx.sun_dir.x + dy[0] * ctx.sun_dir.y + dz[0] * ctx.sun_dir.z,
            dx[1] * ctx.sun_dir.x + dy[1] * ctx.sun_dir.y + dz[1] * ctx.sun_dir.z,
            dx[2] * ctx.sun_dir.x + dy[2] * ctx.sun_dir.y + dz[2] * ctx.sun_dir.z,
            dx[3] * ctx.sun_dir.x + dy[3] * ctx.sun_dir.y + dz[3] * ctx.sun_dir.z,
        ];
        let phase = eval_phase_simd_x4(&ctx.phase, mu);
        let sun_exp = fast_exp_x4([
            -(tau[0] * ((d[0] - s.sun_inscatter_start) / dt[0].max(1e-4)).clamp(0.0, 1.0)),
            -(tau[1] * ((d[1] - s.sun_inscatter_start) / dt[1].max(1e-4)).clamp(0.0, 1.0)),
            -(tau[2] * ((d[2] - s.sun_inscatter_start) / dt[2].max(1e-4)).clamp(0.0, 1.0)),
            -(tau[3] * ((d[3] - s.sun_inscatter_start) / dt[3].max(1e-4)).clamp(0.0, 1.0)),
        ]);

        for lane in 0..4 {
            let idx = i + lane;
            if d[lane] <= t_start
                || (cutoff > 0.0 && s.curve != FogFalloffCurve::Linear && d[lane] > cutoff)
            {
                out_inscatter[idx] = [0.0; 3];
                out_transmittance[idx] = 1.0;
                continue;
            }
            let trans = raw_t[lane].max(min_t).clamp(0.0, 1.0);
            let fog_f = 1.0 - trans;
            let sun_gate = if d[lane] > s.sun_inscatter_start {
                1.0 - sun_exp[lane]
            } else {
                0.0
            };
            let sun_scale = s.sun_inscatter_intensity * phase[lane] * sun_gate;
            let dissolve = (fog_f * fog_f * s.sky_dissolve).clamp(0.0, 1.0);
            let base = s.inscatter_color.lerp(ctx.sky_color, dissolve);
            out_inscatter[idx] = [
                base.x * fog_f + ctx.sun_radiance.x * sun_scale,
                base.y * fog_f + ctx.sun_radiance.y * sun_scale,
                base.z * fog_f + ctx.sun_radiance.z * sun_scale,
            ];
            out_transmittance[idx] = trans;
        }
        i += 4;
    }

    if i < n {
        let tail = SimdRayPacket {
            dir_x: &rays.dir_x[i..n],
            dir_y: &rays.dir_y[i..n],
            dir_z: &rays.dir_z[i..n],
            dist: &rays.dist[i..n],
        };
        eval_height_fog_batch_scalar(
            ctx,
            &tail,
            &mut out_inscatter[i..n],
            &mut out_transmittance[i..n],
        );
    }
}

/// 4-ray SIMD input bundle for [`eval_local_fog_x4_simd`].
#[derive(Clone, Copy, Debug)]
pub struct LocalFogRayQuad {
    pub origin: Vec3,
    pub dir_x: [f32; 4],
    pub dir_y: [f32; 4],
    pub dir_z: [f32; 4],
    pub max_t: [f32; 4],
}

/// 4-ray SIMD closed-form optical depth evaluation for a single [`LocalFogVolume`]
/// (zero raymarching; uses `fast_erf_x4` for Gaussian spheres and `phi1_neg_x4` for height/OBB).
pub fn eval_local_fog_x4_simd(
    vol: &LocalFogVolume,
    inv_world: &Affine3A,
    uniform_scale: f32,
    rays: &LocalFogRayQuad,
) -> [f32; 4] {
    let o_u = inv_world.transform_point3(rays.origin);
    let m = inv_world.matrix3;
    let mut d_u = [Vec3::ZERO; 4];
    let mut t_start_u = [0.0f32; 4];
    let mut t_end_u = [0.0f32; 4];
    let mut active = [false; 4];

    for k in 0..4 {
        let raw = m * Vec3::new(rays.dir_x[k], rays.dir_y[k], rays.dir_z[k]);
        let len_sq = raw.length_squared();
        if len_sq > 1e-14 && rays.max_t[k] > vol.start_distance {
            let len = len_sq.sqrt();
            d_u[k] = raw / len;
            t_start_u[k] = vol.start_distance.max(0.0) * len;
            t_end_u[k] = rays.max_t[k] * len;
            active[k] = true;
        }
    }
    let scale = uniform_scale.max(1e-4);

    match vol.shape {
        LocalFogShape::SphereGaussian => {
            let inv_sigma = 3.0f32;
            let sigma_g = 1.0 / 3.0;
            let o_len2 = o_u.length_squared();
            let c = o_len2 - 1.0;
            let mut a0 = [0.0f32; 4];
            let mut a1 = [0.0f32; 4];
            let mut d_perp_exp_arg = [0.0f32; 4];
            let mut valid = [false; 4];
            for k in 0..4 {
                if !active[k] {
                    continue;
                }
                let b = d_u[k].dot(o_u);
                let h = b * b - c;
                if h <= 0.0 {
                    continue;
                }
                let sh = h.sqrt();
                let t0 = (-b - sh).clamp(t_start_u[k], t_end_u[k]);
                let t1 = (-b + sh).clamp(t_start_u[k], t_end_u[k]);
                if t1 <= t0 {
                    continue;
                }
                let tc = -b;
                let d_perp_sq = (o_len2 - tc * tc).max(0.0);
                a0[k] = (t0 - tc) * inv_sigma;
                a1[k] = (t1 - tc) * inv_sigma;
                d_perp_exp_arg[k] = -d_perp_sq * inv_sigma * inv_sigma;
                valid[k] = true;
            }
            let erf0 = fast_erf_x4(a0);
            let erf1 = fast_erf_x4(a1);
            let radial_exp = fast_exp_x4(d_perp_exp_arg);
            let pref = vol.radial_density.max(0.0) * SQRT_PI_OVER_2 * sigma_g * scale;
            let mut out = [0.0f32; 4];
            for k in 0..4 {
                if valid[k] {
                    out[k] = pref * radial_exp[k] * (erf1[k] - erf0[k]).max(0.0);
                }
            }
            out
        }
        LocalFogShape::SphereQuadratic => {
            let c = o_u.length_squared() - 1.0;
            let mut tau_r = [0.0f32; 4];
            let mut u_h = [0.0f32; 4];
            let mut exp_h_arg = [0.0f32; 4];
            let mut dt_arr = [0.0f32; 4];
            let mut valid = [false; 4];
            let falloff = vol.height_falloff.max(0.0);
            for k in 0..4 {
                if !active[k] {
                    continue;
                }
                let b = d_u[k].dot(o_u);
                let h = b * b - c;
                if h <= 0.0 {
                    continue;
                }
                let sh = h.sqrt();
                let t0 = (-b - sh).clamp(t_start_u[k], t_end_u[k]);
                let t1 = (-b + sh).clamp(t_start_u[k], t_end_u[k]);
                if t1 <= t0 {
                    continue;
                }
                let int_fn = |t: f32| -(c * t + b * t * t + (t * t * t) / 3.0);
                tau_r[k] = (0.75 * vol.radial_density.max(0.0) * (int_fn(t1) - int_fn(t0))).max(0.0);
                dt_arr[k] = t1 - t0;
                u_h[k] = falloff * d_u[k].y * dt_arr[k];
                exp_h_arg[k] = (-falloff * (o_u.y + t0 * d_u[k].y - vol.height_offset)).clamp(-80.0, 35.0);
                valid[k] = true;
            }
            let p1 = phi1_neg_x4(u_h);
            let exp_h = fast_exp_x4(exp_h_arg);
            let mut tau_h = [0.0f32; 4];
            if vol.height_density > 0.0 {
                for k in 0..4 {
                    if valid[k] {
                        tau_h[k] = (vol.height_density * exp_h[k] * dt_arr[k] * p1[k]).max(0.0);
                    }
                }
            }
            let tr = fast_exp_x4([-tau_r[0], -tau_r[1], -tau_r[2], -tau_r[3]]);
            let th = fast_exp_x4([-tau_h[0], -tau_h[1], -tau_h[2], -tau_h[3]]);
            let mut out = [0.0f32; 4];
            for k in 0..4 {
                if !valid[k] {
                    continue;
                }
                let unit = if tau_r[k] > 0.0 && tau_h[k] > 0.0 {
                    -(1.0 - (1.0 - tr[k]) * (1.0 - th[k])).max(1e-7).ln()
                } else {
                    tau_r[k] + tau_h[k]
                };
                out[k] = unit * scale;
            }
            out
        }
        LocalFogShape::OrientedBox => {
            let mut u_h = [0.0f32; 4];
            let mut exp_arg = [0.0f32; 4];
            let mut dt_arr = [0.0f32; 4];
            let mut valid = [false; 4];
            let falloff = vol.height_falloff.max(0.0);
            let o_arr = o_u.to_array();
            for k in 0..4 {
                if !active[k] {
                    continue;
                }
                let mut t0 = t_start_u[k];
                let mut t1 = t_end_u[k];
                let d_arr = d_u[k].to_array();
                let mut hit = true;
                for axis in 0..3 {
                    let da = d_arr[axis];
                    let oa = o_arr[axis];
                    if da.abs() < 1e-7 {
                        if oa < -1.0 || oa > 1.0 {
                            hit = false;
                            break;
                        }
                    } else {
                        let inv_d = 1.0 / da;
                        let s0 = (-1.0 - oa) * inv_d;
                        let s1 = (1.0 - oa) * inv_d;
                        t0 = t0.max(s0.min(s1));
                        t1 = t1.min(s0.max(s1));
                    }
                }
                if !hit || t1 <= t0 {
                    continue;
                }
                dt_arr[k] = t1 - t0;
                u_h[k] = falloff * d_u[k].y * dt_arr[k];
                exp_arg[k] = (-falloff * (o_u.y + t0 * d_u[k].y - vol.height_offset)).clamp(-80.0, 35.0);
                valid[k] = true;
            }
            let p1 = phi1_neg_x4(u_h);
            let exp_h = fast_exp_x4(exp_arg);
            let base_d = if vol.height_density > 0.0 {
                vol.height_density
            } else {
                vol.radial_density
            }
            .max(0.0);
            let mut out = [0.0f32; 4];
            for k in 0..4 {
                if valid[k] {
                    out[k] = (base_d * exp_h[k] * dt_arr[k] * p1[k]).max(0.0) * scale;
                }
            }
            out
        }
    }
}
