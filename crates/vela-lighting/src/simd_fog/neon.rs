//! `aarch64` NEON 4-wide fog transcendentals.

use super::{CODY_WAITE_C1, CODY_WAITE_C2, EXP_MAX_X, LOG2_E};
use core::arch::aarch64::{
    float32x4_t, vabsq_f32, vaddq_f32, vaddq_s32, vandq_u32, vbslq_f32, vcgtq_f32, vcltq_f32,
    vcvtq_f32_s32, vcvtq_s32_f32, vdivq_f32, vdupq_n_f32, vdupq_n_s32, vdupq_n_u32, vfmaq_f32,
    vmaxq_f32, vminq_f32, vmulq_f32, vnegq_f32, vorrq_u32, vreinterpretq_f32_s32,
    vreinterpretq_f32_u32, vreinterpretq_s32_f32, vreinterpretq_u32_f32, vrndnq_f32, vrsqrteq_f32,
    vrsqrtsq_f32, vshlq_n_s32, vshrq_n_s32, vsubq_f32, vsubq_s32,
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
        p = vfmaq_f32(vdupq_n_f32(0.240_226_5), f, p);
        p = vfmaq_f32(vdupq_n_f32(core::f32::consts::LN_2), f, p);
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
        let max_x = vdupq_n_f32(EXP_MAX_X);
        let valid = vcgtq_f32(x, min_x);
        let xc = vminq_f32(vmaxq_f32(x, min_x), max_x);
        let fx = vrndnq_f32(vmulq_f32(xc, vdupq_n_f32(LOG2_E)));
        let neg_fx = vnegq_f32(fx);
        let r1 = vfmaq_f32(xc, neg_fx, vdupq_n_f32(CODY_WAITE_C1));
        let r = vfmaq_f32(r1, neg_fx, vdupq_n_f32(CODY_WAITE_C2));
        let mut q = vfmaq_f32(vdupq_n_f32(1.398_199_9e-3), r, vdupq_n_f32(1.987_569_1e-4));
        q = vfmaq_f32(vdupq_n_f32(8.333_452e-3), r, q);
        q = vfmaq_f32(vdupq_n_f32(4.166_579_6e-2), r, q);
        q = vfmaq_f32(vdupq_n_f32(1.666_666_6e-1), r, q);
        q = vfmaq_f32(vdupq_n_f32(0.5), r, q);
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
/// Compute both `(phi1(-u), exp(-u))` from a single NEON `expq(-u)` evaluation.
///
/// # Safety
/// NEON is mandatory on `aarch64`; pure register arithmetic.
#[inline]
pub unsafe fn phi1_and_exp_negq(u: float32x4_t) -> (float32x4_t, float32x4_t) {
    // SAFETY: NEON is mandatory on aarch64; register-only math.
    unsafe {
        let small = vcltq_f32(vabsq_f32(u), vdupq_n_f32(1e-2));
        let one = vdupq_n_f32(1.0);
        let mut poly = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), u, vdupq_n_f32(-1.0 / 24.0));
        poly = vfmaq_f32(vdupq_n_f32(-0.5), u, poly);
        poly = vfmaq_f32(one, u, poly);
        let u_safe = vbslq_f32(small, one, u);
        let neg_u = vminq_f32(
            vmaxq_f32(vnegq_f32(u), vdupq_n_f32(-85.0)),
            vdupq_n_f32(40.0),
        );
        let e = expq(neg_u);
        let exact = vdivq_f32(vsubq_f32(one, e), u_safe);
        (vbslq_f32(small, poly, exact), e)
    }
}

/// Evaluate `phi1(-u)` via NEON.
///
/// # Safety
/// Requires NEON (mandatory on `aarch64`).
#[inline]
pub unsafe fn phi1_negq(u: float32x4_t) -> float32x4_t {
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { phi1_and_exp_negq(u).0 }
}
