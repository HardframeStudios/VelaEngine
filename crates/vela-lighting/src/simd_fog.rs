//! Explicit `unsafe` SIMD transcendental and participating-media kernels for volumetric & fog
//! rendering across `aarch64` NEON, `x86_64` AVX2+FMA / SSE2, and scalar.
//!
//! All `unsafe` blocks carry documented safety invariants; portable fallbacks preserve parity
//! on every architecture without any `#[allow(...)]` suppressions.

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
use crate::volumetric::phi1_neg_scalar;
use crate::volumetric::{
    INV_FOUR_PI, PHASE_CORNETTE_SHANKS, PHASE_DUAL_LOBE_HG, PHASE_HG, PHASE_ISOTROPIC,
    PHASE_RAYLEIGH, PHASE_SCHLICK, PrecomputedPhase, THREE_OVER_SIXTEEN_PI, erf_scalar,
};

pub const LOG2_E: f32 = core::f32::consts::LOG2_E;
/// Cody-Waite high part of `ln 2`: exactly `355 / 512`, so `n * C1` is exact for `|n| < 2^15`.
pub const CODY_WAITE_C1: f32 = 355.0 / 512.0;
pub const CODY_WAITE_C2: f32 = -2.121_944_4e-4;

/// Active hardware SIMD ISA detected for volumetric fog kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VolumetricSimdIsa {
    Neon,
    Avx2Fma,
    Sse2,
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
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            Self::Scalar
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Neon => "ARM64 NEON",
            Self::Avx2Fma => "x86_64 AVX2+FMA",
            Self::Sse2 => "x86_64 SSE2",
            Self::Scalar => "Scalar",
        }
    }
}

// ---------------------------------------------------------------------------
// Hardware SIMD Intrinsics: aarch64 NEON
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
pub mod neon;
#[cfg(target_arch = "aarch64")]
pub mod neon_height;

// ---------------------------------------------------------------------------
// Hardware SIMD Intrinsics: x86_64 AVX2+FMA (8-wide) & SSE2 (4-wide)
// ---------------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
pub mod x86;
#[cfg(target_arch = "x86_64")]
pub mod x86_height;

// ---------------------------------------------------------------------------
// Portable 4-Wide Public SIMD Primitives (NEON / SSE2 / Scalar)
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
            if x[0] <= -126.0 {
                0.0
            } else {
                x[0].min(127.0).exp2()
            },
            if x[1] <= -126.0 {
                0.0
            } else {
                x[1].min(127.0).exp2()
            },
            if x[2] <= -126.0 {
                0.0
            } else {
                x[2].min(127.0).exp2()
            },
            if x[3] <= -126.0 {
                0.0
            } else {
                x[3].min(127.0).exp2()
            },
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
            if x[0] <= -87.336_55 {
                0.0
            } else {
                x[0].min(88.376_25).exp()
            },
            if x[1] <= -87.336_55 {
                0.0
            } else {
                x[1].min(88.376_25).exp()
            },
            if x[2] <= -87.336_55 {
                0.0
            } else {
                x[2].min(88.376_25).exp()
            },
            if x[3] <= -87.336_55 {
                0.0
            } else {
                x[3].min(88.376_25).exp()
            },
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

/// Evaluate both `(phi1(-u), exp(-u))` for 4 lanes using a single SIMD exponential.
#[inline]
pub fn phi1_and_exp_neg_x4(u: [f32; 4]) -> ([f32; 4], [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            let mut p = [0.0f32; 4];
            let mut e = [0.0f32; 4];
            let v = core::arch::aarch64::vld1q_f32(u.as_ptr());
            let (vp, ve) = neon::phi1_and_exp_negq(v);
            core::arch::aarch64::vst1q_f32(p.as_mut_ptr(), vp);
            core::arch::aarch64::vst1q_f32(e.as_mut_ptr(), ve);
            (p, e)
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64.
        unsafe {
            let mut p = [0.0f32; 4];
            let mut e = [0.0f32; 4];
            let v = core::arch::x86_64::_mm_loadu_ps(u.as_ptr());
            let (vp, ve) = x86::phi1_and_exp_neg_sse2(v);
            core::arch::x86_64::_mm_storeu_ps(p.as_mut_ptr(), vp);
            core::arch::x86_64::_mm_storeu_ps(e.as_mut_ptr(), ve);
            (p, e)
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let p = u.map(crate::volumetric::phi1_neg_scalar);
        let e = u.map(|x| (-x).clamp(-85.0, 40.0).exp());
        (p, e)
    }
}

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
            // SAFETY: AVX2+FMA verified at runtime.
            i = unsafe { x86::exp2_slice_avx2(&src[..n], &mut dst[..n]) };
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
        dst[i] = if x <= -126.0 {
            0.0
        } else {
            x.min(127.0).exp2()
        };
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
            // SAFETY: AVX2+FMA checked at runtime.
            i = unsafe { x86::erf_slice_avx2(&src[..n], &mut dst[..n]) };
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

pub mod media;
pub use media::*;
pub mod scatter;
pub use scatter::*;
pub mod shafts;
pub use shafts::*;
