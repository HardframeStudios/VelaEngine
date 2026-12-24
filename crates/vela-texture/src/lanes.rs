//! Four `f32` lanes: SSE2, NEON or a plain array. A kernel is written once on
//! top of them, so every build runs the same IEEE operations in the same order
//! and gives the same bits. There is no fused multiply-add on purpose.
//!
//! SAFETY of every `unsafe` block here: the `cfg` of its module enables the
//! feature at compile time. Only `load`, `store` and `bytes` touch memory, always
//! 16 bytes behind a reference to an array of that size, unaligned.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub use neon::Lanes;
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_feature = "neon")
)))]
pub use scalar::Lanes;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub use sse2::Lanes;

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub mod sse2 {
    use core::arch::x86_64::*;

    #[derive(Clone, Copy, Debug)]
    pub struct Lanes(pub __m128);

    impl Lanes {
        #[inline(always)]
        pub fn splat(x: f32) -> Self {
            // SAFETY: see the module.
            Self(unsafe { _mm_set1_ps(x) })
        }
        #[inline(always)]
        pub fn load(x: &[f32; 4]) -> Self {
            // SAFETY: see the module.
            Self(unsafe { _mm_loadu_ps(x.as_ptr()) })
        }
        #[inline(always)]
        pub fn store(self, out: &mut [f32; 4]) {
            // SAFETY: see the module.
            unsafe { _mm_storeu_ps(out.as_mut_ptr(), self.0) }
        }
        /// Channel `C` of four RGBA8 texels as 0..=255.
        #[inline(always)]
        pub fn bytes<const C: usize>(px: &[[u8; 4]; 4]) -> Self {
            // SAFETY: see the module.
            unsafe {
                let v = _mm_loadu_si128(px.as_ptr().cast());
                let v = _mm_srl_epi32(v, _mm_cvtsi32_si128(8 * C as i32));
                Self(_mm_cvtepi32_ps(_mm_and_si128(v, _mm_set1_epi32(255))))
            }
        }
        /// Truncate values in `0..2^31`.
        #[inline(always)]
        pub fn index(self) -> [u32; 4] {
            let mut out = [0; 4];
            // SAFETY: see the module.
            unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), _mm_cvttps_epi32(self.0)) };
            out
        }
        #[inline(always)]
        pub fn plus(self, b: Self) -> Self {
            // SAFETY: see the module.
            Self(unsafe { _mm_add_ps(self.0, b.0) })
        }
        #[inline(always)]
        pub fn minus(self, b: Self) -> Self {
            // SAFETY: see the module.
            Self(unsafe { _mm_sub_ps(self.0, b.0) })
        }
        #[inline(always)]
        pub fn times(self, b: Self) -> Self {
            // SAFETY: see the module.
            Self(unsafe { _mm_mul_ps(self.0, b.0) })
        }
        #[inline(always)]
        pub fn over(self, b: Self) -> Self {
            // SAFETY: see the module.
            Self(unsafe { _mm_div_ps(self.0, b.0) })
        }
        #[inline(always)]
        pub fn min(self, b: Self) -> Self {
            // SAFETY: see the module.
            Self(unsafe { _mm_min_ps(self.0, b.0) })
        }
        #[inline(always)]
        pub fn max(self, b: Self) -> Self {
            // SAFETY: see the module.
            Self(unsafe { _mm_max_ps(self.0, b.0) })
        }
        #[inline(always)]
        pub fn sqrt(self) -> Self {
            // SAFETY: see the module.
            Self(unsafe { _mm_sqrt_ps(self.0) })
        }
        /// `self` where `0 < inv < inf`, else `other`.
        #[inline(always)]
        pub fn where_finite(self, inv: Self, other: Self) -> Self {
            // SAFETY: see the module.
            unsafe {
                let ok = _mm_and_ps(
                    _mm_cmpgt_ps(inv.0, _mm_setzero_ps()),
                    _mm_cmplt_ps(inv.0, _mm_set1_ps(f32::INFINITY)),
                );
                Self(_mm_or_ps(
                    _mm_and_ps(ok, self.0),
                    _mm_andnot_ps(ok, other.0),
                ))
            }
        }
        /// Four rows to four columns.
        #[inline(always)]
        pub fn transpose([a, b, c, d]: [Self; 4]) -> [Self; 4] {
            // SAFETY: see the module.
            unsafe {
                let (ab0, ab1) = (_mm_unpacklo_ps(a.0, b.0), _mm_unpackhi_ps(a.0, b.0));
                let (cd0, cd1) = (_mm_unpacklo_ps(c.0, d.0), _mm_unpackhi_ps(c.0, d.0));
                [
                    Self(_mm_movelh_ps(ab0, cd0)),
                    Self(_mm_movehl_ps(cd0, ab0)),
                    Self(_mm_movelh_ps(ab1, cd1)),
                    Self(_mm_movehl_ps(cd1, ab1)),
                ]
            }
        }
    }
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub mod neon {
    use core::arch::aarch64::*;

    #[derive(Clone, Copy, Debug)]
    pub struct Lanes(pub float32x4_t);

    impl Lanes {
        #[inline(always)]
        pub fn splat(x: f32) -> Self {
            // SAFETY: see the module.
            Self(unsafe { vdupq_n_f32(x) })
        }
        #[inline(always)]
        pub fn load(x: &[f32; 4]) -> Self {
            // SAFETY: see the module.
            Self(unsafe { vld1q_f32(x.as_ptr()) })
        }
        #[inline(always)]
        pub fn store(self, out: &mut [f32; 4]) {
            // SAFETY: see the module.
            unsafe { vst1q_f32(out.as_mut_ptr(), self.0) }
        }
        /// Channel `C` of four RGBA8 texels as 0..=255.
        #[inline(always)]
        pub fn bytes<const C: usize>(px: &[[u8; 4]; 4]) -> Self {
            // SAFETY: see the module.
            unsafe {
                let v = vreinterpretq_u32_u8(vld1q_u8(px.as_ptr().cast()));
                let v = vshlq_u32(v, vdupq_n_s32(-8 * C as i32));
                Self(vcvtq_f32_u32(vandq_u32(v, vdupq_n_u32(255))))
            }
        }
        /// Truncate values in `0..2^31`.
        #[inline(always)]
        pub fn index(self) -> [u32; 4] {
            let mut out = [0; 4];
            // SAFETY: see the module.
            unsafe { vst1q_u32(out.as_mut_ptr(), vcvtq_u32_f32(self.0)) };
            out
        }
        #[inline(always)]
        pub fn plus(self, b: Self) -> Self {
            // SAFETY: see the module.
            Self(unsafe { vaddq_f32(self.0, b.0) })
        }
        #[inline(always)]
        pub fn minus(self, b: Self) -> Self {
            // SAFETY: see the module.
            Self(unsafe { vsubq_f32(self.0, b.0) })
        }
        #[inline(always)]
        pub fn times(self, b: Self) -> Self {
            // SAFETY: see the module.
            Self(unsafe { vmulq_f32(self.0, b.0) })
        }
        #[inline(always)]
        pub fn over(self, b: Self) -> Self {
            // SAFETY: see the module.
            Self(unsafe { vdivq_f32(self.0, b.0) })
        }
        #[inline(always)]
        pub fn min(self, b: Self) -> Self {
            // SAFETY: see the module.
            Self(unsafe { vminq_f32(self.0, b.0) })
        }
        #[inline(always)]
        pub fn max(self, b: Self) -> Self {
            // SAFETY: see the module.
            Self(unsafe { vmaxq_f32(self.0, b.0) })
        }
        #[inline(always)]
        pub fn sqrt(self) -> Self {
            // SAFETY: see the module.
            Self(unsafe { vsqrtq_f32(self.0) })
        }
        /// `self` where `0 < inv < inf`, else `other`.
        #[inline(always)]
        pub fn where_finite(self, inv: Self, other: Self) -> Self {
            // SAFETY: see the module.
            unsafe {
                let ok = vandq_u32(
                    vcgtq_f32(inv.0, vdupq_n_f32(0.)),
                    vcltq_f32(inv.0, vdupq_n_f32(f32::INFINITY)),
                );
                Self(vbslq_f32(ok, self.0, other.0))
            }
        }
        /// Four rows to four columns.
        #[inline(always)]
        pub fn transpose([a, b, c, d]: [Self; 4]) -> [Self; 4] {
            // SAFETY: see the module.
            unsafe {
                let (ac0, ac1) = (vzip1q_f32(a.0, c.0), vzip2q_f32(a.0, c.0));
                let (bd0, bd1) = (vzip1q_f32(b.0, d.0), vzip2q_f32(b.0, d.0));
                [
                    Self(vzip1q_f32(ac0, bd0)),
                    Self(vzip2q_f32(ac0, bd0)),
                    Self(vzip1q_f32(ac1, bd1)),
                    Self(vzip2q_f32(ac1, bd1)),
                ]
            }
        }
    }
}

/// Built on every target, so tests can hold the SIMD forms against it.
pub mod scalar {
    #[derive(Clone, Copy, Debug)]
    pub struct Lanes(pub [f32; 4]);

    impl Lanes {
        #[inline(always)]
        pub fn zip(self, b: Self, f: impl Fn(f32, f32) -> f32) -> Self {
            Self(std::array::from_fn(|i| f(self.0[i], b.0[i])))
        }
        #[inline(always)]
        pub fn splat(x: f32) -> Self {
            Self([x; 4])
        }
        #[inline(always)]
        pub fn load(x: &[f32; 4]) -> Self {
            Self(*x)
        }
        #[inline(always)]
        pub fn store(self, out: &mut [f32; 4]) {
            *out = self.0;
        }
        /// Channel `C` of four RGBA8 texels as 0..=255.
        #[inline(always)]
        pub fn bytes<const C: usize>(px: &[[u8; 4]; 4]) -> Self {
            Self(px.map(|p| f32::from(p[C])))
        }
        /// Truncate values in `0..2^31`.
        #[inline(always)]
        pub fn index(self) -> [u32; 4] {
            self.0.map(|x| x as u32)
        }
        #[inline(always)]
        pub fn plus(self, b: Self) -> Self {
            self.zip(b, |a, b| a + b)
        }
        #[inline(always)]
        pub fn minus(self, b: Self) -> Self {
            self.zip(b, |a, b| a - b)
        }
        #[inline(always)]
        pub fn times(self, b: Self) -> Self {
            self.zip(b, |a, b| a * b)
        }
        #[inline(always)]
        pub fn over(self, b: Self) -> Self {
            self.zip(b, |a, b| a / b)
        }
        #[inline(always)]
        pub fn min(self, b: Self) -> Self {
            self.zip(b, f32::min)
        }
        #[inline(always)]
        pub fn max(self, b: Self) -> Self {
            self.zip(b, f32::max)
        }
        #[inline(always)]
        pub fn sqrt(self) -> Self {
            Self(self.0.map(f32::sqrt))
        }
        /// `self` where `0 < inv < inf`, else `other`.
        #[inline(always)]
        pub fn where_finite(self, inv: Self, other: Self) -> Self {
            Self(std::array::from_fn(|i| {
                if inv.0[i] > 0. && inv.0[i] < f32::INFINITY {
                    self.0[i]
                } else {
                    other.0[i]
                }
            }))
        }
        /// Four rows to four columns.
        #[inline(always)]
        pub fn transpose(m: [Self; 4]) -> [Self; 4] {
            std::array::from_fn(|c| Self(m.map(|row| row.0[c])))
        }
    }
}
