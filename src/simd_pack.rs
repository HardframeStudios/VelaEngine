//! SIMD-accelerated packing and quantization primitives:
//! - Branchless `snorm16x2` octahedral unit normal encoding & decoding
//! - Conservative upward-rounded `f32 -> f16` (`f32_to_f16_ceil` and 4-wide `f32_to_f16_ceil_x4`)

use crate::simd::rcp_nr_f32;
use glam::Vec3;

/// Encode a unit 3D normal into branchless `snorm16x2` octahedral coordinates (`u32`).
#[inline]
pub fn oct_encode_snorm16x2(n: Vec3) -> u32 {
    let l1 = n.x.abs() + n.y.abs() + n.z.abs();
    if l1 <= 1e-20 {
        return 0;
    }
    let inv_l1 = rcp_nr_f32(l1);
    let mut ox = n.x * inv_l1;
    let mut oy = n.y * inv_l1;
    if n.z < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let old_x = ox;
        ox = (1.0 - oy.abs()) * sx;
        oy = (1.0 - old_x.abs()) * sy;
    }
    let qx = (ox.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    let qy = (oy.clamp(-1.0, 1.0) * 32767.0).round() as i16 as u16 as u32;
    qx | (qy << 16)
}

/// Decode a `snorm16x2` octahedral normal back to a unit `Vec3` (branchless, zero trig, zero `/`).
#[inline]
pub fn oct_decode_snorm16x2(packed: u32) -> Vec3 {
    let qx = (packed & 0xFFFF) as u16 as i16;
    let qy = (packed >> 16) as u16 as i16;
    let scale = 1.0 / 32767.0_f32;
    let mut ox = (qx as f32 * scale).clamp(-1.0, 1.0);
    let mut oy = (qy as f32 * scale).clamp(-1.0, 1.0);
    let oz = 1.0 - ox.abs() - oy.abs();
    let t = (-oz).max(0.0);
    ox += if ox >= 0.0 { -t } else { t };
    oy += if oy >= 0.0 { -t } else { t };
    let v = Vec3::new(ox, oy, oz);
    let len2 = v.length_squared();
    if len2 <= 1e-20 {
        Vec3::Y
    } else {
        v * rcp_nr_f32(len2.sqrt())
    }
}

/// Round a non-negative `f32` upward to the nearest IEEE-754 `f16` bit pattern so
/// quantized AABB half-extents are strictly conservative (`decode(encode_ceil(x)) >= x`).
#[inline]
pub fn f32_to_f16_ceil(v: f32) -> u16 {
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    if v >= 65504.0 {
        return 0x7BFF; // max finite f16
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;
    if exp < -24 {
        return 1; // smallest positive subnormal f16
    }
    if exp < -14 {
        let shift = (-14 - exp) as u32 + 13;
        let full_mant = mant | 0x0080_0000;
        let mut h = (full_mant >> shift) as u16;
        let rem_mask = (1u32 << shift) - 1;
        if (full_mant & rem_mask) != 0 {
            h += 1;
        }
        return h;
    }
    let h_exp = ((exp + 15) as u16) << 10;
    let h_mant = (mant >> 13) as u16;
    let round_up = u16::from((mant & 0x1FFF) != 0);
    (h_exp | h_mant).saturating_add(round_up).min(0x7BFF)
}

/// 4-wide SIMD conservative ceiling `f32 -> f16` conversion, bit-identical to
/// [`f32_to_f16_ceil`] across every IEEE-754 float (normal, zero, subnormal, infinity, NaN).
///
/// Normal positive values in `[2^-14, 65504.0]` satisfy the exact 2-instruction identity
/// `((bits - 0x37FF_E001) >> 13)` (exact ceiling round-up with exponent rebias); `+0.0`
/// is masked to `0` on the same SIMD fast path, and any out-of-range lane falls back to
/// scalar [`f32_to_f16_ceil`].
#[inline]
pub fn f32_to_f16_ceil_x4(v: [f32; 4]) -> [u16; 4] {
    const MIN_NORM: u32 = 0x3880_0000; // 2^-14
    const NORM_SPAN: u32 = 0x0EFF_E000; // 0x477F_E000 (65504.0) - 0x3880_0000
    const CEIL_BIAS: u32 = 0x37FF_E001; // (112 << 23) - 0x1FFF

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; `bits` holds 4 contiguous `u32` and `out` holds 4 `u16`.
        unsafe {
            use core::arch::aarch64::{
                vbicq_u32, vceqq_u32, vcleq_u32, vdupq_n_u32, vld1q_u32, vminvq_u32, vmovn_u32,
                vorrq_u32, vshrq_n_u32, vst1_u16, vsubq_u32,
            };
            let bits = v.map(f32::to_bits);
            let b = vld1q_u32(bits.as_ptr());
            let is_zero = vceqq_u32(b, vdupq_n_u32(0));
            let in_norm = vcleq_u32(vsubq_u32(b, vdupq_n_u32(MIN_NORM)), vdupq_n_u32(NORM_SPAN));
            if vminvq_u32(vorrq_u32(is_zero, in_norm)) != 0 {
                let packed = vbicq_u32(
                    vshrq_n_u32::<13>(vsubq_u32(b, vdupq_n_u32(CEIL_BIAS))),
                    is_zero,
                );
                let mut out = [0u16; 4];
                vst1_u16(out.as_mut_ptr(), vmovn_u32(packed));
                return out;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64; `bits` holds 4 contiguous `u32`.
        unsafe {
            use core::arch::x86_64::{
                _mm_andnot_si128, _mm_cmpeq_epi32, _mm_cmpgt_epi32, _mm_loadu_si128,
                _mm_movemask_epi8, _mm_set1_epi32, _mm_srli_epi32, _mm_storeu_si128, _mm_sub_epi32,
                _mm_xor_si128,
            };
            let bits = v.map(f32::to_bits);
            let b = _mm_loadu_si128(bits.as_ptr().cast());
            let is_zero = _mm_cmpeq_epi32(b, _mm_set1_epi32(0));
            let sign_flip = _mm_set1_epi32(i32::MIN);
            let shifted = _mm_sub_epi32(b, _mm_set1_epi32(MIN_NORM as i32));
            let out_of_norm = _mm_cmpgt_epi32(
                _mm_xor_si128(shifted, sign_flip),
                _mm_set1_epi32((NORM_SPAN ^ 0x8000_0000) as i32),
            );
            if _mm_movemask_epi8(_mm_andnot_si128(is_zero, out_of_norm)) == 0 {
                let packed = _mm_andnot_si128(
                    is_zero,
                    _mm_srli_epi32::<13>(_mm_sub_epi32(b, _mm_set1_epi32(CEIL_BIAS as i32))),
                );
                let mut tmp = [0u32; 4];
                _mm_storeu_si128(tmp.as_mut_ptr().cast(), packed);
                return [tmp[0] as u16, tmp[1] as u16, tmp[2] as u16, tmp[3] as u16];
            }
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: compiled with `simd128`; `bits` holds 4 contiguous `u32`.
        unsafe {
            use core::arch::wasm32::{
                u32x4_all_true, u32x4_eq, u32x4_extract_lane, u32x4_le, u32x4_shr, u32x4_splat,
                u32x4_sub, v128_andnot, v128_load, v128_or,
            };
            let bits = v.map(f32::to_bits);
            let b = v128_load(bits.as_ptr().cast());
            let is_zero = u32x4_eq(b, u32x4_splat(0));
            let in_norm = u32x4_le(u32x4_sub(b, u32x4_splat(MIN_NORM)), u32x4_splat(NORM_SPAN));
            if u32x4_all_true(v128_or(is_zero, in_norm)) {
                let packed =
                    v128_andnot(u32x4_shr(u32x4_sub(b, u32x4_splat(CEIL_BIAS)), 13), is_zero);
                return [
                    u32x4_extract_lane::<0>(packed) as u16,
                    u32x4_extract_lane::<1>(packed) as u16,
                    u32x4_extract_lane::<2>(packed) as u16,
                    u32x4_extract_lane::<3>(packed) as u16,
                ];
            }
        }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    let _ = (MIN_NORM, NORM_SPAN, CEIL_BIAS);
    [
        f32_to_f16_ceil(v[0]),
        f32_to_f16_ceil(v[1]),
        f32_to_f16_ceil(v[2]),
        f32_to_f16_ceil(v[3]),
    ]
}

/// Convert `f32` to IEEE-754 binary16 bits with round-to-nearest-even (matching WGSL `pack2x16float`).
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | u16::from(mant != 0);
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7C00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let full = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let low = full & ((1u32 << shift) - 1);
        let mut m = full >> shift;
        if low > half || (low == half && (m & 1) != 0) {
            m += 1;
        }
        return sign | (m as u16);
    }
    let low = mant & 0x1FFF;
    let mut h = ((e as u32) << 10) | (mant >> 13);
    if low > 0x1000 || (low == 0x1000 && (h & 1) != 0) {
        h += 1;
    }
    if h >= 0x7C00 {
        return sign | 0x7C00;
    }
    sign | (h as u16)
}

/// Convert IEEE-754 binary16 bits to `f32` (matching WGSL `unpack2x16float`).
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1F);
    let mant = u32::from(h & 0x03FF);
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let shift = mant.leading_zeros() - 21;
            let e = (127 - 14) - shift;
            let m = (mant << shift) & 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[inline]
pub fn pack2x16f(a: f32, b: f32) -> u32 {
    u32::from(f32_to_f16(a)) | (u32::from(f32_to_f16(b)) << 16)
}

#[inline]
pub fn unpack2x16f(v: u32) -> [f32; 2] {
    [f16_to_f32(v as u16), f16_to_f32((v >> 16) as u16)]
}

/// Pack a UV translation `[u, v]` (repeat-addressed into `[0, 1)`) into `unorm16x2` (`u32`,
/// low 16 bits = U, high 16 bits = V), matching GLSL `unpackUnorm2x16` / WGSL `unpack2x16unorm`.
#[inline]
pub fn pack_uv_phase(phase: glam::Vec2) -> u32 {
    #[inline]
    fn lane(x: f32) -> u32 {
        if !x.is_finite() {
            return 0;
        }
        let mut f = x - x.floor();
        if !(0.0..1.0).contains(&f) {
            f = 0.0;
        }
        ((f * 65535.0 + 0.5) as u32).min(65535)
    }
    lane(phase.x) | (lane(phase.y) << 16)
}

/// Unpack a `unorm16x2` (`u32`) UV phase back into `[0.0, 1.0]` coordinates.
#[inline]
pub fn unpack_uv_phase(packed: u32) -> glam::Vec2 {
    glam::Vec2::new(
        (packed & 0xFFFF) as f32 * (1.0 / 65535.0),
        (packed >> 16) as f32 * (1.0 / 65535.0),
    )
}

/// Scalar reference for [`pack_uv_phases_unorm16x2`].
pub fn pack_uv_phases_scalar(dst: &mut [u32], src: &[glam::Vec2]) {
    for (out, &phase) in dst.iter_mut().zip(src) {
        *out = pack_uv_phase(phase);
    }
}

/// Pack eight UV pairs at a time, retaining the scalar multiply-then-add rounding.
///
/// # Safety
/// The CPU must support AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub fn pack_uv_phases_avx2(dst: &mut [[u32; 8]], src: &[[glam::Vec2; 8]]) {
    use core::arch::x86_64::*;
    let one = _mm256_set1_ps(1.);
    let scale = _mm256_set1_ps(65535.);
    let half = _mm256_set1_ps(0.5);
    for (out, phases) in dst.iter_mut().zip(src) {
        let [a, b] = [0, 4].map(|offset| {
            // SAFETY: Vec2 is a repr(C) pair of f32s. Each unaligned load
            // covers four complete pairs within this eight-element block.
            let v = unsafe { _mm256_loadu_ps(phases.as_ptr().add(offset).cast()) };
            let frac = _mm256_sub_ps(v, _mm256_floor_ps(v));
            // Finite fractions are nonnegative. Reject NaNs (including inf - inf)
            // and tiny negative inputs whose fraction rounded up to exactly one.
            let wrapped = _mm256_and_ps(frac, _mm256_cmp_ps::<_CMP_LT_OQ>(frac, one));
            _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(wrapped, scale), half))
        });
        // PACKUSDW acts on each 128-bit half: restore the original pair order.
        let words = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi32(a, b));
        // SAFETY: `out` has eight u32s; an unaligned store writes exactly 32 bytes.
        unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), words) };
    }
}

/// Pack two interleaved UV pairs into the low 64 bits on baseline x86-64.
///
/// # Safety
/// Requires SSE2, guaranteed by the x86-64 baseline.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "sse2")]
pub fn pack_uv_pairs_sse2(v: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128i {
    use core::arch::x86_64::*;
    let one = _mm_set1_ps(1.);
    // The ordered magnitude test rejects infinities, NaNs and numbers too
    // large to have a fractional part, keeping truncation in i32 range.
    let abs = _mm_andnot_ps(_mm_set1_ps(-0.), v);
    let clean = _mm_and_ps(_mm_cmplt_ps(abs, _mm_set1_ps(8388608.)), v);
    let trunc = _mm_cvtepi32_ps(_mm_cvttps_epi32(clean));
    let floor = _mm_sub_ps(trunc, _mm_and_ps(_mm_cmpgt_ps(trunc, clean), one));
    let frac = _mm_sub_ps(clean, floor);
    let wrapped = _mm_and_ps(_mm_cmplt_ps(frac, one), frac);
    let scaled = _mm_add_ps(_mm_mul_ps(wrapped, _mm_set1_ps(65535.)), _mm_set1_ps(0.5));
    // Sign-extend the low words so SSE2's signed pack preserves all 16 bits.
    let signed = _mm_srai_epi32::<16>(_mm_slli_epi32::<16>(_mm_cvttps_epi32(scaled)));
    _mm_packs_epi32(signed, signed)
}

/// Pack eight UV pairs at a time on ARM64 NEON, retaining the scalar multiply-then-add rounding.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
pub fn pack_uv_phases_neon(dst: &mut [[u32; 8]], src: &[[glam::Vec2; 8]]) {
    use core::arch::aarch64::*;
    // SAFETY: NEON is mandatory on aarch64. `glam::Vec2` is `#[repr(C)] { x: f32, y: f32 }`,
    // so each 8-element block is 16 contiguous `f32`s and each output block is 16 `u16`s.
    unsafe {
        let one = vdupq_n_f32(1.0);
        let half = vdupq_n_f32(0.5);
        let scale = vdupq_n_f32(65535.0);
        for (out, block) in dst.iter_mut().zip(src) {
            let p = block.as_ptr().cast::<f32>();
            let v0 = vld1q_f32(p);
            let v1 = vld1q_f32(p.add(4));
            let v2 = vld1q_f32(p.add(8));
            let v3 = vld1q_f32(p.add(12));
            let f0 = vsubq_f32(v0, vrndmq_f32(v0));
            let f1 = vsubq_f32(v1, vrndmq_f32(v1));
            let f2 = vsubq_f32(v2, vrndmq_f32(v2));
            let f3 = vsubq_f32(v3, vrndmq_f32(v3));
            // Finite fractions satisfy `frac >= 0.0`. Ordered `< 1.0` rejects both
            // NaN (`inf - inf` or NaN input) and tiny negatives rounding up to `1.0`.
            let w0 =
                vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(f0), vcltq_f32(f0, one)));
            let w1 =
                vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(f1), vcltq_f32(f1, one)));
            let w2 =
                vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(f2), vcltq_f32(f2, one)));
            let w3 =
                vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(f3), vcltq_f32(f3, one)));
            let u0 = vcvtq_u32_f32(vaddq_f32(vmulq_f32(w0, scale), half));
            let u1 = vcvtq_u32_f32(vaddq_f32(vmulq_f32(w1, scale), half));
            let u2 = vcvtq_u32_f32(vaddq_f32(vmulq_f32(w2, scale), half));
            let u3 = vcvtq_u32_f32(vaddq_f32(vmulq_f32(w3, scale), half));
            let q0 = vqmovn_high_u32(vqmovn_u32(u0), u1);
            let q1 = vqmovn_high_u32(vqmovn_u32(u2), u3);
            let op = out.as_mut_ptr().cast::<u16>();
            vst1q_u16(op, q0);
            vst1q_u16(op.add(8), q1);
        }
    }
}

/// Batch-pack per-instance UV phase translations into `unorm16x2` words using
/// AVX2, SSE2, NEON or wasm SIMD with bit-exact tail handling.
pub fn pack_uv_phases_unorm16x2(dst: &mut [u32], src: &[glam::Vec2]) {
    let n = dst.len().min(src.len());
    let mut i = 0usize;

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        if n >= 8 {
            let (blocks, _) = dst[..n].as_chunks_mut::<8>();
            pack_uv_phases_neon(blocks, src[..n].as_chunks::<8>().0);
            i = blocks.len() * 8;
        }
        // SAFETY: NEON is mandatory on aarch64; `i + 4 <= n` and `i + 2 <= n` bound all
        // contiguous `Vec2` (`#[repr(C)]`) loads and `u16` stores within `dst[..n]`/`src[..n]`.
        unsafe {
            let one = vdupq_n_f32(1.0);
            let half = vdupq_n_f32(0.5);
            let scale = vdupq_n_f32(65535.0);
            if i + 4 <= n {
                let p = src.as_ptr().add(i).cast::<f32>();
                let v0 = vld1q_f32(p);
                let v1 = vld1q_f32(p.add(4));
                let f0 = vsubq_f32(v0, vrndmq_f32(v0));
                let f1 = vsubq_f32(v1, vrndmq_f32(v1));
                let w0 =
                    vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(f0), vcltq_f32(f0, one)));
                let w1 =
                    vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(f1), vcltq_f32(f1, one)));
                let u0 = vcvtq_u32_f32(vaddq_f32(vmulq_f32(w0, scale), half));
                let u1 = vcvtq_u32_f32(vaddq_f32(vmulq_f32(w1, scale), half));
                vst1q_u16(
                    dst.as_mut_ptr().add(i).cast::<u16>(),
                    vqmovn_high_u32(vqmovn_u32(u0), u1),
                );
                i += 4;
            }
            if i + 2 <= n {
                let v = vld1q_f32(src.as_ptr().add(i).cast::<f32>());
                let f = vsubq_f32(v, vrndmq_f32(v));
                let w =
                    vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(f), vcltq_f32(f, one)));
                let u = vcvtq_u32_f32(vaddq_f32(vmulq_f32(w, scale), half));
                vst1_u16(dst.as_mut_ptr().add(i).cast::<u16>(), vqmovn_u32(u));
                i += 2;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        if n >= 8 && crate::simd::avx2() {
            let (blocks, _) = dst[..n].as_chunks_mut::<8>();
            // SAFETY: runtime detection above guarantees AVX2.
            unsafe { pack_uv_phases_avx2(blocks, src[..n].as_chunks::<8>().0) };
            i = blocks.len() * 8;
        }
        // SAFETY: SSE2 is mandatory on x86-64. Each iteration reads two
        // repr(C) Vec2 pairs and writes exactly two u32s, bounded by n.
        unsafe {
            while i + 2 <= n {
                let v = _mm_loadu_ps(src.as_ptr().add(i).cast());
                _mm_storel_epi64(dst.as_mut_ptr().add(i).cast(), pack_uv_pairs_sse2(v));
                i += 2;
            }
            if i < n {
                let v = _mm_setr_ps(src[i].x, src[i].y, 0., 0.);
                dst[i] = _mm_cvtsi128_si32(pack_uv_pairs_sse2(v)) as u32;
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let zero = f32x4_splat(0.0);
        let one = f32x4_splat(1.0);
        let half = f32x4_splat(0.5);
        let scale = f32x4_splat(65535.0);
        while i + 2 <= n {
            // SAFETY: `simd128` is enabled; `i + 2 <= n` keeps indices in-bounds.
            unsafe {
                let v = f32x4(
                    src.get_unchecked(i).x,
                    src.get_unchecked(i).y,
                    src.get_unchecked(i + 1).x,
                    src.get_unchecked(i + 1).y,
                );
                let fin = f32x4_eq(f32x4_sub(v, v), zero);
                let clean = v128_bitselect(v, zero, fin);
                let frac_raw = f32x4_sub(clean, f32x4_floor(clean));
                let in_unit = v128_and(f32x4_ge(frac_raw, zero), f32x4_lt(frac_raw, one));
                let frac = v128_bitselect(frac_raw, zero, in_unit);
                let scaled = f32x4_add(f32x4_mul(frac, scale), half);
                let ints = u32x4_trunc_sat_f32x4(scaled);
                let u0 = u32x4_extract_lane::<0>(ints).min(65535);
                let v0 = u32x4_extract_lane::<1>(ints).min(65535);
                let u1 = u32x4_extract_lane::<2>(ints).min(65535);
                let v1 = u32x4_extract_lane::<3>(ints).min(65535);
                *dst.get_unchecked_mut(i) = u0 | (v0 << 16);
                *dst.get_unchecked_mut(i + 1) = u1 | (v1 << 16);
            }
            i += 2;
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    while i < n {
        dst[i] = pack_uv_phase(src[i]);
        i += 1;
    }
}
