//! SIMD-accelerated quad-grid index generation, geometry attribute/bounds validation,
//! and single-pass parametric [`Geometry::surface_with_uvs`].

use super::{Bounds, Data, Geometry, GeometryError, Vertex, VertexAttributes};
use glam::Vec3;
use std::{mem::MaybeUninit, sync::Arc};

/// Number of indices, checking the last vertex before reserving or writing any output.
#[inline]
pub fn grid_index_count(base: u32, u: u32, v: u32) -> usize {
    if u == 0 || v == 0 {
        return 0;
    }
    let (u, v) = (u64::from(u), u64::from(v));
    let quads = u * v;
    // (u + 1) * (v + 1) - 1, rearranged to fit even for two u32::MAX dimensions.
    assert!(
        quads + u + v <= u64::from(u32::MAX - base),
        "grid vertex index overflow"
    );
    // Quads fit u32 now. On wasm32 a saturated length is rejected by Vec::reserve.
    (quads as usize).saturating_mul(6)
}

/// Fill `u * v * 6` quad indices (`[a, a + 1, b, b, a + 1, b + 1]` per quad) for a `(u+1)×(v+1)`
/// vertex grid starting at `base` using 4-wide SIMD where available and scalar tail fallback.
///
/// # Panics
/// If an index would exceed `u32::MAX` or the output would exceed `Vec`'s capacity limit.
pub fn push_grid_indices_simd(out: &mut Vec<u32>, base: u32, u: u32, v: u32) {
    let total = grid_index_count(base, u, v);
    if total == 0 {
        return;
    }
    let start_len = out.len();
    out.reserve(total);
    let stride = u + 1;
    let dst = out.spare_capacity_mut();
    let mut write_idx = 0usize;

    for y in 0..v {
        let row_base = base + y * stride;
        let mut x = 0u32;

        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            let step4: [u32; 4] = [0, 1, 2, 3];
            // SAFETY: NEON is mandatory on aarch64; `step4` is 4 u32s and `write_idx + 24 <= total <= dst.len()`.
            unsafe {
                let v_stride = vdupq_n_u32(stride);
                let v_one = vdupq_n_u32(1);
                let ramp = vld1q_u32(step4.as_ptr());
                while x + 4 <= u {
                    let a = vaddq_u32(vdupq_n_u32(row_base + x), ramp);
                    let a1 = vaddq_u32(a, v_one);
                    let b = vaddq_u32(a, v_stride);
                    let b1 = vaddq_u32(b, v_one);
                    // Build 4 quads `[a, a1, b, b, a1, b1]` in registers via zip pairs.
                    let q0_lo = vzip1q_u32(a, a1); // [a0, a1_0, a1, a1_1]
                    let q0_hi = vzip2q_u32(a, a1); // [a2, a1_2, a3, a1_3]
                    let bb_lo = vzip1q_u32(b, b); // [b0, b0, b1, b1]
                    let bb_hi = vzip2q_u32(b, b); // [b2, b2, b3, b3]
                    let q2_lo = vzip1q_u32(a1, b1); // [a1_0, b1_0, a1_1, b1_1]
                    let q2_hi = vzip2q_u32(a1, b1); // [a1_2, b1_2, a1_3, b1_3]

                    // Quad 0..3 as 6-u32 blocks = 12 u64 lanes, packed into 6 128-bit stores:
                    let p = dst.as_mut_ptr().add(write_idx).cast::<u32>();
                    let qa0 = vreinterpretq_u32_u64(vzip1q_u64(
                        vreinterpretq_u64_u32(q0_lo),
                        vreinterpretq_u64_u32(bb_lo),
                    )); // [a0, a1_0, b0, b0]
                    let qa1 = vreinterpretq_u32_u64(vzip1q_u64(
                        vreinterpretq_u64_u32(q2_lo),
                        vreinterpretq_u64_u32(vextq_u32::<2>(q0_lo, q0_lo)),
                    )); // [a1_0, b1_0, a1, a1_1]
                    let qa2 = vreinterpretq_u32_u64(vzip2q_u64(
                        vreinterpretq_u64_u32(bb_lo),
                        vreinterpretq_u64_u32(q2_lo),
                    )); // [b1, b1, a1_1, b1_1]
                    let qa3 = vreinterpretq_u32_u64(vzip1q_u64(
                        vreinterpretq_u64_u32(q0_hi),
                        vreinterpretq_u64_u32(bb_hi),
                    )); // [a2, a1_2, b2, b2]
                    let qa4 = vreinterpretq_u32_u64(vzip1q_u64(
                        vreinterpretq_u64_u32(q2_hi),
                        vreinterpretq_u64_u32(vextq_u32::<2>(q0_hi, q0_hi)),
                    )); // [a1_2, b1_2, a3, a1_3]
                    let qa5 = vreinterpretq_u32_u64(vzip2q_u64(
                        vreinterpretq_u64_u32(bb_hi),
                        vreinterpretq_u64_u32(q2_hi),
                    )); // [b3, b3, a1_3, b1_3]
                    vst1q_u32(p, qa0);
                    vst1q_u32(p.add(4), qa1);
                    vst1q_u32(p.add(8), qa2);
                    vst1q_u32(p.add(12), qa3);
                    vst1q_u32(p.add(16), qa4);
                    vst1q_u32(p.add(20), qa5);
                    write_idx += 24;
                    x += 4;
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
            // SAFETY: SSE2 is mandatory on x86_64; every store writes 4 u32s inside `dst[..total]`.
            unsafe {
                let v_stride = _mm_set1_epi32(stride as i32);
                let v_one = _mm_set1_epi32(1);
                let ramp = _mm_setr_epi32(0, 1, 2, 3);
                while x + 4 <= u {
                    let a = _mm_add_epi32(_mm_set1_epi32((row_base + x) as i32), ramp);
                    let a1 = _mm_add_epi32(a, v_one);
                    let b = _mm_add_epi32(a, v_stride);
                    let b1 = _mm_add_epi32(b, v_one);

                    let q0_lo = _mm_unpacklo_epi32(a, a1);
                    let q0_hi = _mm_unpackhi_epi32(a, a1);
                    let bb_lo = _mm_unpacklo_epi32(b, b);
                    let bb_hi = _mm_unpackhi_epi32(b, b);
                    let q2_lo = _mm_unpacklo_epi32(a1, b1);
                    let q2_hi = _mm_unpackhi_epi32(a1, b1);

                    let qa0 = _mm_unpacklo_epi64(q0_lo, bb_lo);
                    let qa1 = _mm_unpacklo_epi64(q2_lo, _mm_srli_si128::<8>(q0_lo));
                    let qa2 = _mm_unpackhi_epi64(bb_lo, q2_lo);
                    let qa3 = _mm_unpacklo_epi64(q0_hi, bb_hi);
                    let qa4 = _mm_unpacklo_epi64(q2_hi, _mm_srli_si128::<8>(q0_hi));
                    let qa5 = _mm_unpackhi_epi64(bb_hi, q2_hi);

                    let p = dst.as_mut_ptr().add(write_idx).cast::<__m128i>();
                    _mm_storeu_si128(p, qa0);
                    _mm_storeu_si128(p.add(1), qa1);
                    _mm_storeu_si128(p.add(2), qa2);
                    _mm_storeu_si128(p.add(3), qa3);
                    _mm_storeu_si128(p.add(4), qa4);
                    _mm_storeu_si128(p.add(5), qa5);
                    write_idx += 24;
                    x += 4;
                }
            }
        }

        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            use core::arch::wasm32::*;
            let v_stride = u32x4_splat(stride);
            let v_one = u32x4_splat(1);
            let ramp = u32x4(0, 1, 2, 3);
            while x + 4 <= u {
                let a = u32x4_add(u32x4_splat(row_base + x), ramp);
                let a1 = u32x4_add(a, v_one);
                let b = u32x4_add(a, v_stride);
                let b1 = u32x4_add(b, v_one);
                let q0_lo = u32x4_shuffle::<0, 4, 1, 5>(a, a1);
                let q0_hi = u32x4_shuffle::<2, 6, 3, 7>(a, a1);
                let bb_lo = u32x4_shuffle::<0, 0, 1, 1>(b, b);
                let bb_hi = u32x4_shuffle::<2, 2, 3, 3>(b, b);
                let q2_lo = u32x4_shuffle::<0, 4, 1, 5>(a1, b1);
                let q2_hi = u32x4_shuffle::<2, 6, 3, 7>(a1, b1);
                // SAFETY: `write_idx + 24 <= total <= dst.len()`.
                unsafe {
                    let p = dst.as_mut_ptr().add(write_idx).cast::<v128>();
                    v128_store(p, u32x4_shuffle::<0, 1, 4, 5>(q0_lo, bb_lo));
                    v128_store(p.add(1), u32x4_shuffle::<0, 1, 6, 7>(q2_lo, q0_lo));
                    v128_store(p.add(2), u32x4_shuffle::<2, 3, 6, 7>(bb_lo, q2_lo));
                    v128_store(p.add(3), u32x4_shuffle::<0, 1, 4, 5>(q0_hi, bb_hi));
                    v128_store(p.add(4), u32x4_shuffle::<0, 1, 6, 7>(q2_hi, q0_hi));
                    v128_store(p.add(5), u32x4_shuffle::<2, 3, 6, 7>(bb_hi, q2_hi));
                }
                write_idx += 24;
                x += 4;
            }
        }

        while x < u {
            let a = row_base + x;
            let b = a + stride;
            let quad = [a, a + 1, b, b, a + 1, b + 1];
            for (k, val) in quad.into_iter().enumerate() {
                dst[write_idx + k] = MaybeUninit::new(val);
            }
            write_idx += 6;
            x += 1;
        }
    }

    debug_assert_eq!(write_idx, total);
    // SAFETY: Every slot in `dst[..total]` was initialized above.
    unsafe {
        out.set_len(start_len + total);
    }
}

/// Scalar reference for [`push_grid_indices_simd`].
pub fn push_grid_indices_scalar(out: &mut Vec<u32>, base: u32, u: u32, v: u32) {
    let total = grid_index_count(base, u, v);
    if total == 0 {
        return;
    }
    let stride = u + 1;
    out.reserve(total);
    for y in 0..v {
        let row_base = base + y * stride;
        for x in 0..u {
            let a = row_base + x;
            let b = a + stride;
            out.extend_from_slice(&[a, a + 1, b, b, a + 1, b + 1]);
        }
    }
}

/// Maximum index value in a non-empty `indices` slice via 4-wide SIMD.
pub fn max_index_simd(indices: &[u32]) -> u32 {
    let (chunks, tail) = indices.as_chunks::<4>();

    #[cfg(target_arch = "aarch64")]
    let mut best = {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; each chunk is 4 readable u32s.
        unsafe {
            let mut acc = vdupq_n_u32(0);
            for chunk in chunks {
                acc = vmaxq_u32(acc, vld1q_u32(chunk.as_ptr()));
            }
            vmaxvq_u32(acc)
        }
    };

    #[cfg(target_arch = "x86_64")]
    let mut best = {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is mandatory on x86_64; flip sign bit for unsigned max via signed compare.
        unsafe {
            let sign = _mm_set1_epi32(i32::MIN);
            let mut acc = sign;
            for chunk in chunks {
                let v = _mm_xor_si128(_mm_loadu_si128(chunk.as_ptr().cast()), sign);
                let gt = _mm_cmpgt_epi32(v, acc);
                acc = _mm_or_si128(_mm_and_si128(gt, v), _mm_andnot_si128(gt, acc));
            }
            let raw = _mm_xor_si128(acc, sign);
            let mut tmp = [0u32; 4];
            _mm_storeu_si128(tmp.as_mut_ptr().cast(), raw);
            tmp[0].max(tmp[1]).max(tmp[2]).max(tmp[3])
        }
    };

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    let mut best = {
        use core::arch::wasm32::*;
        let mut acc = u32x4_splat(0);
        for chunk in chunks {
            // SAFETY: `simd128` is enabled; each chunk is 4 readable u32s.
            let v = unsafe { v128_load(chunk.as_ptr().cast()) };
            acc = u32x4_max(acc, v);
        }
        u32x4_extract_lane::<0>(acc)
            .max(u32x4_extract_lane::<1>(acc))
            .max(u32x4_extract_lane::<2>(acc))
            .max(u32x4_extract_lane::<3>(acc))
    };

    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    let mut best = {
        let mut b = 0u32;
        for chunk in chunks {
            for &v in chunk {
                b = b.max(v);
            }
        }
        b
    };

    for &v in tail {
        best = best.max(v);
    }
    best
}

/// True iff every `f32` in `values` is finite, checked 4-wide via SIMD.
pub fn all_finite_f32_simd(values: &[f32]) -> bool {
    let (chunks, tail) = values.as_chunks::<4>();

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64; `(x - x) == 0.0` iff `x` is finite.
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let mut all_ok = vdupq_n_u32(u32::MAX);
            for chunk in chunks {
                let v = vld1q_f32(chunk.as_ptr());
                all_ok = vandq_u32(all_ok, vceqq_f32(vsubq_f32(v, v), zero));
            }
            if vminvq_u32(all_ok) == 0 {
                return false;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        // SAFETY: SSE2 is mandatory on x86_64; each chunk is 4 readable f32s.
        unsafe {
            let zero = _mm_setzero_ps();
            let mut all_ok = _mm_cmpeq_ps(zero, zero);
            for chunk in chunks {
                let v = _mm_loadu_ps(chunk.as_ptr());
                all_ok = _mm_and_ps(all_ok, _mm_cmpeq_ps(_mm_sub_ps(v, v), zero));
            }
            if _mm_movemask_ps(all_ok) != 0xF {
                return false;
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let zero = f32x4_splat(0.0);
        let mut all_ok = u32x4_splat(u32::MAX);
        for chunk in chunks {
            // SAFETY: `simd128` is enabled; each chunk is 4 readable f32s.
            let v = unsafe { v128_load(chunk.as_ptr().cast()) };
            all_ok = v128_and(all_ok, f32x4_eq(f32x4_sub(v, v), zero));
        }
        if !u32x4_all_true(all_ok) {
            return false;
        }
    }

    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    for chunk in chunks {
        if chunk.iter().any(|x| !x.is_finite()) {
            return false;
        }
    }

    tail.iter().all(|x| x.is_finite())
}

/// Validate all vertex positions (finite) & normals (normalizable) and compute exact AABB bounds,
/// accelerating normal-range vertices 4-wide with SIMD while falling back to scalar on edge values.
pub fn validate_vertices_and_bounds_simd(vertices: &[Vertex]) -> Option<Bounds> {
    if vertices.is_empty() {
        return None;
    }
    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);

    #[cfg(target_arch = "aarch64")]
    let tail_start = {
        use core::arch::aarch64::*;
        let (chunks, _) = vertices.as_chunks::<4>();
        // SAFETY: NEON is mandatory on aarch64; each `[Vertex; 4]` is 24 contiguous f32s.
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let lo_len2 = vdupq_n_f32(1e-30);
            let hi_len2 = vdupq_n_f32(1e30);
            let mut min_x = vdupq_n_f32(f32::INFINITY);
            let mut min_y = min_x;
            let mut min_z = min_x;
            let mut max_x = vdupq_n_f32(f32::NEG_INFINITY);
            let mut max_y = max_x;
            let mut max_z = max_x;
            for block in chunks {
                let px_arr = [
                    block[0].position[0],
                    block[1].position[0],
                    block[2].position[0],
                    block[3].position[0],
                ];
                let py_arr = [
                    block[0].position[1],
                    block[1].position[1],
                    block[2].position[1],
                    block[3].position[1],
                ];
                let pz_arr = [
                    block[0].position[2],
                    block[1].position[2],
                    block[2].position[2],
                    block[3].position[2],
                ];
                let nx_arr = [
                    block[0].normal[0],
                    block[1].normal[0],
                    block[2].normal[0],
                    block[3].normal[0],
                ];
                let ny_arr = [
                    block[0].normal[1],
                    block[1].normal[1],
                    block[2].normal[1],
                    block[3].normal[1],
                ];
                let nz_arr = [
                    block[0].normal[2],
                    block[1].normal[2],
                    block[2].normal[2],
                    block[3].normal[2],
                ];
                let px = vld1q_f32(px_arr.as_ptr());
                let py = vld1q_f32(py_arr.as_ptr());
                let pz = vld1q_f32(pz_arr.as_ptr());
                let nx = vld1q_f32(nx_arr.as_ptr());
                let ny = vld1q_f32(ny_arr.as_ptr());
                let nz = vld1q_f32(nz_arr.as_ptr());

                let p_fin = vandq_u32(
                    vandq_u32(
                        vceqq_f32(vsubq_f32(px, px), zero),
                        vceqq_f32(vsubq_f32(py, py), zero),
                    ),
                    vceqq_f32(vsubq_f32(pz, pz), zero),
                );
                let len2 = vfmaq_f32(vfmaq_f32(vmulq_f32(nx, nx), ny, ny), nz, nz);
                let n_ok = vandq_u32(vcgeq_f32(len2, lo_len2), vcleq_f32(len2, hi_len2));
                if vminvq_u32(vandq_u32(p_fin, n_ok)) == 0 {
                    for v in block {
                        let p = Vec3::from(v.position);
                        if !p.is_finite() || Vec3::from(v.normal).try_normalize().is_none() {
                            return None;
                        }
                    }
                }
                min_x = vminq_f32(min_x, px);
                min_y = vminq_f32(min_y, py);
                min_z = vminq_f32(min_z, pz);
                max_x = vmaxq_f32(max_x, px);
                max_y = vmaxq_f32(max_y, py);
                max_z = vmaxq_f32(max_z, pz);
            }
            if !chunks.is_empty() {
                min = Vec3::new(vminvq_f32(min_x), vminvq_f32(min_y), vminvq_f32(min_z));
                max = Vec3::new(vmaxvq_f32(max_x), vmaxvq_f32(max_y), vmaxvq_f32(max_z));
            }
        }
        chunks.len() * 4
    };

    #[cfg(target_arch = "x86_64")]
    let tail_start = {
        use core::arch::x86_64::*;
        let (chunks, _) = vertices.as_chunks::<4>();
        // SAFETY: SSE2 is mandatory on x86_64.
        unsafe {
            let zero = _mm_setzero_ps();
            let lo_len2 = _mm_set1_ps(1e-30);
            let hi_len2 = _mm_set1_ps(1e30);
            let mut min_x = _mm_set1_ps(f32::INFINITY);
            let mut min_y = min_x;
            let mut min_z = min_x;
            let mut max_x = _mm_set1_ps(f32::NEG_INFINITY);
            let mut max_y = max_x;
            let mut max_z = max_x;
            for block in chunks {
                let px = _mm_setr_ps(
                    block[0].position[0],
                    block[1].position[0],
                    block[2].position[0],
                    block[3].position[0],
                );
                let py = _mm_setr_ps(
                    block[0].position[1],
                    block[1].position[1],
                    block[2].position[1],
                    block[3].position[1],
                );
                let pz = _mm_setr_ps(
                    block[0].position[2],
                    block[1].position[2],
                    block[2].position[2],
                    block[3].position[2],
                );
                let nx = _mm_setr_ps(
                    block[0].normal[0],
                    block[1].normal[0],
                    block[2].normal[0],
                    block[3].normal[0],
                );
                let ny = _mm_setr_ps(
                    block[0].normal[1],
                    block[1].normal[1],
                    block[2].normal[1],
                    block[3].normal[1],
                );
                let nz = _mm_setr_ps(
                    block[0].normal[2],
                    block[1].normal[2],
                    block[2].normal[2],
                    block[3].normal[2],
                );
                let p_fin = _mm_and_ps(
                    _mm_and_ps(
                        _mm_cmpeq_ps(_mm_sub_ps(px, px), zero),
                        _mm_cmpeq_ps(_mm_sub_ps(py, py), zero),
                    ),
                    _mm_cmpeq_ps(_mm_sub_ps(pz, pz), zero),
                );
                let len2 = _mm_add_ps(
                    _mm_add_ps(_mm_mul_ps(nx, nx), _mm_mul_ps(ny, ny)),
                    _mm_mul_ps(nz, nz),
                );
                let n_ok = _mm_and_ps(_mm_cmpge_ps(len2, lo_len2), _mm_cmple_ps(len2, hi_len2));
                if _mm_movemask_ps(_mm_and_ps(p_fin, n_ok)) != 0xF {
                    for v in block {
                        let p = Vec3::from(v.position);
                        if !p.is_finite() || Vec3::from(v.normal).try_normalize().is_none() {
                            return None;
                        }
                    }
                }
                min_x = _mm_min_ps(min_x, px);
                min_y = _mm_min_ps(min_y, py);
                min_z = _mm_min_ps(min_z, pz);
                max_x = _mm_max_ps(max_x, px);
                max_y = _mm_max_ps(max_y, py);
                max_z = _mm_max_ps(max_z, pz);
            }
            if !chunks.is_empty() {
                let mut mn = [[0.0f32; 4]; 3];
                let mut mx = [[0.0f32; 4]; 3];
                _mm_storeu_ps(mn[0].as_mut_ptr(), min_x);
                _mm_storeu_ps(mn[1].as_mut_ptr(), min_y);
                _mm_storeu_ps(mn[2].as_mut_ptr(), min_z);
                _mm_storeu_ps(mx[0].as_mut_ptr(), max_x);
                _mm_storeu_ps(mx[1].as_mut_ptr(), max_y);
                _mm_storeu_ps(mx[2].as_mut_ptr(), max_z);
                min = Vec3::new(
                    mn[0][0].min(mn[0][1]).min(mn[0][2]).min(mn[0][3]),
                    mn[1][0].min(mn[1][1]).min(mn[1][2]).min(mn[1][3]),
                    mn[2][0].min(mn[2][1]).min(mn[2][2]).min(mn[2][3]),
                );
                max = Vec3::new(
                    mx[0][0].max(mx[0][1]).max(mx[0][2]).max(mx[0][3]),
                    mx[1][0].max(mx[1][1]).max(mx[1][2]).max(mx[1][3]),
                    mx[2][0].max(mx[2][1]).max(mx[2][2]).max(mx[2][3]),
                );
            }
        }
        chunks.len() * 4
    };

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let tail_start = 0;

    for v in &vertices[tail_start..] {
        let p = Vec3::from(v.position);
        if !p.is_finite() || Vec3::from(v.normal).try_normalize().is_none() {
            return None;
        }
        min = min.min(p);
        max = max.max(p);
    }
    Some(Bounds::from_min_max(min, max))
}

impl Geometry {
    /// Build a `(columns + 1) × (rows + 1)` surface grid sampled by exact integer `(column, row)`
    /// indices (`column in 0..=columns`, `row in 0..=rows`), preserving independent UVs on
    /// coincident seam vertices without welding or float-to-index rounding.
    pub fn surface_grid_with_uvs(
        columns: u32,
        rows: u32,
        mut sample: impl FnMut(u32, u32) -> (Vertex, [f32; 2]),
    ) -> Result<Self, GeometryError> {
        if columns == 0 || rows == 0 {
            return Err(GeometryError::Empty);
        }
        if columns as u64 * rows as u64 > u32::MAX as u64 / 6 {
            return Err(GeometryError::TooLarge);
        }
        let vert_count = ((columns + 1) * (rows + 1)) as usize;
        let index_count = (columns * rows * 6) as usize;
        let mut vertices = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();
        vertices
            .try_reserve_exact(vert_count)
            .map_err(|_| GeometryError::TooLarge)?;
        uvs.try_reserve_exact(vert_count)
            .map_err(|_| GeometryError::TooLarge)?;
        indices
            .try_reserve_exact(index_count)
            .map_err(|_| GeometryError::TooLarge)?;
        for row in 0..=rows {
            for col in 0..=columns {
                let (vert, uv) = sample(col, row);
                vertices.push(vert);
                uvs.push(uv);
            }
        }
        push_grid_indices_simd(&mut indices, 0, columns, rows);
        // Indices are guaranteed in `0..vert_count` and multiple of 3; validate vertices & UVs via SIMD.
        if !all_finite_f32_simd(uvs.as_flattened()) {
            return Err(GeometryError::InvalidVertex);
        }
        let bounds =
            validate_vertices_and_bounds_simd(&vertices).ok_or(GeometryError::InvalidVertex)?;
        Ok(Self(Arc::new(Data {
            #[cfg(feature = "gpu-skinning")]
            pose_bounds: None,
            vertices: Arc::from(vertices),
            indices: Arc::from(indices),
            bounds,
            attributes: VertexAttributes {
                uvs: Some(Arc::from(uvs)),
                ..Default::default()
            },
            #[cfg(feature = "virtual-geometry")]
            clusters: None,
        })))
    }

    /// A regular grid on `[0, 1]²` writing caller-provided UVs directly into the same
    /// preallocated buffer (`du × dv` is the outward winding). Keeps duplicate boundary
    /// vertices whose positions and normals coincide while UVs differ (e.g. wrap repeats).
    /// For discrete profile tables, prefer [`Self::surface_grid_with_uvs`] to receive exact
    /// integer `(column, row)` indices directly.
    pub fn surface_with_uvs(
        u: u32,
        v: u32,
        mut sample: impl FnMut(f32, f32) -> (Vertex, [f32; 2]),
    ) -> Result<Self, GeometryError> {
        let inv_u = 1.0 / u.max(1) as f32;
        let inv_v = 1.0 / v.max(1) as f32;
        Self::surface_grid_with_uvs(u, v, |x, y| {
            let uf = if x == u { 1.0 } else { x as f32 * inv_u };
            let vf = if y == v { 1.0 } else { y as f32 * inv_v };
            sample(uf, vf)
        })
    }
}
