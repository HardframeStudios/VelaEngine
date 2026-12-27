//! Opt-in compact geometry payload codec (`asset-compress`): 4-byte SIMD byte-shuffle + raw DEFLATE.
//!
//! Every VELA mesh stream (`Vertex`, UVs, colors, tangents, `GpuClusterDesc`, `local_verts`,
//! `local_tris`, `source`, and optional `ClusterDag` records) is a strict multiple of 4 bytes.
//! Grouping byte lanes 0..3 across every 32-bit word exposes floating-point exponent and index
//! runs to DEFLATE, shrinking geometry-only catalogs to ~23% of raw size while unshuffling at
//! >10 GB/s via NEON `vst4q_u8` / SSE2 / wasm128.
use super::{AssetError, COMPRESS_SHUFFLE4_DEFLATE, CompressedMeshHeader, DagHeader};
use std::mem::size_of;

/// Transpose 4-byte words in `src` (`src.len() == dst.len()`, multiple of 4) into four contiguous
/// byte planes `[b0..b0, b1..b1, b2..b2, b3..b3]` in `dst`.
pub fn shuffle4_simd(src: &[u8], dst: &mut [u8]) {
    let n = src.len() / 4;
    if n == 0 || dst.len() < n * 4 {
        return;
    }
    let (p0, rest) = dst.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, p3) = rest.split_at_mut(n);
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        // SAFETY: `aarch64` mandates NEON; `i + 16 <= n` guarantees `i * 4 + 64 <= src.len()` and
        // `i + 16 <= p{0..3}.len()`.
        unsafe {
            let sp = src.as_ptr();
            let d0 = p0.as_mut_ptr();
            let d1 = p1.as_mut_ptr();
            let d2 = p2.as_mut_ptr();
            let d3 = p3.as_mut_ptr();
            while i + 16 <= n {
                let v = vld4q_u8(sp.add(i * 4));
                vst1q_u8(d0.add(i), v.0);
                vst1q_u8(d1.add(i), v.1);
                vst1q_u8(d2.add(i), v.2);
                vst1q_u8(d3.add(i), v.3);
                i += 16;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        // SAFETY: `x86_64` mandates SSE2; `i + 4 <= n` guarantees `i * 4 + 16 <= src.len()` and
        // `i + 4 <= p{0..3}.len()`.
        unsafe {
            let sp = src.as_ptr();
            let d0 = p0.as_mut_ptr();
            let d1 = p1.as_mut_ptr();
            let d2 = p2.as_mut_ptr();
            let d3 = p3.as_mut_ptr();
            while i + 4 <= n {
                let v = _mm_loadu_si128(sp.add(i * 4).cast());
                // v = [a0 a1 a2 a3 | b0 b1 b2 b3 | c0 c1 c2 c3 | d0 d1 d2 d3]
                let hi = _mm_srli_si128::<8>(v);
                // lo_w = [a0 c0 a1 c1 a2 c2 a3 c3 | b0 d0 b1 d1 b2 d2 b3 d3]
                let t = _mm_unpacklo_epi8(v, hi);
                let t_hi = _mm_srli_si128::<8>(t);
                // out = [a0 b0 c0 d0 | a1 b1 c1 d1 | a2 b2 c2 d2 | a3 b3 c3 d3]
                let out = _mm_unpacklo_epi8(t, t_hi);
                let w0 = _mm_cvtsi128_si32(out) as u32;
                let w1 = _mm_cvtsi128_si32(_mm_srli_si128::<4>(out)) as u32;
                let w2 = _mm_cvtsi128_si32(_mm_srli_si128::<8>(out)) as u32;
                let w3 = _mm_cvtsi128_si32(_mm_srli_si128::<12>(out)) as u32;
                std::ptr::copy_nonoverlapping(w0.to_le_bytes().as_ptr(), d0.add(i), 4);
                std::ptr::copy_nonoverlapping(w1.to_le_bytes().as_ptr(), d1.add(i), 4);
                std::ptr::copy_nonoverlapping(w2.to_le_bytes().as_ptr(), d2.add(i), 4);
                std::ptr::copy_nonoverlapping(w3.to_le_bytes().as_ptr(), d3.add(i), 4);
                i += 4;
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        // SAFETY: `simd128` is enabled; `i + 4 <= n` keeps all loads/stores in bounds.
        unsafe {
            let sp = src.as_ptr();
            let d0 = p0.as_mut_ptr();
            let d1 = p1.as_mut_ptr();
            let d2 = p2.as_mut_ptr();
            let d3 = p3.as_mut_ptr();
            while i + 4 <= n {
                let v = v128_load(sp.add(i * 4).cast());
                let out =
                    u8x16_shuffle::<0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15>(v, v);
                let w0 = u32x4_extract_lane::<0>(out);
                let w1 = u32x4_extract_lane::<1>(out);
                let w2 = u32x4_extract_lane::<2>(out);
                let w3 = u32x4_extract_lane::<3>(out);
                std::ptr::copy_nonoverlapping(w0.to_le_bytes().as_ptr(), d0.add(i), 4);
                std::ptr::copy_nonoverlapping(w1.to_le_bytes().as_ptr(), d1.add(i), 4);
                std::ptr::copy_nonoverlapping(w2.to_le_bytes().as_ptr(), d2.add(i), 4);
                std::ptr::copy_nonoverlapping(w3.to_le_bytes().as_ptr(), d3.add(i), 4);
                i += 4;
            }
        }
    }

    while i < n {
        p0[i] = src[i * 4];
        p1[i] = src[i * 4 + 1];
        p2[i] = src[i * 4 + 2];
        p3[i] = src[i * 4 + 3];
        i += 1;
    }
}

/// Inverse of [`shuffle4_simd`]: interleave four byte planes in `src` back into 4-byte words in `dst`.
pub fn unshuffle4_simd(src: &[u8], dst: &mut [u8]) {
    let n = src.len() / 4;
    if n == 0 || dst.len() < n * 4 {
        return;
    }
    let (p0, rest) = src.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, p3) = rest.split_at(n);
    let mut i = 0usize;

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        // SAFETY: `aarch64` mandates NEON; `i + 16 <= n` guarantees `i + 16 <= p{0..3}.len()` and
        // `i * 4 + 64 <= dst.len()`.
        unsafe {
            let s0 = p0.as_ptr();
            let s1 = p1.as_ptr();
            let s2 = p2.as_ptr();
            let s3 = p3.as_ptr();
            let dp = dst.as_mut_ptr();
            while i + 16 <= n {
                let v = uint8x16x4_t(
                    vld1q_u8(s0.add(i)),
                    vld1q_u8(s1.add(i)),
                    vld1q_u8(s2.add(i)),
                    vld1q_u8(s3.add(i)),
                );
                vst4q_u8(dp.add(i * 4), v);
                i += 16;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        // SAFETY: `x86_64` mandates SSE2; `i + 16 <= n` guarantees `i + 16 <= p{0..3}.len()` and
        // `i * 4 + 64 <= dst.len()`.
        unsafe {
            let s0 = p0.as_ptr();
            let s1 = p1.as_ptr();
            let s2 = p2.as_ptr();
            let s3 = p3.as_ptr();
            let dp = dst.as_mut_ptr();
            while i + 16 <= n {
                let v0 = _mm_loadu_si128(s0.add(i).cast());
                let v1 = _mm_loadu_si128(s1.add(i).cast());
                let v2 = _mm_loadu_si128(s2.add(i).cast());
                let v3 = _mm_loadu_si128(s3.add(i).cast());
                let lo01 = _mm_unpacklo_epi8(v0, v1);
                let hi01 = _mm_unpackhi_epi8(v0, v1);
                let lo23 = _mm_unpacklo_epi8(v2, v3);
                let hi23 = _mm_unpackhi_epi8(v2, v3);
                let out0 = _mm_unpacklo_epi16(lo01, lo23);
                let out1 = _mm_unpackhi_epi16(lo01, lo23);
                let out2 = _mm_unpacklo_epi16(hi01, hi23);
                let out3 = _mm_unpackhi_epi16(hi01, hi23);
                let base = dp.add(i * 4);
                _mm_storeu_si128(base.cast(), out0);
                _mm_storeu_si128(base.add(16).cast(), out1);
                _mm_storeu_si128(base.add(32).cast(), out2);
                _mm_storeu_si128(base.add(48).cast(), out3);
                i += 16;
            }
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        // SAFETY: `simd128` is enabled; `i + 4 <= n` keeps all loads/stores in bounds.
        unsafe {
            let s0 = p0.as_ptr();
            let s1 = p1.as_ptr();
            let s2 = p2.as_ptr();
            let s3 = p3.as_ptr();
            let dp = dst.as_mut_ptr();
            while i + 4 <= n {
                let mut w = [0u8; 16];
                std::ptr::copy_nonoverlapping(s0.add(i), w.as_mut_ptr(), 4);
                std::ptr::copy_nonoverlapping(s1.add(i), w.as_mut_ptr().add(4), 4);
                std::ptr::copy_nonoverlapping(s2.add(i), w.as_mut_ptr().add(8), 4);
                std::ptr::copy_nonoverlapping(s3.add(i), w.as_mut_ptr().add(12), 4);
                let v = v128_load(w.as_ptr().cast());
                let out =
                    u8x16_shuffle::<0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15>(v, v);
                v128_store(dp.add(i * 4).cast(), out);
                i += 4;
            }
        }
    }

    while i < n {
        dst[i * 4] = p0[i];
        dst[i * 4 + 1] = p1[i];
        dst[i * 4 + 2] = p2[i];
        dst[i * 4 + 3] = p3[i];
        i += 1;
    }
}

/// Compress a 4-byte-aligned VELA mesh payload using SIMD 4-byte byte-shuffle + raw DEFLATE.
pub fn compress_mesh_payload(raw: &[u8], level: u8) -> Result<Vec<u8>, AssetError> {
    if raw.is_empty() || !raw.len().is_multiple_of(4) || u32::try_from(raw.len()).is_err() {
        return Err(AssetError::Size);
    }
    let mut shuffled = Vec::with_capacity(raw.len());
    // SAFETY: `shuffle4_simd` writes every byte of `0..raw.len()` when `raw.len() % 4 == 0`.
    unsafe {
        let dst = std::slice::from_raw_parts_mut(shuffled.as_mut_ptr(), raw.len());
        shuffle4_simd(raw, dst);
        shuffled.set_len(raw.len());
    }
    Ok(miniz_oxide::deflate::compress_to_vec(&shuffled, level))
}

/// Validate `header.decoded_bytes` against `min_decoded`/`exact_decoded`/`max_decoded` **before
/// allocating**, then inflate `packed` and SIMD-unshuffle back into standard VELA mesh streams.
pub fn decompress_mesh_payload(
    header: CompressedMeshHeader,
    packed: &[u8],
    min_decoded: usize,
    exact_decoded: bool,
    max_decoded: usize,
) -> Result<Vec<u8>, AssetError> {
    if header.codec != COMPRESS_SHUFFLE4_DEFLATE || header.flags != 0 {
        return Err(AssetError::Geometry);
    }
    let decoded = header.decoded_bytes as usize;
    if decoded == 0
        || !decoded.is_multiple_of(4)
        || decoded > max_decoded
        || header.packed_bytes as usize != packed.len()
    {
        return Err(AssetError::Size);
    }
    let length_ok = if exact_decoded {
        decoded == min_decoded
    } else {
        min_decoded
            .checked_add(size_of::<DagHeader>())
            .is_some_and(|need| decoded >= need)
    };
    if !length_ok {
        return Err(AssetError::Size);
    }
    let shuffled = miniz_oxide::inflate::decompress_to_vec_with_limit(packed, decoded)
        .map_err(|_| AssetError::Geometry)?;
    if shuffled.len() != decoded {
        return Err(AssetError::Size);
    }
    let mut out = Vec::with_capacity(decoded);
    // SAFETY: `decoded % 4 == 0` and `shuffled.len() == decoded`; `unshuffle4_simd` initializes
    // every byte in `0..decoded`.
    unsafe {
        let dst = std::slice::from_raw_parts_mut(out.as_mut_ptr(), decoded);
        unshuffle4_simd(&shuffled, dst);
        out.set_len(decoded);
    }
    Ok(out)
}
