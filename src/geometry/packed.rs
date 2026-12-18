//! Allocation-free vertex streams for custom shader contracts (`packed-vertices`).
//!
//! Upload the outputs directly with strides 8, 4 and 4 respectively. Each stream
//! is optional: already encoded attributes can go straight to the GPU. All packers
//! reject mismatched slice lengths before writing. Inputs are assumed finite.

use super::GeometryError;
use crate::cloud::f32_to_f16;

/// Quantize XYZ to `Uint16x4` (W = 0), saturating outside the supplied box.
/// Decode a `uvec4` input `q` with `min_position + vec3(q.xyz) * (extent / 65535.0)`.
/// Use the same box across meshes sharing an edge to avoid opening seams.
/// A flat axis encodes as zero. Negative, non-finite or unscalable extents
/// and non-finite minima return [`GeometryError::InvalidDimension`].
pub fn pack_positions(
    dst: &mut [[u16; 4]],
    src: &[[f32; 3]],
    min: [f32; 3],
    extent: [f32; 3],
) -> Result<(), GeometryError> {
    if dst.len() != src.len() {
        return Err(GeometryError::InvalidVertex);
    }
    let scale = extent.map(|e| if e == 0. { 0. } else { 65535. / e });
    if !min.into_iter().all(f32::is_finite)
        || extent.into_iter().any(|e| !e.is_finite() || e < 0.)
        || !scale.into_iter().all(f32::is_finite)
    {
        return Err(GeometryError::InvalidDimension);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (dst, src) = {
        let (out, dst) = dst.as_chunks_mut::<4>();
        let (input, src) = src.as_chunks::<4>();
        for (block, points) in out.iter_mut().zip(input) {
            // SAFETY: NEON is enabled. Four triples contain exactly 12 floats;
            // the interleaved store fills four non-overlapping 8-byte records.
            unsafe {
                use core::arch::aarch64::*;
                let xyz = vld3q_f32(points.as_ptr().cast());
                let quantize = |v, i: usize| {
                    let delta = vsubq_f32(v, vdupq_n_f32(min[i]));
                    vqmovn_u32(vcvtaq_u32_f32(vmulq_n_f32(delta, scale[i])))
                };
                let result = uint16x4x4_t(
                    quantize(xyz.0, 0),
                    quantize(xyz.1, 1),
                    quantize(xyz.2, 2),
                    vdup_n_u16(0),
                );
                vst4_u16(block.as_mut_ptr().cast(), result);
            }
        }
        (dst, src)
    };
    for (out, point) in dst.iter_mut().zip(src) {
        let [x, y, z]: [_; 3] =
            std::array::from_fn(|i| ((point[i] - min[i]) * scale[i]).round() as u16);
        *out = [x, y, z, 0];
    }
    Ok(())
}

/// Pack unit directions to `Snorm8x4` (W = 0). Components are clamped to
/// [-1, 1] and rounded to the nearest signed byte in [-127, 127]. Normalize
/// the fetched `vec4`'s XYZ in the shader before lighting.
pub fn pack_normals(dst: &mut [[i8; 4]], src: &[[f32; 3]]) -> Result<(), GeometryError> {
    if dst.len() != src.len() {
        return Err(GeometryError::InvalidVertex);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (dst, src) = {
        let (out, dst) = dst.as_chunks_mut::<8>();
        let (input, src) = src.as_chunks::<8>();
        for (block, normals) in out.iter_mut().zip(input) {
            let (lo, hi) = normals.split_at(4);
            // SAFETY: NEON is enabled. Each half contains 12 floats. The
            // interleaved store writes 32 bytes, exactly the output block.
            unsafe {
                use core::arch::aarch64::*;
                let a = vld3q_f32(lo.as_ptr().cast());
                let b = vld3q_f32(hi.as_ptr().cast());
                let bytes = |x, y| {
                    let round = |v| vcvtaq_s32_f32(vmulq_n_f32(v, 127.));
                    let words = vqmovn_high_s32(vqmovn_s32(round(x)), round(y));
                    vmax_s8(vqmovn_s16(words), vdup_n_s8(-127))
                };
                let result = int8x8x4_t(
                    bytes(a.0, b.0),
                    bytes(a.1, b.1),
                    bytes(a.2, b.2),
                    vdup_n_s8(0),
                );
                vst4_s8(block.as_mut_ptr().cast(), result);
            }
        }
        (dst, src)
    };
    for (out, v) in dst.iter_mut().zip(src) {
        let [x, y, z] = v.map(|c| (c.clamp(-1., 1.) * 127.).round() as i8);
        *out = [x, y, z, 0];
    }
    Ok(())
}

/// Convert UVs to `Float16x2` bits with round-to-nearest-even. Tiling and
/// negative coordinates are preserved; binary16 overflow yields infinity.
pub fn pack_uvs(dst: &mut [[u16; 2]], src: &[[f32; 2]]) -> Result<(), GeometryError> {
    if dst.len() != src.len() {
        return Err(GeometryError::InvalidVertex);
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (dst, src) = {
        let (out, dst) = dst.as_chunks_mut::<4>();
        let (input, src) = src.as_chunks::<4>();
        for (block, pairs) in out.iter_mut().zip(input) {
            // SAFETY: NEON is enabled. Each group of four pairs holds eight
            // contiguous input floats and eight writable output halfwords.
            unsafe {
                use core::arch::aarch64::*;
                let v = vld1q_f32_x2(pairs.as_ptr().cast());
                let halves = vcombine_f16(vcvt_f16_f32(v.0), vcvt_f16_f32(v.1));
                vst1q_u16(block.as_mut_ptr().cast(), vreinterpretq_u16_f16(halves));
            }
        }
        (dst, src)
    };
    #[cfg(target_arch = "x86_64")]
    let (dst, src) =
        if std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx") {
            let (out, dst) = dst.as_chunks_mut::<4>();
            let (input, src) = src.as_chunks::<4>();
            // SAFETY: AVX and F16C were detected above.
            unsafe { pack_uv_blocks(out, input) };
            (dst, src)
        } else {
            (dst, src)
        };
    for (out, pair) in dst.iter_mut().zip(src) {
        *out = pair.map(f32_to_f16);
    }
    Ok(())
}

/// Convert the common prefix of two slices of four-vertex blocks.
///
/// # Safety
/// The CPU and OS must support AVX and F16C. Use [`pack_uvs`] for runtime
/// detection, equal-length validation and scalar tail handling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
pub fn pack_uv_blocks(dst: &mut [[[u16; 2]; 4]], src: &[[[f32; 2]; 4]]) {
    use core::arch::x86_64::*;
    for (block, pairs) in dst.iter_mut().zip(src) {
        // SAFETY: unaligned load/store cover precisely eight f32/u16 lanes.
        unsafe {
            let v = _mm256_loadu_ps(pairs.as_ptr().cast());
            _mm_storeu_si128(block.as_mut_ptr().cast(), _mm256_cvtps_ph::<0>(v));
        }
    }
}
