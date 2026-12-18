//! Compare four-wide conversion with interleaved or separate output stores.
use crate::packing::{EXTENT, Interleaved, MIN, median_ms};
use core::arch::aarch64::*;
use std::hint::black_box;

#[inline]
#[target_feature(enable = "neon")]
pub fn position(input: &[[f32; 3]; 4]) -> uint16x4x4_t {
    // SAFETY: four tightly packed triples contain exactly twelve f32s. NEON is enabled.
    let xyz = unsafe { vld3q_f32(input.as_ptr().cast()) };
    let convert = |v, i: usize| {
        let offset = vsubq_f32(v, vdupq_n_f32(MIN[i]));
        vqmovn_u32(vcvtaq_u32_f32(vmulq_n_f32(offset, 65535. / EXTENT[i])))
    };
    uint16x4x4_t(
        convert(xyz.0, 0),
        convert(xyz.1, 1),
        convert(xyz.2, 2),
        vdup_n_u16(0),
    )
}

#[inline]
#[target_feature(enable = "neon")]
pub fn normal(input: &[[f32; 3]; 4]) -> uint32x4_t {
    // SAFETY: four tightly packed triples contain exactly twelve f32s. NEON is enabled.
    let xyz = unsafe { vld3q_f32(input.as_ptr().cast()) };
    let byte = |v| {
        let i = vcvtaq_s32_f32(vmulq_n_f32(v, 127.));
        let clamped = vmaxq_s32(vdupq_n_s32(-127), vminq_s32(i, vdupq_n_s32(127)));
        vandq_u32(vreinterpretq_u32_s32(clamped), vdupq_n_u32(255))
    };
    vorrq_u32(
        byte(xyz.0),
        vorrq_u32(
            vshlq_n_u32::<8>(byte(xyz.1)),
            vshlq_n_u32::<16>(byte(xyz.2)),
        ),
    )
}

#[inline]
#[target_feature(enable = "neon")]
pub fn uv(input: &[[f32; 2]; 4]) -> uint32x4_t {
    // SAFETY: four pairs contain eight contiguous f32s. NEON is enabled.
    let rows = unsafe { vld1q_f32_x2(input.as_ptr().cast()) };
    vreinterpretq_u32_f16(vcombine_f16(vcvt_f16_f32(rows.0), vcvt_f16_f32(rows.1)))
}

#[target_feature(enable = "neon")]
pub fn compare(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    reference: &[Interleaved],
) -> anyhow::Result<[f64; 2]> {
    let mut vertices = vec![Interleaved::default(); reference.len()];
    let mut p = vec![[0u16; 4]; reference.len()];
    let mut n = vec![[0i8; 4]; reference.len()];
    let mut t = vec![[0u16; 2]; reference.len()];
    let positions = positions.as_chunks::<4>().0;
    let normals = normals.as_chunks::<4>().0;
    let uvs = uvs.as_chunks::<4>().0;
    let interleaved = median_ms(|| {
        for (((dst, xyz), dir), tex) in vertices
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(positions)
            .zip(normals)
            .zip(uvs)
        {
            let q = position(xyz);
            let xy =
                vreinterpretq_u32_u16(vzip1q_u16(vcombine_u16(q.0, q.0), vcombine_u16(q.1, q.1)));
            let out = uint32x4x4_t(xy, vmovl_u16(q.2), normal(dir), uv(tex));
            // SAFETY: four 16-byte repr(C) records, unaligned store, all bit patterns valid.
            unsafe { vst4q_u32(dst.as_mut_ptr().cast(), out) };
        }
        black_box(&vertices);
    });
    let streams = median_ms(|| {
        for (dst, xyz) in p.as_chunks_mut::<4>().0.iter_mut().zip(positions) {
            // SAFETY: four 8-byte records, unaligned NEON store.
            unsafe { vst4_u16(dst.as_mut_ptr().cast(), position(xyz)) };
        }
        for (dst, dir) in n.as_chunks_mut::<4>().0.iter_mut().zip(normals) {
            // SAFETY: four 4-byte records, unaligned NEON store.
            unsafe { vst1q_u32(dst.as_mut_ptr().cast(), normal(dir)) };
        }
        for (dst, tex) in t.as_chunks_mut::<4>().0.iter_mut().zip(uvs) {
            // SAFETY: four 4-byte records, unaligned NEON store.
            unsafe { vst1q_u32(dst.as_mut_ptr().cast(), uv(tex)) };
        }
        black_box((&p, &n, &t));
    });
    for (i, v) in reference.iter().enumerate() {
        let check = (v.position, v.normal, v.uv);
        let a = vertices[i];
        anyhow::ensure!(
            (a.position, a.normal, a.uv) == check && (p[i], n[i], t[i]) == check,
            "NEON vertex {i} differs"
        );
    }
    Ok([interleaved, streams])
}
