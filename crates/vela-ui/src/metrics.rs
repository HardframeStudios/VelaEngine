//! One cell per Unicode scalar, including the HUD's unsupported-glyph fallback.
use crate::Point;

#[inline]
pub fn measure(text: &str, scale: f32) -> Point {
    let (columns, breaks) = cells(text);
    [
        columns as f32 * 8. * scale.max(0.),
        (8. + 11. * breaks as f32) * scale.max(0.),
    ]
}

pub fn scalar(text: &str) -> (usize, usize) {
    text.split('\n')
        .enumerate()
        .fold((0, 0), |(width, _), (i, line)| {
            (width.max(line.chars().count()), i)
        })
}

/// Skip full runs of ordinary cells. A newline ends the current line, and a
/// UTF-8 continuation byte contributes no cells, even across vector boundaries.
#[inline]
pub fn cells(text: &str) -> (usize, usize) {
    let mut line = 0;
    let mut width = 0;
    let mut breaks = 0;
    let (blocks, tail) = text.as_bytes().as_chunks::<16>();
    for block in blocks {
        let mut mask = exceptions(block);
        let mut start = 0;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            line += i - start;
            if block[i] == b'\n' {
                width = width.max(line);
                breaks += 1;
                line = 0;
            }
            start = i + 1;
            mask &= mask - 1;
        }
        line += 16 - start;
    }
    for &b in tail {
        if b == b'\n' {
            width = width.max(line);
            breaks += 1;
            line = 0;
        } else {
            line += usize::from(b & 0xc0 != 0x80);
        }
    }
    (width.max(line), breaks)
}

/// Bit i marks a newline or a continuation (signed byte < -64) at offset i.
#[cfg(all(
    feature = "simd",
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[inline]
pub fn exceptions(block: &[u8; 16]) -> u16 {
    use std::arch::aarch64::*;
    // SAFETY: NEON is enabled at compile time; the array guarantees 16 readable
    // bytes, vld1q_u8 permits byte alignment. Pairwise sums never overflow:
    // each group of eight lanes contributes distinct powers of two.
    unsafe {
        let v = vld1q_u8(block.as_ptr());
        let special = vorrq_u8(
            vceqq_u8(v, vdupq_n_u8(10)),
            vcltq_s8(vreinterpretq_s8_u8(v), vdupq_n_s8(-64)),
        );
        let bits = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
        let pairs = vpaddlq_u8(vandq_u8(special, bits));
        let sums = vpaddlq_u32(vpaddlq_u16(pairs));
        (vgetq_lane_u64::<0>(sums) | (vgetq_lane_u64::<1>(sums) << 8)) as u16
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[inline]
pub fn exceptions(block: &[u8; 16]) -> u16 {
    use std::arch::x86_64::*;
    // SAFETY: compile-time SSE2, unaligned load entirely within this array.
    unsafe {
        let v = _mm_loadu_si128(block.as_ptr().cast());
        let special = _mm_or_si128(
            _mm_cmpeq_epi8(v, _mm_set1_epi8(10)),
            _mm_cmplt_epi8(v, _mm_set1_epi8(-64)),
        );
        _mm_movemask_epi8(special) as u16
    }
}

#[cfg(not(all(
    feature = "simd",
    any(
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ),
        all(target_arch = "x86_64", target_feature = "sse2")
    )
)))]
#[inline]
pub fn exceptions(block: &[u8; 16]) -> u16 {
    block.iter().enumerate().fold(0, |mask, (i, &b)| {
        mask | (u16::from(b == b'\n' || b & 0xc0 == 0x80) << i)
    })
}
