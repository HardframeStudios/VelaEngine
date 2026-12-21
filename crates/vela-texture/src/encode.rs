//! Zero-dependency SIMD runtime block compression (BC1, BC4, BC5, BC7 Mode 6)
//! and RGBA8 mipmap generation (`aarch64` NEON + `x86_64` SSE2/SSSE3 + scalar).

use crate::{TextureError, TextureFormat};
use std::sync::LazyLock;

/// Remap linear quantized 3-bit index (0 = min/e1 .. 7 = max/e0) to BC4 palette order.
pub const BC4_REMAP: [u8; 8] = [1, 7, 6, 5, 4, 3, 2, 0];
/// Remap linear quantized 2-bit index (0 = c0 .. 3 = c1) to BC1 4-color palette order.
pub const BC1_REMAP: [u8; 4] = [0, 2, 3, 1];
/// BC7 Mode 6 4-bit interpolation weights (denominator = 64).
pub const BC7_W4: [f32; 16] = [
    0.0 / 64.0,
    4.0 / 64.0,
    9.0 / 64.0,
    13.0 / 64.0,
    17.0 / 64.0,
    21.0 / 64.0,
    26.0 / 64.0,
    30.0 / 64.0,
    34.0 / 64.0,
    38.0 / 64.0,
    43.0 / 64.0,
    47.0 / 64.0,
    51.0 / 64.0,
    55.0 / 64.0,
    60.0 / 64.0,
    1.0,
];

/// Fixed-point reciprocal table `round((7 << 16) / span)` for `span in 1..=255`.
pub const BC4_RECIP: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut s = 1usize;
    while s < 256 {
        t[s] = ((7u32 << 16) + (s as u32 / 2)) / s as u32;
        s += 1;
    }
    t
};

pub struct SrgbLuts {
    pub to_lin: [f32; 256],
    pub to_srgb: [u8; 4096],
}

pub fn srgb_luts() -> &'static SrgbLuts {
    static LUTS: LazyLock<SrgbLuts> = LazyLock::new(|| {
        let mut to_lin = [0.0f32; 256];
        for (i, slot) in to_lin.iter_mut().enumerate() {
            let x = i as f32 * (1.0 / 255.0);
            *slot = if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            };
        }
        let mut to_srgb = [0u8; 4096];
        for (i, slot) in to_srgb.iter_mut().enumerate() {
            let x = i as f32 * (1.0 / 4095.0);
            let s = if x <= 0.0031308 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
            *slot = (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        SrgbLuts { to_lin, to_srgb }
    });
    &LUTS
}

/// Generate a complete RGBA8 mipmap chain (largest-first) using SIMD linear box
/// reduction or LUT-accelerated sRGB linear-space averaging.
pub fn generate_mips_rgba8(
    width: u32,
    height: u32,
    base_rgba: &[u8],
    srgb: bool,
) -> Result<Vec<Vec<u8>>, TextureError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or(TextureError::InvalidSize)?;
    if width == 0 || height == 0 || base_rgba.len() != expected {
        return Err(TextureError::InvalidSize);
    }
    let mip_count = 32 - width.max(height).leading_zeros();
    let mut mips = Vec::with_capacity(mip_count as usize);
    mips.push(base_rgba.to_vec());
    let mut w = width as usize;
    let mut h = height as usize;
    while w > 1 || h > 1 {
        let nw = (w >> 1).max(1);
        let nh = (h >> 1).max(1);
        let prev = mips.last().map(Vec::as_slice).unwrap_or(&[]);
        let next = if (w > 1 && !w.is_multiple_of(2)) || (h > 1 && !h.is_multiple_of(2)) {
            downsample_odd(prev, w, h, nw, nh, srgb)
        } else if srgb {
            downsample_rgba8_srgb(prev, w, h, nw, nh)
        } else {
            downsample_rgba8_linear(prev, w, h, nw, nh)
        };
        mips.push(next);
        w = nw;
        h = nh;
    }
    Ok(mips)
}

/// Exact box overlap for odd extents. For 2n+1 -> n the output
/// interval i overlaps texels 2i..=2i+2 in the ratio (n-i):n:(i+1).
pub fn downsample_odd(
    src: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    srgb: bool,
) -> Vec<u8> {
    let weights = |size: usize, i: usize| match size {
        1 => [1, 0, 0],
        s if s.is_multiple_of(2) => [1, 1, 0],
        s => [s / 2 - i, s / 2, i + 1],
    };
    let luts = srgb.then(srgb_luts);
    let mut dst = Vec::with_capacity(dw * dh * 4);
    for y in 0..dh {
        let wy = weights(sh, y);
        for x in 0..dw {
            let wx = weights(sw, x);
            let mut sum = [0.0; 4];
            let mut total = 0.0;
            for (dy, &v) in wy.iter().enumerate().take_while(|&(_, &v)| v != 0) {
                for (dx, &u) in wx.iter().enumerate().take_while(|&(_, &u)| u != 0) {
                    let pos = ((2 * y + dy) * sw + 2 * x + dx) * 4;
                    let weight = (u * v) as f32;
                    total += weight;
                    for (c, value) in sum.iter_mut().enumerate() {
                        let byte = src[pos + c];
                        *value += weight
                            * match luts {
                                Some(lut) if c < 3 => lut.to_lin[byte as usize],
                                _ => f32::from(byte),
                            };
                    }
                }
            }
            for (c, value) in sum.into_iter().enumerate() {
                let avg = value / total;
                dst.push(match luts {
                    Some(lut) if c < 3 => lut.to_srgb[(avg.clamp(0., 1.) * 4095.).round() as usize],
                    _ => avg.round() as u8,
                });
            }
        }
    }
    dst
}

fn downsample_rgba8_linear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh * 4];
    let row_bytes = sw * 4;
    let even_grid = sw == dw * 2 && sh == dh * 2;
    for y in 0..dh {
        let y0 = y * 2;
        let y1 = (y0 + 1).min(sh - 1);
        let r0 = &src[y0 * row_bytes..(y0 + 1) * row_bytes];
        let r1 = &src[y1 * row_bytes..(y1 + 1) * row_bytes];
        let out = &mut dst[y * dw * 4..(y + 1) * dw * 4];
        let mut x = 0usize;
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if even_grid {
            use core::arch::aarch64::*;
            while x + 4 <= dw {
                // SAFETY: `even_grid` guarantees `x * 8 + 32 <= r0.len()` and `x * 4 + 16 <= out.len()`.
                unsafe {
                    let s0 = vld4_u8(r0.as_ptr().add(x * 8));
                    let s1 = vld4_u8(r1.as_ptr().add(x * 8));
                    let avg_ch = |a: uint8x8_t, b: uint8x8_t| -> uint8x8_t {
                        let sum = vaddl_u8(a, b);
                        let pairs = vpaddlq_u16(sum);
                        let rounded = vrshrn_n_u32::<2>(pairs);
                        vmovn_u16(vcombine_u16(rounded, rounded))
                    };
                    let r = avg_ch(s0.0, s1.0);
                    let g = avg_ch(s0.1, s1.1);
                    let b = avg_ch(s0.2, s1.2);
                    let a = avg_ch(s0.3, s1.3);
                    let mut tmp = [0u8; 32];
                    vst4_u8(tmp.as_mut_ptr(), uint8x8x4_t(r, g, b, a));
                    out[x * 4..x * 4 + 16].copy_from_slice(&tmp[..16]);
                }
                x += 4;
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        if even_grid {
            use core::arch::x86_64::*;
            while x + 4 <= dw {
                // SAFETY: SSE2 is enabled; `even_grid` bounds both 32-byte source spans and 16-byte dest.
                unsafe {
                    let p00 = _mm_loadu_si128(r0.as_ptr().add(x * 8).cast());
                    let p01 = _mm_loadu_si128(r0.as_ptr().add(x * 8 + 16).cast());
                    let p10 = _mm_loadu_si128(r1.as_ptr().add(x * 8).cast());
                    let p11 = _mm_loadu_si128(r1.as_ptr().add(x * 8 + 16).cast());
                    // Widen before adding. Two rounded byte averages bias
                    // 2x2 footprints upward relative to scalar and NEON.
                    let reduce = |a, b| {
                        let zero = _mm_setzero_si128();
                        let lo =
                            _mm_add_epi16(_mm_unpacklo_epi8(a, zero), _mm_unpacklo_epi8(b, zero));
                        let hi =
                            _mm_add_epi16(_mm_unpackhi_epi8(a, zero), _mm_unpackhi_epi8(b, zero));
                        let pair = |v| _mm_add_epi16(v, _mm_srli_si128::<8>(v));
                        let sums = _mm_unpacklo_epi64(pair(lo), pair(hi));
                        _mm_srli_epi16::<2>(_mm_add_epi16(sums, _mm_set1_epi16(2)))
                    };
                    let avg = _mm_packus_epi16(reduce(p00, p10), reduce(p01, p11));
                    _mm_storeu_si128(out.as_mut_ptr().add(x * 4).cast(), avg);
                }
                x += 4;
            }
        }
        let _ = even_grid;
        while x < dw {
            let x0 = (x * 2) * 4;
            let x1 = ((x * 2 + 1).min(sw - 1)) * 4;
            let o = x * 4;
            for c in 0..4 {
                let s = u32::from(r0[x0 + c])
                    + u32::from(r0[x1 + c])
                    + u32::from(r1[x0 + c])
                    + u32::from(r1[x1 + c]);
                out[o + c] = ((s + 2) >> 2) as u8;
            }
            x += 1;
        }
    }
    dst
}

fn downsample_rgba8_srgb(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let luts = srgb_luts();
    let mut dst = vec![0u8; dw * dh * 4];
    let row_bytes = sw * 4;
    for y in 0..dh {
        let y0 = y * 2;
        let y1 = (y0 + 1).min(sh - 1);
        let r0 = &src[y0 * row_bytes..(y0 + 1) * row_bytes];
        let r1 = &src[y1 * row_bytes..(y1 + 1) * row_bytes];
        let out = &mut dst[y * dw * 4..(y + 1) * dw * 4];
        for x in 0..dw {
            let x0 = (x * 2) * 4;
            let x1 = ((x * 2 + 1).min(sw - 1)) * 4;
            let o = x * 4;
            for c in 0..3 {
                let avg = (luts.to_lin[r0[x0 + c] as usize]
                    + luts.to_lin[r0[x1 + c] as usize]
                    + luts.to_lin[r1[x0 + c] as usize]
                    + luts.to_lin[r1[x1 + c] as usize])
                    * 0.25;
                let idx = (avg.clamp(0.0, 1.0) * 4095.0 + 0.5) as usize;
                out[o + c] = luts.to_srgb[idx.min(4095)];
            }
            let a = u32::from(r0[x0 + 3])
                + u32::from(r0[x1 + 3])
                + u32::from(r1[x0 + 3])
                + u32::from(r1[x1 + 3]);
            out[o + 3] = ((a + 2) >> 2) as u8;
        }
    }
    dst
}

/// Encode 16 single-channel texels into one 8-byte BC4 block using SIMD min/max + remap.
#[inline]
pub fn encode_bc4_block(vals: [u8; 16]) -> [u8; 8] {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (lo, hi) = {
        use core::arch::aarch64::*;
        // SAFETY: NEON is enabled; `vals` is a 16-byte initialized array.
        unsafe {
            let v = vld1q_u8(vals.as_ptr());
            (vminvq_u8(v), vmaxvq_u8(v))
        }
    };
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    let (lo, hi) = {
        let mut lo = 255u8;
        let mut hi = 0u8;
        for &v in &vals {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        (lo, hi)
    };
    if hi == lo {
        return [hi, lo, 0, 0, 0, 0, 0, 0];
    }
    let span = (hi - lo) as usize;
    let recip = BC4_RECIP[span];
    let mut q = [0u8; 16];
    for i in 0..16 {
        let idx = ((u32::from(vals[i] - lo) * recip + 0x8000) >> 16).min(7) as u8;
        q[i] = idx;
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let remapped = {
        use core::arch::aarch64::*;
        let mut out = [0u8; 16];
        let mut tbl = [0u8; 16];
        tbl[..8].copy_from_slice(&BC4_REMAP);
        // SAFETY: NEON is enabled; both arrays are 16 bytes.
        unsafe {
            let vq = vld1q_u8(q.as_ptr());
            let vt = vld1q_u8(tbl.as_ptr());
            vst1q_u8(out.as_mut_ptr(), vqtbl1q_u8(vt, vq));
        }
        out
    };
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    let remapped = {
        let mut out = [0u8; 16];
        for i in 0..16 {
            out[i] = BC4_REMAP[q[i] as usize];
        }
        out
    };
    let mut bits = 0u64;
    for (i, &idx) in remapped.iter().enumerate() {
        bits |= u64::from(idx) << (i * 3);
    }
    let b = bits.to_le_bytes();
    [hi, lo, b[0], b[1], b[2], b[3], b[4], b[5]]
}

#[inline]
fn gather_rgba_block(src: &[u8], w: usize, h: usize, bx: usize, by: usize) -> [[u8; 4]; 16] {
    let mut block = [[0u8; 4]; 16];
    for py in 0..4 {
        let y = (by + py).min(h - 1);
        let row = y * w * 4;
        for px in 0..4 {
            let x = (bx + px).min(w - 1);
            let o = row + x * 4;
            block[py * 4 + px] = [src[o], src[o + 1], src[o + 2], src[o + 3]];
        }
    }
    block
}

/// Validate the full source extent before any row offset arithmetic.
pub fn source_size(w: usize, h: usize, stride: usize) -> Result<usize, TextureError> {
    w.checked_mul(h)
        .and_then(|n| n.checked_mul(stride))
        .filter(|&n| n != 0)
        .ok_or(TextureError::InvalidSize)
}

/// Encode single-channel data (with arbitrary `pixel_stride` and `channel_offset`) into BC4.
pub fn encode_bc4(
    width: u32,
    height: u32,
    src: &[u8],
    pixel_stride: usize,
    channel_offset: usize,
) -> Result<Vec<u8>, TextureError> {
    let w = width as usize;
    let h = height as usize;
    if channel_offset >= pixel_stride || src.len() < source_size(w, h, pixel_stride)? {
        return Err(TextureError::InvalidSize);
    }
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let mut out = vec![0u8; bw * bh * 8];
    for by in 0..bh {
        for bx in 0..bw {
            let mut vals = [0u8; 16];
            for py in 0..4 {
                let y = (by * 4 + py).min(h - 1);
                for px in 0..4 {
                    let x = (bx * 4 + px).min(w - 1);
                    vals[py * 4 + px] = src[(y * w + x) * pixel_stride + channel_offset];
                }
            }
            let o = (by * bw + bx) * 8;
            out[o..o + 8].copy_from_slice(&encode_bc4_block(vals));
        }
    }
    Ok(out)
}

/// Encode 2-channel RG (or RGBA taking R & G) into BC5 (16 bytes per 4x4 block).
pub fn encode_bc5(
    width: u32,
    height: u32,
    src: &[u8],
    pixel_stride: usize,
) -> Result<Vec<u8>, TextureError> {
    let w = width as usize;
    let h = height as usize;
    if pixel_stride < 2 || src.len() < source_size(w, h, pixel_stride)? {
        return Err(TextureError::InvalidSize);
    }
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let mut out = vec![0u8; bw * bh * 16];
    for by in 0..bh {
        for bx in 0..bw {
            let mut r = [0u8; 16];
            let mut g = [0u8; 16];
            for py in 0..4 {
                let y = (by * 4 + py).min(h - 1);
                for px in 0..4 {
                    let x = (bx * 4 + px).min(w - 1);
                    let base = (y * w + x) * pixel_stride;
                    r[py * 4 + px] = src[base];
                    g[py * 4 + px] = src[base + 1];
                }
            }
            let o = (by * bw + bx) * 16;
            out[o..o + 8].copy_from_slice(&encode_bc4_block(r));
            out[o + 8..o + 16].copy_from_slice(&encode_bc4_block(g));
        }
    }
    Ok(out)
}

#[inline]
fn pack_rgb565(r: f32, g: f32, b: f32) -> u16 {
    let r5 = ((r.clamp(0.0, 255.0) * (31.0 / 255.0)) + 0.5) as u16;
    let g6 = ((g.clamp(0.0, 255.0) * (63.0 / 255.0)) + 0.5) as u16;
    let b5 = ((b.clamp(0.0, 255.0) * (31.0 / 255.0)) + 0.5) as u16;
    (r5.min(31) << 11) | (g6.min(63) << 5) | b5.min(31)
}

#[inline]
fn unpack_rgb565(c: u16) -> [f32; 3] {
    let r5 = (c >> 11) & 31;
    let g6 = (c >> 5) & 63;
    let b5 = c & 31;
    [
        ((r5 << 3) | (r5 >> 2)) as f32,
        ((g6 << 2) | (g6 >> 4)) as f32,
        ((b5 << 3) | (b5 >> 2)) as f32,
    ]
}

/// Encode one opaque 4x4 RGBA block into 8-byte BC1 using principal-axis endpoints.
#[inline]
pub fn encode_bc1_block(px: [[u8; 4]; 16]) -> [u8; 8] {
    let mut mean = [0.0f32; 3];
    for p in px {
        mean[0] += f32::from(p[0]);
        mean[1] += f32::from(p[1]);
        mean[2] += f32::from(p[2]);
    }
    mean[0] *= 1.0 / 16.0;
    mean[1] *= 1.0 / 16.0;
    mean[2] *= 1.0 / 16.0;

    let mut cov = [0.0f32; 6];
    for p in px {
        let r = f32::from(p[0]);
        let g = f32::from(p[1]);
        let b = f32::from(p[2]);
        let dr = r - mean[0];
        let dg = g - mean[1];
        let db = b - mean[2];
        cov[0] += dr * dr;
        cov[1] += dr * dg;
        cov[2] += dr * db;
        cov[3] += dg * dg;
        cov[4] += dg * db;
        cov[5] += db * db;
    }
    // Start power iteration from the highest-variance component. An
    // unsigned range vector can be orthogonal to the entire color line.
    let mut axis = if cov[0] >= cov[3] && cov[0] >= cov[5] {
        [cov[0], cov[1], cov[2]]
    } else if cov[3] >= cov[5] {
        [cov[1], cov[3], cov[4]]
    } else {
        [cov[2], cov[4], cov[5]]
    };
    for _ in 0..2 {
        let nx = cov[0] * axis[0] + cov[1] * axis[1] + cov[2] * axis[2];
        let ny = cov[1] * axis[0] + cov[3] * axis[1] + cov[4] * axis[2];
        let nz = cov[2] * axis[0] + cov[4] * axis[1] + cov[5] * axis[2];
        let len2 = nx * nx + ny * ny + nz * nz;
        if len2 <= 1e-6 {
            break;
        }
        let inv = len2.sqrt().recip();
        axis = [nx * inv, ny * inv, nz * inv];
    }

    let mut min_t = f32::INFINITY;
    let mut max_t = f32::NEG_INFINITY;
    let mut ep0 = [0.0f32; 3];
    let mut ep1 = [0.0f32; 3];
    for p in px {
        let c = [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])];
        let t = c[0] * axis[0] + c[1] * axis[1] + c[2] * axis[2];
        if t < min_t {
            min_t = t;
            ep0 = c;
        }
        if t > max_t {
            max_t = t;
            ep1 = c;
        }
    }

    let mut c0 = pack_rgb565(ep1[0], ep1[1], ep1[2]);
    let mut c1 = pack_rgb565(ep0[0], ep0[1], ep0[2]);
    if c0 < c1 {
        core::mem::swap(&mut c0, &mut c1);
    }
    if c0 == c1 {
        let a = c0.to_le_bytes();
        return [a[0], a[1], a[0], a[1], 0, 0, 0, 0];
    }
    let a = unpack_rgb565(c0);
    let b = unpack_rgb565(c1);
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let inv_len2 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1e-6).recip();
    let mut mask = 0u32;
    for (i, p) in px.iter().enumerate() {
        let t = ((f32::from(p[0]) - a[0]) * d[0]
            + (f32::from(p[1]) - a[1]) * d[1]
            + (f32::from(p[2]) - a[2]) * d[2])
            * inv_len2;
        let q = (t.clamp(0.0, 1.0) * 3.0 + 0.5) as usize;
        mask |= u32::from(BC1_REMAP[q.min(3)]) << (i * 2);
    }
    let e0 = c0.to_le_bytes();
    let e1 = c1.to_le_bytes();
    let m = mask.to_le_bytes();
    [e0[0], e0[1], e1[0], e1[1], m[0], m[1], m[2], m[3]]
}

/// Encode opaque RGBA8 image into 4bpp BC1 blocks (8 bytes per 4x4 block).
pub fn encode_bc1(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, TextureError> {
    let w = width as usize;
    let h = height as usize;
    if rgba.len() < source_size(w, h, 4)? {
        return Err(TextureError::InvalidSize);
    }
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let mut out = vec![0u8; bw * bh * 8];
    for by in 0..bh {
        for bx in 0..bw {
            let block = gather_rgba_block(rgba, w, h, bx * 4, by * 4);
            let o = (by * bw + bx) * 8;
            out[o..o + 8].copy_from_slice(&encode_bc1_block(block));
        }
    }
    Ok(out)
}

#[inline]
fn quantize_bc7_endpoint(c: [f32; 4]) -> ([u8; 4], u8) {
    let mut best_p = 0u8;
    let mut best_e = [0u8; 4];
    let mut best_err = f32::INFINITY;
    for p in 0u8..=1 {
        let pf = f32::from(p);
        let mut e = [0u8; 4];
        let mut err = 0.0f32;
        for ch in 0..4 {
            let v = ((c[ch].clamp(0.0, 255.0) - pf) * 0.5 + 0.5).clamp(0.0, 127.0) as u8;
            e[ch] = v;
            let recon = f32::from((v << 1) | p);
            let d = recon - c[ch];
            err += d * d;
        }
        if err < best_err {
            best_err = err;
            best_p = p;
            best_e = e;
        }
    }
    (best_e, best_p)
}

/// Encode one 4x4 RGBA block into 16-byte hardware-spec BC7 Mode 6 (7.7.7.7.1 + 4-bit indices).
#[inline]
pub fn encode_bc7_mode6_block(px: [[u8; 4]; 16]) -> [u8; 16] {
    let mut mean = [0.0f32; 4];
    let mut fpx = [[0.0f32; 4]; 16];
    for (i, p) in px.iter().enumerate() {
        for c in 0..4 {
            let v = f32::from(p[c]);
            fpx[i][c] = v;
            mean[c] += v;
        }
    }
    for m in &mut mean {
        *m *= 1.0 / 16.0;
    }

    // 4x4 symmetric covariance matrix (10 unique entries) + 3-iteration power method.
    let mut cov = [0.0f32; 10];
    for p in &fpx {
        let d = [
            p[0] - mean[0],
            p[1] - mean[1],
            p[2] - mean[2],
            p[3] - mean[3],
        ];
        cov[0] += d[0] * d[0];
        cov[1] += d[0] * d[1];
        cov[2] += d[0] * d[2];
        cov[3] += d[0] * d[3];
        cov[4] += d[1] * d[1];
        cov[5] += d[1] * d[2];
        cov[6] += d[1] * d[3];
        cov[7] += d[2] * d[2];
        cov[8] += d[2] * d[3];
        cov[9] += d[3] * d[3];
    }
    // Start power iteration from the highest-variance component. An
    // unsigned range vector can be orthogonal to the entire color line.
    let mut axis = if cov[0] >= cov[4] && cov[0] >= cov[7] && cov[0] >= cov[9] {
        [cov[0], cov[1], cov[2], cov[3]]
    } else if cov[4] >= cov[7] && cov[4] >= cov[9] {
        [cov[1], cov[4], cov[5], cov[6]]
    } else if cov[7] >= cov[9] {
        [cov[2], cov[5], cov[7], cov[8]]
    } else {
        [cov[3], cov[6], cov[8], cov[9]]
    };
    for _ in 0..2 {
        let n0 = cov[0] * axis[0] + cov[1] * axis[1] + cov[2] * axis[2] + cov[3] * axis[3];
        let n1 = cov[1] * axis[0] + cov[4] * axis[1] + cov[5] * axis[2] + cov[6] * axis[3];
        let n2 = cov[2] * axis[0] + cov[5] * axis[1] + cov[7] * axis[2] + cov[8] * axis[3];
        let n3 = cov[3] * axis[0] + cov[6] * axis[1] + cov[8] * axis[2] + cov[9] * axis[3];
        let len2 = n0 * n0 + n1 * n1 + n2 * n2 + n3 * n3;
        if len2 <= 1e-6 {
            break;
        }
        let inv = len2.sqrt().recip();
        axis = [n0 * inv, n1 * inv, n2 * inv, n3 * inv];
    }

    let mut min_t = f32::INFINITY;
    let mut max_t = f32::NEG_INFINITY;
    let mut c0 = mean;
    let mut c1 = mean;
    for p in &fpx {
        let t = p[0] * axis[0] + p[1] * axis[1] + p[2] * axis[2] + p[3] * axis[3];
        if t < min_t {
            min_t = t;
            c0 = *p;
        }
        if t > max_t {
            max_t = t;
            c1 = *p;
        }
    }

    // 1-pass least-squares endpoint refinement using initial index weights.
    let d_init = [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2], c1[3] - c0[3]];
    let len2 = d_init[0] * d_init[0]
        + d_init[1] * d_init[1]
        + d_init[2] * d_init[2]
        + d_init[3] * d_init[3];
    if len2 > 1e-4 {
        let inv = len2.recip();
        let (mut aa, mut ab, mut bb) = (0.0f32, 0.0f32, 0.0f32);
        let (mut at, mut bt) = ([0.0f32; 4], [0.0f32; 4]);
        for p in &fpx {
            let t = ((p[0] - c0[0]) * d_init[0]
                + (p[1] - c0[1]) * d_init[1]
                + (p[2] - c0[2]) * d_init[2]
                + (p[3] - c0[3]) * d_init[3])
                * inv;
            let idx = (t.clamp(0.0, 1.0) * 15.0 + 0.5) as usize;
            let w1 = BC7_W4[idx.min(15)];
            let w0 = 1.0 - w1;
            aa += w0 * w0;
            ab += w0 * w1;
            bb += w1 * w1;
            for ch in 0..4 {
                at[ch] += w0 * p[ch];
                bt[ch] += w1 * p[ch];
            }
        }
        let det = aa * bb - ab * ab;
        if det > 1e-4 {
            let inv_det = det.recip();
            for ch in 0..4 {
                c0[ch] = ((bb * at[ch] - ab * bt[ch]) * inv_det).clamp(0.0, 255.0);
                c1[ch] = ((aa * bt[ch] - ab * at[ch]) * inv_det).clamp(0.0, 255.0);
            }
        }
    }

    let (mut e0, mut p0) = quantize_bc7_endpoint(c0);
    let (mut e1, mut p1) = quantize_bc7_endpoint(c1);
    let ep0 = [
        f32::from((e0[0] << 1) | p0),
        f32::from((e0[1] << 1) | p0),
        f32::from((e0[2] << 1) | p0),
        f32::from((e0[3] << 1) | p0),
    ];
    let ep1 = [
        f32::from((e1[0] << 1) | p1),
        f32::from((e1[1] << 1) | p1),
        f32::from((e1[2] << 1) | p1),
        f32::from((e1[3] << 1) | p1),
    ];
    let d = [
        ep1[0] - ep0[0],
        ep1[1] - ep0[1],
        ep1[2] - ep0[2],
        ep1[3] - ep0[3],
    ];
    let d_len2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + d[3] * d[3];
    let mut indices = [0u8; 16];
    if d_len2 > 1e-6 {
        let inv = d_len2.recip();
        for (i, p) in fpx.iter().enumerate() {
            let t = ((p[0] - ep0[0]) * d[0]
                + (p[1] - ep0[1]) * d[1]
                + (p[2] - ep0[2]) * d[2]
                + (p[3] - ep0[3]) * d[3])
                * inv;
            indices[i] = (t.clamp(0.0, 1.0) * 15.0 + 0.5).min(15.0) as u8;
        }
    }
    if indices[0] >= 8 {
        core::mem::swap(&mut e0, &mut e1);
        core::mem::swap(&mut p0, &mut p1);
        for idx in &mut indices {
            *idx = 15 - *idx;
        }
    }

    // Pack Mode 6 bit layout:
    // lo bits: [0..6]=0x40, [7..13]=R0, [14..20]=R1, [21..27]=G0, [28..34]=G1,
    //          [35..41]=B0, [42..48]=B1, [49..55]=A0, [56..62]=A1, [63]=P0
    let lo: u64 = 0x40u64
        | (u64::from(e0[0]) << 7)
        | (u64::from(e1[0]) << 14)
        | (u64::from(e0[1]) << 21)
        | (u64::from(e1[1]) << 28)
        | (u64::from(e0[2]) << 35)
        | (u64::from(e1[2]) << 42)
        | (u64::from(e0[3]) << 49)
        | (u64::from(e1[3]) << 56)
        | (u64::from(p0) << 63);
    // hi bits: [0]=P1, [1..3]=idx0 (3 bits), [4..63]=idx1..15 (15 * 4 bits)
    let mut hi: u64 = u64::from(p1) | (u64::from(indices[0] & 7) << 1);
    for (i, &idx) in indices[1..].iter().enumerate() {
        hi |= u64::from(idx & 15) << (4 + i * 4);
    }
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&lo.to_le_bytes());
    out[8..].copy_from_slice(&hi.to_le_bytes());
    out
}

/// Fast runtime BC7 Mode 6 encoder (16 bytes per 4x4 block, full RGBA).
pub fn encode_bc7_fast(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, TextureError> {
    let w = width as usize;
    let h = height as usize;
    if rgba.len() < source_size(w, h, 4)? {
        return Err(TextureError::InvalidSize);
    }
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let mut out = vec![0u8; bw * bh * 16];
    for by in 0..bh {
        for bx in 0..bw {
            let block = gather_rgba_block(rgba, w, h, bx * 4, by * 4);
            let o = (by * bw + bx) * 16;
            out[o..o + 16].copy_from_slice(&encode_bc7_mode6_block(block));
        }
    }
    Ok(out)
}

/// Encode an RGBA8 image into the target runtime `TextureFormat`.
pub fn encode_rgba8_to_format(
    format: TextureFormat,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<Vec<u8>, TextureError> {
    let count = source_size(width as usize, height as usize, 4)? / 4;
    if rgba.len() != count * 4 {
        return Err(TextureError::InvalidSize);
    }
    match format {
        TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => Ok(rgba.to_vec()),
        TextureFormat::Rg8Unorm => {
            let mut out = Vec::with_capacity(count * 2);
            for px in rgba.as_chunks::<4>().0 {
                out.extend_from_slice(&px[..2]);
            }
            Ok(out)
        }
        TextureFormat::R8Unorm => Ok(rgba.as_chunks::<4>().0.iter().map(|px| px[0]).collect()),
        TextureFormat::Bc1RgbaUnorm | TextureFormat::Bc1RgbaUnormSrgb => {
            encode_bc1(width, height, rgba)
        }
        TextureFormat::Bc4RUnorm => encode_bc4(width, height, rgba, 4, 0),
        TextureFormat::Bc5RgUnorm => encode_bc5(width, height, rgba, 4),
        TextureFormat::Bc7RgbaUnorm | TextureFormat::Bc7RgbaUnormSrgb => {
            encode_bc7_fast(width, height, rgba)
        }
        _ => Err(TextureError::UnsupportedFormat(format)),
    }
}
