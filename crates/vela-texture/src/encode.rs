//! Zero-dependency SIMD runtime block compression (BC1, BC4, BC5, BC7 Mode 6)
//! and RGBA8 mipmap generation (`aarch64` NEON + `x86_64` SSE2/SSSE3 + scalar).

pub use crate::mips::*;
use crate::{AlphaMode, TextureError, TextureFormat};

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

/// RGBA8 mip chain of an image that belongs to no material: `srgb` colour with
/// straight alpha, weighted by it, or independent linear channels. Name the map
/// to [`generate_mips`] when it is a normal map, a cut-out, or opaque colour
/// with unrelated data in alpha.
pub fn generate_mips_rgba8(
    width: u32,
    height: u32,
    base_rgba: &[u8],
    srgb: bool,
) -> Result<Vec<Vec<u8>>, TextureError> {
    let kind = if srgb {
        MapKind::Color {
            srgb,
            alpha: AlphaMode::Blend,
        }
    } else {
        MapKind::Orm { energy: false }
    };
    generate_mips(width, height, base_rgba, kind)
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

/// Adjacent endpoint codes for a constant channel. Prefer the closest of the
/// four BC1 palette levels instead of rounding every texel to a 565 endpoint.
pub const fn bc1_solid_pairs(bits: u32) -> [[u16; 2]; 256] {
    assert!(
        bits == 5 || bits == 6,
        "BC1 stores five or six bits per channel"
    );
    let mut pairs = [[0; 2]; 256];
    let mut i = 0u16;
    while i < (1 << bits) - 1 {
        let a = (i << (8 - bits)) | (i >> (bits * 2 - 8));
        let b = ((i + 1) << (8 - bits)) | ((i + 1) >> (bits * 2 - 8));
        let mut v = a;
        while v <= b {
            pairs[v as usize] = match (3 * (v - a) + (b - a) / 2) / (b - a) {
                0 => [i, i],
                1 => [i, i + 1],
                2 => [i + 1, i],
                _ => [i + 1, i + 1],
            };
            v += 1;
        }
        i += 1;
    }
    pairs
}

#[inline]
pub fn encode_bc1_solid([r, g, b, _]: [u8; 4]) -> [u8; 8] {
    const RB: [[u16; 2]; 256] = bc1_solid_pairs(5);
    const G: [[u16; 2]; 256] = bc1_solid_pairs(6);
    let ends = [0, 1]
        .map(|i| RB[usize::from(r)][i] << 11 | G[usize::from(g)][i] << 5 | RB[usize::from(b)][i]);
    let [mut a, mut b] = ends;
    // Colour 2 gives A twice the weight of B. Swap to colour 3 to keep four-colour mode.
    let mask = if a < b {
        std::mem::swap(&mut a, &mut b);
        0xff
    } else {
        0xaa
    };
    let [lo, hi] = a.to_le_bytes();
    let [x, y] = b.to_le_bytes();
    [lo, hi, x, y, mask, mask, mask, mask]
}

/// Encode one opaque 4x4 RGBA block into 8-byte BC1 using principal-axis endpoints.
#[inline]
pub fn encode_bc1_block(px: [[u8; 4]; 16]) -> [u8; 8] {
    if px[1..].iter().all(|p| p == &px[0]) {
        return encode_bc1_solid(px[0]);
    }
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

/// Mode 5 index 1 interpolates two expanded seven-bit RGB endpoints at weight 21/64.
/// Choose the pair at compile time so the decoded channel equals the input byte.
pub const BC7_SOLID_ENDPOINTS: [[u8; 2]; 256] = {
    const fn expand(v: usize) -> usize {
        (v << 1) | (v >> 6)
    }
    let mut pairs = [[0; 2]; 256];
    let mut value = 0;
    while value < pairs.len() {
        let low = (value / 2).saturating_sub(2);
        let mut k = 0;
        loop {
            let (a, b) = (low + k / 5, low + k % 5);
            if a < 128 && b < 128 && (43 * expand(a) + 21 * expand(b) + 32) >> 6 == value {
                pairs[value] = [a as u8, b as u8];
                break;
            }
            k += 1;
            assert!(k < 25);
        }
        value += 1;
    }
    pairs
};

/// Encode a solid BC7 block with exact RGB and independent eight-bit alpha endpoints.
pub fn encode_bc7_solid([r, g, b, a]: [u8; 4]) -> [u8; 16] {
    // Mode 5, no channel rotation, RGB index 1 (one bit at the anchor), alpha index 0.
    let mut bits = 0x20u128 | 1 << 66 | 0x1555_5555 << 67;
    for (c, v) in [r, g, b].into_iter().enumerate() {
        let [from, to] = BC7_SOLID_ENDPOINTS[usize::from(v)];
        bits |= (u128::from(from) | u128::from(to) << 7) << (8 + 14 * c);
    }
    (bits | (u128::from(a) * 0x101) << 50).to_le_bytes()
}

/// Fast runtime BC7 encoder: exact Mode 5 solid blocks, Mode 6 for varying RGBA.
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
            let encoded = if block[1..].iter().all(|&px| px == block[0]) {
                encode_bc7_solid(block[0])
            } else {
                encode_bc7_mode6_block(block)
            };
            out[o..o + 16].copy_from_slice(&encoded);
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
