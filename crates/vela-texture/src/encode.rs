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

/// [`hold_bc1_mean`] looks this many steps of 5-6-5 around the chosen ends.
pub const BC1_REACH: usize = 2;
/// The error of the mean of a block counts as that of so many texels: from afar the mean is all
/// that is seen of a surface. With 64 the blocks with some contrast lose more than the mean gains.
pub const BC1_MEAN_WEIGHT: f32 = 16.0;

/// Added to a small number, it leaves the nearest whole one in the lowest bits.
pub const WHOLE: f32 = 8_388_608.0;

/// Four sums at a time, which the compiler cannot do to a sum in order.
#[inline]
pub fn dot_16(a: &[f32; 16], b: &[f32; 16]) -> f32 {
    let mut sums = [0.0f32; 4];
    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
            *sum += a * b;
        }
    }
    sums.iter().sum()
}

/// What five and six bits of a colour stand for.
pub const LEVELS_5: [f32; 32] = levels();
pub const LEVELS_6: [f32; 64] = levels();

/// All values of a channel with `N` levels, its highest bits repeated below.
pub const fn levels<const N: usize>() -> [f32; N] {
    let bits = N.trailing_zeros();
    let mut levels = [0.0; N];
    let mut v = 0;
    while v < N {
        levels[v] = (v << (8 - bits) | v >> (2 * bits - 8)) as f32;
        v += 1;
    }
    levels
}

/// Squared error of a channel, texels and mean, by its two ends `a` and `b`, all less the mean:
/// `aa a^2 + 2 ab a b + bb b^2 - 2 x (b - a)`, and the variance of the texels.
#[derive(Clone, Copy)]
pub struct Bc1Fit {
    pub aa: f32,
    pub ab: f32,
    pub bb: f32,
    pub x: [f32; 3],
}

impl Bc1Fit {
    /// All texels a third of the way: their offsets from the mean add up to nothing.
    pub const THIRD: Self = Self {
        aa: (16.0 + BC1_MEAN_WEIGHT) * 4.0 / 9.0,
        ab: (16.0 + BC1_MEAN_WEIGHT) * 2.0 / 9.0,
        bb: (16.0 + BC1_MEAN_WEIGHT) / 9.0,
        x: [0.0; 3],
    };

    /// For texels `thirds` thirds of the way from the first end to the second; `texels` are their
    /// channels less the mean.
    #[inline]
    pub fn new(texels: &[[f32; 16]; 3], thirds: &[f32; 16]) -> Self {
        let sum = thirds.iter().sum::<f32>() / 3.0;
        let square = dot_16(thirds, thirds) / 9.0;
        let t = sum / 16.0;
        Self {
            aa: 16.0 - 2.0 * sum + square + BC1_MEAN_WEIGHT * (1.0 - t) * (1.0 - t),
            ab: sum - square + BC1_MEAN_WEIGHT * (1.0 - t) * t,
            bb: square + BC1_MEAN_WEIGHT * t * t,
            x: core::array::from_fn(|c| dot_16(&texels[c], thirds) / 3.0),
        }
    }

    /// The best ends of channel `c` around `ends` and their error without the variance; `levels`
    /// are the values the channel can store. Every first end has its best second one, so only the
    /// first is tried.
    #[inline]
    pub fn search<const LEVELS: usize>(
        &self,
        levels: &[f32; LEVELS],
        c: usize,
        ends: [u16; 2],
        mean: f32,
    ) -> (f32, [u16; 2]) {
        let top = LEVELS - 1;
        let [a, b] = ends.map(|end| {
            let end = usize::from(end);
            (end.saturating_sub(BC1_REACH), (end + BC1_REACH).min(top))
        });
        let (low, high) = (b.0 as f32, b.1 as f32);
        let scale = top as f32 / 255.0;
        let (middle, turn) = (mean * scale, scale / self.bb.max(f32::MIN_POSITIVE));
        let mut best = (f32::INFINITY, ends);
        for (a, level) in (a.0..).zip(&levels[a.0..=a.1]) {
            let from = level - mean;
            let slope = self.ab * from - self.x[c];
            let v = middle - slope * turn;
            let v = if v > low { v } else { low };
            let v = if v < high { v } else { high };
            let v = (v + WHOLE).to_bits() as usize & top;
            let to = levels[v] - mean;
            let error =
                (self.aa * from + 2.0 * self.x[c]) * from + (self.bb * to + 2.0 * slope) * to;
            if error < best.0 {
                best = (error, [a as u16, v as u16]);
            }
        }
        best
    }

    /// [`Self::search`] in all channels around two 5-6-5 colours.
    #[inline]
    pub fn ends(&self, ends: [u16; 2], mean: [f32; 3]) -> (f32, [u16; 2]) {
        let r = self.search(&LEVELS_5, 0, ends.map(|c| c >> 11), mean[0]);
        let g = self.search(&LEVELS_6, 1, ends.map(|c| c >> 5 & 63), mean[1]);
        let b = self.search(&LEVELS_5, 2, ends.map(|c| c & 31), mean[2]);
        let pack = |i: usize| r.1[i] << 11 | g.1[i] << 5 | b.1[i];
        (r.0 + g.0 + b.0, [pack(0), pack(1)])
    }
}

/// A BC1 block with the ends `[c0, c1]` moved to where its texels and their mean come out best,
/// with the indices of `mask`, whose error is `own`, or with all texels a third of the way. The
/// colours between the ends hit a nearly flat block two or three times closer than the ends, whose
/// steps are 8, 4 and 8.
#[inline]
pub fn hold_bc1_mean(own: Option<Bc1Fit>, mean: [f32; 3], ends: [u16; 2], mask: u32) -> [u8; 8] {
    let own = own.map(|fit| fit.ends(ends, mean));
    let (mut best, mut mask) = (own.unwrap_or((f32::INFINITY, ends)), mask);
    // One colour for all texels leaves their whole variance, so its error here is never below 0.
    if best.0 > 0.0 {
        let third = Bc1Fit::THIRD.ends(ends, mean);
        if third.0 < best.0 {
            (best, mask) = (third, 0xAAAA_AAAA);
        }
    }
    let [mut c0, mut c1] = best.1;
    // Four colours are there only while the first end is the greater number.
    if c0 < c1 {
        core::mem::swap(&mut c0, &mut c1);
        mask ^= 0x5555_5555;
    } else if c0 == c1 {
        mask = 0;
    }
    let ([a, b], [c, d], [e, f, g, h]) = (c0.to_le_bytes(), c1.to_le_bytes(), mask.to_le_bytes());
    [a, b, c, d, e, f, g, h]
}

/// Encode one opaque 4x4 RGBA block into 8-byte BC1 using principal-axis endpoints, moved by
/// [`hold_bc1_mean`].
#[inline]
pub fn encode_bc1_block(px: [[u8; 4]; 16]) -> [u8; 8] {
    let mut texels: [[f32; 16]; 3] =
        core::array::from_fn(|c| core::array::from_fn(|i| f32::from(px[i][c])));
    let mean = texels.map(|channel| channel.iter().sum::<f32>() / 16.0);
    for (channel, mean) in texels.iter_mut().zip(mean) {
        channel.iter_mut().for_each(|v| *v -= mean);
    }
    let [r, g, b] = &texels;

    let cov = [[r, r], [r, g], [r, b], [g, g], [g, b], [b, b]].map(|[a, b]| dot_16(a, b));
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

    let along: [f32; 16] =
        core::array::from_fn(|i| r[i] * axis[0] + g[i] * axis[1] + b[i] * axis[2]);
    let (mut min, mut max) = ((along[0], 0), (along[0], 0));
    for (i, &t) in along.iter().enumerate() {
        if t < min.0 {
            min = (t, i);
        }
        if t > max.0 {
            max = (t, i);
        }
    }
    let end = |i: usize| {
        let [r, g, b, _] = px[i].map(f32::from);
        pack_rgb565(r, g, b)
    };
    let (mut c0, mut c1) = (end(max.1), end(min.1));
    if c0 < c1 {
        core::mem::swap(&mut c0, &mut c1);
    }
    if c0 == c1 {
        // One colour, which a third of the way between the ends is too.
        return hold_bc1_mean(None, mean, [c0, c1], 0);
    }
    let (from, to) = (unpack_rgb565(c0), unpack_rgb565(c1));
    let d: [f32; 3] = core::array::from_fn(|c| to[c] - from[c]);
    let scale = 3.0 / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1e-6);
    let start: [f32; 3] = core::array::from_fn(|c| from[c] - mean[c]);
    let near: [f32; 16] = core::array::from_fn(|i| {
        let t = (r[i] - start[0]) * d[0] + (g[i] - start[1]) * d[1] + (b[i] - start[2]) * d[2];
        let t = t * scale;
        let t = if t > 0.0 { t } else { 0.0 };
        (if t < 3.0 { t } else { 3.0 }) + WHOLE
    });
    let mask = near.iter().enumerate().fold(0, |mask, (i, v)| {
        mask | u32::from(BC1_REMAP[v.to_bits() as usize & 3]) << (i * 2)
    });
    let own = Bc1Fit::new(&texels, &near.map(|v| v - WHOLE));
    hold_bc1_mean(Some(own), mean, [c0, c1], mask)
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
