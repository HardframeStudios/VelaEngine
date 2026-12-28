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

/// The error of the mean of a BC7 block counts as that of so many texels, as [`BC1_MEAN_WEIGHT`].
/// The steps of BC7 are finer, so more would only cost the texels.
pub const BC7_MEAN_WEIGHT: f32 = 4.0;

/// For every value of a channel the two ends of mode 5, whose second colour is exactly that value.
pub const BC7_ONE_COLOR: [[u8; 2]; 256] = {
    const fn level(v: usize) -> usize {
        v << 1 | v >> 6
    }
    let mut ends = [[0; 2]; 256];
    let mut v = 0usize;
    while v < 256 {
        // The ends lie within two steps of the value; the last hit is as good as the first.
        let low = (v >> 1).saturating_sub(2);
        let mut k = 0;
        while k < 25 {
            let (a, b) = (low + k / 5, low + k % 5);
            if a < 128 && b < 128 && (43 * level(a) + 21 * level(b) + 32) >> 6 == v {
                ends[v] = [a as u8, b as u8];
            }
            k += 1;
        }
        v += 1;
    }
    ends
};

/// A BC7 block of one colour, exact in every channel: mode 5 with all texels on the second colour.
#[inline]
pub fn encode_bc7_one_color([r, g, b, a]: [u8; 4]) -> [u8; 16] {
    // Mode, then the index 1 for the first texel in one bit and for the others in two.
    let mut bits = 0x20u128 | 1 << 66 | 0x1555_5555 << 67;
    for (c, v) in [r, g, b].into_iter().enumerate() {
        let [from, to] = BC7_ONE_COLOR[usize::from(v)];
        bits |= (u128::from(from) | u128::from(to) << 7) << (8 + 14 * c);
    }
    (bits | (u128::from(a) * 0x101) << 50).to_le_bytes()
}

/// Squared error of a channel, texels and mean, by its two ends, as in [`Bc1Fit`].
#[derive(Clone, Copy)]
pub struct Bc7Fit {
    pub aa: f32,
    pub ab: f32,
    pub bb: f32,
    pub x: [f32; 4],
}

impl Bc7Fit {
    /// For texels `t` of the way from the first end to the second; `texels` are their channels less
    /// the mean.
    #[inline]
    pub fn new(texels: &[[f32; 16]; 4], t: &[f32; 16]) -> Self {
        let sum = t.iter().sum::<f32>();
        let square = dot_16(t, t);
        Self {
            aa: 16.0 - 2.0 * sum + square,
            ab: sum - square,
            bb: square,
            x: core::array::from_fn(|c| dot_16(&texels[c], t)),
        }
    }

    /// The best ends of any value, less the mean; nothing where all texels are at one place.
    #[inline]
    pub fn free(&self) -> Option<[[f32; 4]; 2]> {
        let det = self.aa * self.bb - self.ab * self.ab;
        (det > 1e-4).then(|| {
            let (a, b) = ((self.bb + self.ab) / -det, (self.aa + self.ab) / det);
            [self.x.map(|x| x * a), self.x.map(|x| x * b)]
        })
    }

    /// The best ends that mode 6 can store, near `from`: seven bits a channel and a last one that
    /// all channels of an end share. Each first end has its best second one.
    #[inline]
    pub fn stored(&self, from: [f32; 4], mean: [f32; 4]) -> [[f32; 4]; 2] {
        let t = (self.bb + self.ab) / 16.0;
        let aa = self.aa + BC7_MEAN_WEIGHT * (1.0 - t) * (1.0 - t);
        let ab = self.ab + BC7_MEAN_WEIGHT * (1.0 - t) * t;
        let bb = self.bb + BC7_MEAN_WEIGHT * t * t;
        let turn = 1.0 / bb.max(f32::MIN_POSITIVE);
        // The nearest value with the last bit `odd`.
        let near = |v: f32, odd: f32| {
            let v = (v - odd) * 0.5;
            let v = if v > 0.0 { v } else { 0.0 };
            let v = if v < 127.0 { v } else { 127.0 };
            (v + WHOLE - WHOLE) * 2.0 + odd
        };
        // Three first ends for each channel, all at once for the compiler.
        let from: [f32; 12] =
            core::array::from_fn(|i| from[i % 4] + mean[i % 4] + (i / 4) as f32 * 2.0 - 2.0);
        let (mean, x): ([f32; 12], [f32; 12]) = (
            core::array::from_fn(|i| mean[i % 4]),
            core::array::from_fn(|i| self.x[i % 4]),
        );
        let mut best = (f32::INFINITY, [[0.0; 4]; 2]);
        for odd in [0.0, 1.0] {
            let a: [f32; 12] = core::array::from_fn(|i| near(from[i], odd));
            let first: [f32; 12] = core::array::from_fn(|i| a[i] - mean[i]);
            let slope: [f32; 12] = core::array::from_fn(|i| ab * first[i] - x[i]);
            let own: [f32; 12] = core::array::from_fn(|i| (aa * first[i] + 2.0 * x[i]) * first[i]);
            for odd in [0.0, 1.0] {
                let b: [f32; 12] = core::array::from_fn(|i| near(mean[i] - slope[i] * turn, odd));
                let errors: [f32; 12] = core::array::from_fn(|i| {
                    let second = b[i] - mean[i];
                    own[i] + (bb * second + 2.0 * slope[i]) * second
                });
                let mut least: [f32; 4] = core::array::from_fn(|c| errors[c]);
                let mut ends = [&a, &b].map(|end| -> [f32; 4] { core::array::from_fn(|c| end[c]) });
                for k in [4, 8] {
                    let better: [bool; 4] = core::array::from_fn(|c| errors[k + c] < least[c]);
                    let pick = |new: &[f32; 12], old: [f32; 4]| -> [f32; 4] {
                        core::array::from_fn(|c| if better[c] { new[k + c] } else { old[c] })
                    };
                    least = pick(&errors, least);
                    ends = [pick(&a, ends[0]), pick(&b, ends[1])];
                }
                let error = least.iter().sum();
                if error < best.0 {
                    best = (error, ends);
                }
            }
        }
        best.1
    }
}

/// Encode one 4x4 RGBA block into 16-byte hardware-spec BC7 Mode 6 (7.7.7.7.1 + 4-bit indices),
/// or one colour with [`encode_bc7_one_color`].
#[inline]
pub fn encode_bc7_mode6_block(px: [[u8; 4]; 16]) -> [u8; 16] {
    if px.iter().all(|p| *p == px[0]) {
        return encode_bc7_one_color(px[0]);
    }
    let mut texels: [[f32; 16]; 4] =
        core::array::from_fn(|c| core::array::from_fn(|i| f32::from(px[i][c])));
    let mean = texels.map(|channel| channel.iter().sum::<f32>() / 16.0);
    for (channel, mean) in texels.iter_mut().zip(mean) {
        channel.iter_mut().for_each(|v| *v -= mean);
    }
    let [r, g, b, a] = &texels;

    // 4x4 symmetric covariance matrix (10 unique entries) + 3-iteration power method.
    let cov = [
        [r, r],
        [r, g],
        [r, b],
        [r, a],
        [g, g],
        [g, b],
        [g, a],
        [b, b],
        [b, a],
        [a, a],
    ]
    .map(|[a, b]| dot_16(a, b));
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

    let along = |d: [f32; 4]| -> [f32; 16] {
        core::array::from_fn(|i| r[i] * d[0] + g[i] * d[1] + b[i] * d[2] + a[i] * d[3])
    };
    let places = along(axis);
    let (mut min, mut max) = ((places[0], 0), (places[0], 0));
    for (i, &t) in places.iter().enumerate() {
        if t < min.0 {
            min = (t, i);
        }
        if t > max.0 {
            max = (t, i);
        }
    }
    // The nearest index of every texel between two ends.
    let near = |[from, to]: [[f32; 4]; 2]| -> [f32; 16] {
        let d: [f32; 4] = core::array::from_fn(|c| to[c] - from[c]);
        let scale = 15.0 / d.iter().map(|d| d * d).sum::<f32>().max(1e-6);
        let start = from.iter().zip(d).map(|(from, d)| from * d).sum::<f32>();
        along(d).map(|t| {
            let t = (t - start) * scale;
            let t = if t > 0.0 { t } else { 0.0 };
            (if t < 15.0 { t } else { 15.0 }) + WHOLE - WHOLE
        })
    };
    // `BC7_W4` for all texels at once.
    let weights = |indices: &[f32; 16]| indices.map(|i| (i * (64.0 / 15.0) + WHOLE - WHOLE) / 64.0);
    let ends = [min.1, max.1].map(|i| core::array::from_fn(|c| texels[c][i]));
    let fit = Bc7Fit::new(&texels, &weights(&near(ends)));
    let mut stored = fit.stored(fit.free().map_or(ends[0], |ends| ends[0]), mean);
    let indices_of =
        |ends: [[f32; 4]; 2]| near(ends.map(|end| core::array::from_fn(|c| end[c] - mean[c])));
    let mut indices = indices_of(stored);
    // The first index has three bits, so it must lie in the lower half.
    if indices[0] >= 8.0 {
        stored.swap(0, 1);
        indices = indices.map(|i| 15.0 - i);
    }

    // Mode, the ends channel by channel without their last bits, those, and the indices.
    let [from, to] = stored.map(|end| end.map(|v| v as u64));
    let mut lo = 0x40 | (from[0] & 1) << 63;
    for c in 0..4 {
        lo |= (from[c] >> 1 | (to[c] >> 1) << 7) << (7 + 14 * c);
    }
    let hi = (0..)
        .zip(indices)
        .fold(0, |hi, (i, index)| hi | (index as u64) << (4 * i));
    // The first index gives its highest bit, which is 0, to the last bit of the second end.
    let hi = hi & !0xf | (hi & 7) << 1 | (to[0] & 1);
    (u128::from(lo) | u128::from(hi) << 64).to_le_bytes()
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
