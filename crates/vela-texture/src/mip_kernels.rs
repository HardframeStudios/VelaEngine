//! Row and level kernels behind [`crate::mips`]. Every SIMD path gives the bits
//! of its scalar form: same operations, same order, no fused multiply-add.
use crate::AlphaMode;
use crate::lanes::Lanes;
use crate::mips::{HIDDEN_WEIGHT, MapKind, SrgbLuts, srgb_luts};

/// Decode one row of bytes four texels at a time. Same bits as [`MapKind::decode`].
pub fn decode_row(kind: MapKind, src: &[u8], out: &mut [[f32; 4]]) {
    let luts = srgb_luts();
    let (src, _) = src.as_chunks::<4>();
    let len = src.len().min(out.len());
    let (src, src_tail) = src[..len].as_chunks::<4>();
    let (out, out_tail) = out[..len].as_chunks_mut::<4>();
    match kind {
        MapKind::Normal { stored_z } => {
            for (px, out) in src.iter().zip(out) {
                decode_normals(px, out, stored_z);
            }
        }
        MapKind::Color { srgb: true, alpha } if alpha != AlphaMode::Opaque => {
            for (px, out) in src.iter().zip(out) {
                decode_weighted(px, out, luts);
            }
        }
        _ => decode_row_scalar(kind, src.as_flattened(), out.as_flattened_mut(), luts),
    }
    decode_row_scalar(kind, src_tail, out_tail, luts);
}

pub fn decode_row_scalar(kind: MapKind, src: &[[u8; 4]], out: &mut [[f32; 4]], luts: &SrgbLuts) {
    for (px, out) in src.iter().zip(out) {
        *out = kind.decode(*px, luts);
    }
}

#[inline(always)]
pub fn decode_normals(px: &[[u8; 4]; 4], out: &mut [[f32; 4]; 4], stored_z: bool) {
    let one = Lanes::splat(1.);
    let axis = |v: Lanes| v.times(Lanes::splat(2. / 255.)).minus(one);
    let (x, y) = (axis(Lanes::bytes::<0>(px)), axis(Lanes::bytes::<1>(px)));
    let [x, y, z] = if stored_z {
        normalize_lanes([x, y, axis(Lanes::bytes::<2>(px))])
    } else {
        let rest = one.minus(x.times(x).plus(y.times(y)));
        [x, y, rest.max(Lanes::splat(0.)).sqrt()]
    };
    for (v, out) in Lanes::transpose([x, y, z, one]).into_iter().zip(out) {
        v.store(out);
    }
}

/// Four vectors at once, see [`crate::mips::normalize`].
#[inline(always)]
pub fn normalize_lanes([x, y, z]: [Lanes; 3]) -> [Lanes; 3] {
    let dot = x.times(x).plus(y.times(y)).plus(z.times(z));
    let inv = Lanes::splat(1.).over(dot.sqrt());
    [(x, 0.), (y, 0.), (z, 1.)].map(|(v, flat)| v.times(inv).where_finite(inv, Lanes::splat(flat)))
}

#[inline(always)]
pub fn decode_weighted(px: &[[u8; 4]; 4], out: &mut [[f32; 4]; 4], luts: &SrgbLuts) {
    for (px, out) in px.iter().zip(out) {
        let a = f32::from(px[3]) * (1. / 255.);
        let light = |c: usize| luts.to_lin[usize::from(px[c])];
        Lanes::load(&[light(0), light(1), light(2), 0.])
            .times(Lanes::splat(a + HIDDEN_WEIGHT))
            .store(out);
        out[3] = a;
    }
}

/// Encode averaged texels four at a time. Same bits as [`MapKind::encode`].
pub fn encode_row(kind: MapKind, src: &[[f32; 4]], alpha_scale: f32, out: &mut [u8]) {
    let luts = srgb_luts();
    let (out, _) = out.as_chunks_mut::<4>();
    let len = src.len().min(out.len());
    let (src, src_tail) = src[..len].as_chunks::<4>();
    let (out, out_tail) = out[..len].as_chunks_mut::<4>();
    match kind {
        MapKind::Normal { .. } => {
            for (v, out) in src.iter().zip(out) {
                encode_normals(v, out);
            }
        }
        MapKind::Color { srgb: true, alpha } if alpha != AlphaMode::Opaque => {
            for (v, out) in src.iter().zip(out) {
                encode_weighted(v, alpha_scale, out, luts);
            }
        }
        _ => encode_row_scalar(
            kind,
            src.as_flattened(),
            alpha_scale,
            out.as_flattened_mut(),
            luts,
        ),
    }
    encode_row_scalar(kind, src_tail, alpha_scale, out_tail, luts);
}

pub fn encode_row_scalar(
    kind: MapKind,
    src: &[[f32; 4]],
    alpha_scale: f32,
    out: &mut [[u8; 4]],
    luts: &SrgbLuts,
) {
    for (v, out) in src.iter().zip(out) {
        *out = kind.encode(*v, alpha_scale, luts);
    }
}

/// Map `0..=1` to `0..=top`, rounded.
#[inline(always)]
pub fn quantize(v: Lanes, top: f32) -> [u32; 4] {
    v.max(Lanes::splat(0.))
        .min(Lanes::splat(1.))
        .times(Lanes::splat(top))
        .plus(Lanes::splat(0.5))
        .index()
}

#[inline(always)]
pub fn encode_normals(v: &[[f32; 4]; 4], out: &mut [[u8; 4]; 4]) {
    let [x, y, z, _] = Lanes::transpose(v.each_ref().map(Lanes::load));
    let half = Lanes::splat(0.5);
    let [x, y, z] = normalize_lanes([x, y, z]).map(|n| quantize(n.times(half).plus(half), 255.));
    for (i, out) in out.iter_mut().enumerate() {
        *out = (x[i] | y[i] << 8 | z[i] << 16 | 255 << 24).to_le_bytes();
    }
}

#[inline(always)]
pub fn encode_weighted(
    v: &[[f32; 4]; 4],
    alpha_scale: f32,
    out: &mut [[u8; 4]; 4],
    luts: &SrgbLuts,
) {
    let [r, g, b, a] = Lanes::transpose(v.each_ref().map(Lanes::load));
    let inv = Lanes::splat(1.).over(a.plus(Lanes::splat(HIDDEN_WEIGHT)));
    let [r, g, b] = [r, g, b].map(|c| quantize(c.times(inv), 4095.));
    let a = quantize(a.times(Lanes::splat(alpha_scale)), 255.);
    let code = |i: u32| luts.to_srgb[(i as usize).min(4095)];
    for (i, out) in out.iter_mut().enumerate() {
        *out = [code(r[i]), code(g[i]), code(b[i]), a[i] as u8];
    }
}

/// Texels of the next level under one output texel, along one axis. For
/// 2n+1 -> n output i overlaps inputs 2i..=2i+2 in the ratio (n-i):n:(i+1).
#[inline]
pub fn box_weights(size: usize, i: usize) -> [f32; 3] {
    let n = size / 2;
    match size {
        1 => [1., 0., 0.],
        s if s.is_multiple_of(2) => [0.5, 0.5, 0.],
        s => [n - i, n, i + 1].map(|w| w as f32 / s as f32),
    }
}

/// Vertical half of the box filter, into a reused buffer. `row` writes one
/// source row already halved along X; each is asked for once.
pub fn halve(
    [_, sh]: [usize; 2],
    [dw, dh]: [usize; 2],
    out: &mut Vec<[f32; 4]>,
    mut row: impl FnMut(usize, &mut [[f32; 4]]),
) {
    let mut rows: [Vec<[f32; 4]>; 3] = std::array::from_fn(|_| vec![[0.; 4]; dw]);
    let mut held = [usize::MAX; 3];
    out.resize(dw * dh, [0.; 4]);
    for (y, out) in out.chunks_mut(dw).enumerate().take(dh) {
        let weights = box_weights(sh, y);
        for (line, _) in (2 * y..).zip(weights).filter(|&(_, w)| w != 0.) {
            if held[line % 3] != line {
                row(line, &mut rows[line % 3]);
                held[line % 3] = line;
            }
        }
        let [a, b, c] = [0, 1, 2].map(|k| &rows[(2 * y + k) % 3]);
        if sh == 1 {
            out.copy_from_slice(a);
        } else if weights[2] == 0. {
            for ((a, b), out) in a.iter().zip(b).zip(out) {
                mean(a, b, out);
            }
        } else {
            let weights = weights.map(Lanes::splat);
            for (((a, b), c), out) in a.iter().zip(b).zip(c).zip(out) {
                blend([a, b, c], weights, out);
            }
        }
    }
}

/// Horizontal half of the box filter.
pub fn halve_row(src: &[[f32; 4]], out: &mut [[f32; 4]]) {
    if src.len() == 1 {
        out.copy_from_slice(src);
    } else if src.len().is_multiple_of(2) {
        for ([a, b], out) in src.as_chunks().0.iter().zip(out) {
            mean(a, b, out);
        }
    } else {
        for (x, (three, out)) in src.windows(3).step_by(2).zip(out).enumerate() {
            let weights = box_weights(src.len(), x).map(Lanes::splat);
            blend([&three[0], &three[1], &three[2]], weights, out);
        }
    }
}

#[inline(always)]
pub fn mean(a: &[f32; 4], b: &[f32; 4], out: &mut [f32; 4]) {
    Lanes::load(a)
        .plus(Lanes::load(b))
        .times(Lanes::splat(0.5))
        .store(out);
}

#[inline(always)]
pub fn blend([a, b, c]: [&[f32; 4]; 3], [u, v, w]: [Lanes; 3], out: &mut [f32; 4]) {
    Lanes::load(a)
        .times(u)
        .plus(Lanes::load(b).times(v))
        .plus(Lanes::load(c).times(w))
        .store(out);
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

/// 2x2 box over independent linear bytes, even extents (or one texel).
/// Average 2x2 footprints of two source rows while four outputs fit. Returns how
/// many it wrote, [`halve_bytes_scalar`] does the rest.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub fn halve_bytes_simd(r0: &[u8], r1: &[u8], out: &mut [u8]) -> usize {
    use core::arch::aarch64::*;
    let width = out.len() / 4;
    assert!(r0.len() >= width * 8 && r1.len() >= width * 8);
    let mut x = 0;
    while x + 4 <= width {
        // SAFETY: the assertion guarantees `x * 8 + 32 <= r0.len()` and `x * 4 + 16 <= out.len()`.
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
    x
}

/// Average 2x2 footprints of two source rows while four outputs fit. Returns how
/// many it wrote, [`halve_bytes_scalar`] does the rest.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub fn halve_bytes_simd(r0: &[u8], r1: &[u8], out: &mut [u8]) -> usize {
    use core::arch::x86_64::*;
    let width = out.len() / 4;
    assert!(r0.len() >= width * 8 && r1.len() >= width * 8);
    let mut x = 0;
    while x + 4 <= width {
        // SAFETY: SSE2 is enabled; the assertion bounds both 32-byte source spans and 16-byte dest.
        unsafe {
            let p00 = _mm_loadu_si128(r0.as_ptr().add(x * 8).cast());
            let p01 = _mm_loadu_si128(r0.as_ptr().add(x * 8 + 16).cast());
            let p10 = _mm_loadu_si128(r1.as_ptr().add(x * 8).cast());
            let p11 = _mm_loadu_si128(r1.as_ptr().add(x * 8 + 16).cast());
            // Widen before adding. Two rounded byte averages bias
            // 2x2 footprints upward relative to scalar and NEON.
            let reduce = |a, b| {
                let zero = _mm_setzero_si128();
                let lo = _mm_add_epi16(_mm_unpacklo_epi8(a, zero), _mm_unpacklo_epi8(b, zero));
                let hi = _mm_add_epi16(_mm_unpackhi_epi8(a, zero), _mm_unpackhi_epi8(b, zero));
                let pair = |v| _mm_add_epi16(v, _mm_srli_si128::<8>(v));
                let sums = _mm_unpacklo_epi64(pair(lo), pair(hi));
                _mm_srli_epi16::<2>(_mm_add_epi16(sums, _mm_set1_epi16(2)))
            };
            let avg = _mm_packus_epi16(reduce(p00, p10), reduce(p01, p11));
            _mm_storeu_si128(out.as_mut_ptr().add(x * 4).cast(), avg);
        }
        x += 4;
    }
    x
}

/// No byte lanes on this target.
#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "x86_64", target_feature = "sse2")
)))]
pub fn halve_bytes_simd(_: &[u8], _: &[u8], _: &mut [u8]) -> usize {
    0
}

pub fn downsample_rgba8_linear(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh * 4];
    let row_bytes = sw * 4;
    let even_grid = sw == dw * 2 && sh == dh * 2;
    for (y, out) in dst.chunks_exact_mut(dw * 4).enumerate() {
        let y0 = y * 2;
        let y1 = (y0 + 1).min(sh - 1);
        let r0 = &src[y0 * row_bytes..(y0 + 1) * row_bytes];
        let r1 = &src[y1 * row_bytes..(y1 + 1) * row_bytes];
        let done = if even_grid {
            halve_bytes_simd(r0, r1, out)
        } else {
            0
        };
        halve_bytes_scalar(r0, r1, out, done);
    }
    dst
}

/// Scalar form of [`downsample_rgba8_linear`] for one output row, starting at
/// texel `from`. The SIMD paths leave their tail to it and must match it.
pub fn halve_bytes_scalar(r0: &[u8], r1: &[u8], out: &mut [u8], from: usize) {
    let (r0, r1) = (r0.as_chunks::<4>().0, r1.as_chunks::<4>().0);
    let last = r0.len() - 1;
    for (x, px) in out.as_chunks_mut::<4>().0.iter_mut().enumerate().skip(from) {
        let (a, b) = (2 * x, (2 * x + 1).min(last));
        *px = std::array::from_fn(|c| {
            let s = [r0[a][c], r0[b][c], r1[a][c], r1[b][c]].map(u32::from);
            ((s[0] + s[1] + s[2] + s[3] + 2) >> 2) as u8
        });
    }
}

/// 2x2 box over sRGB colour in linear light; alpha averages as bytes.
pub fn downsample_rgba8_srgb(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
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
