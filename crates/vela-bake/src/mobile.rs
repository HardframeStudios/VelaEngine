//! Fast fixed-mode offline encoders. Both retain alpha and full XYZ normals.
use anyhow::{Result, ensure};
use vela::asset::Profile;
pub type Block = [[u8; 4]; 16];

pub fn encode(profile: Profile, rgba: &[u8], w: usize, h: usize, out: &mut [u8]) -> Result<()> {
    let encode: fn(&Block) -> [u8; 16] = match profile {
        #[cfg(feature = "profile-astc")]
        Profile::Astc => astc,
        #[cfg(feature = "profile-etc2")]
        Profile::Etc2 => etc2,
        _ => anyhow::bail!("disabled mobile profile"),
    };
    let cols = w.div_ceil(4);
    ensure!(
        w > 0
            && h > 0
            && w.checked_mul(h).and_then(|n| n.checked_mul(4)) == Some(rgba.len())
            && cols * h.div_ceil(4) * 16 == out.len(),
        "invalid level"
    );
    let pixels = rgba.as_chunks::<4>().0;
    for (i, dst) in out.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let x = i % cols * 4;
        let y = i / cols * 4;
        let block =
            std::array::from_fn(|k| pixels[(y + k / 4).min(h - 1) * w + (x + k % 4).min(w - 1)]);
        *dst = encode(&block);
    }
    Ok(())
}

/// ASTC LDR 4×4, one partition, direct RGBA (CEM 12), 16 QUANT_4 weights. Blocks
/// without transparency go to [`astc_rgb`], which has twice the weights to spend.
#[cfg(feature = "profile-astc")]
pub fn astc(block: &Block) -> [u8; 16] {
    if block.iter().all(|p| p[3] == 255) {
        return astc_rgb(&block.map(|[r, g, b, _]| [r, g, b].map(f32::from)));
    }
    let farthest = |p: [u8; 4]| {
        block
            .iter()
            .copied()
            .max_by_key(|q| {
                p.iter()
                    .zip(q)
                    .map(|(&x, &y)| (i32::from(x) - i32::from(y)).pow(2))
                    .sum::<i32>()
            })
            .unwrap_or(p)
    };
    let mut a = farthest(block[0]);
    let mut b = farthest(a);
    let sum = |p: [u8; 4]| p[..3].iter().copied().map(u16::from).sum::<u16>();
    if sum(a) > sum(b) {
        std::mem::swap(&mut a, &mut b);
    }
    let mut bits = 0x42u128 | (12 << 13);
    for (i, (x, y)) in a.into_iter().zip(b).enumerate() {
        bits |= u128::from(u16::from_le_bytes([x, y])) << (17 + i * 16);
    }
    let vec = |p: [u8; 4]| vela::glam::Vec4::from_array(p.map(f32::from));
    let axis = vec(b) - vec(a);
    let scale = 3. / axis.length_squared().max(1.);
    let mut weights = 0u32;
    for (i, &p) in block.iter().enumerate() {
        let t = (vec(p) - vec(a)).dot(axis) * scale;
        weights |= (t.round().clamp(0., 3.) as u32) << (2 * i);
    }
    (bits | (u128::from(weights.reverse_bits()) << 96)).to_le_bytes()
}

/// Weights of ASTC with three bits, out of 64.
#[cfg(feature = "profile-astc")]
pub const ASTC_WEIGHTS: [f32; 8] = [0., 9., 18., 27., 37., 46., 55., 64.];

/// ASTC LDR 4×4 without alpha: direct RGB (CEM 8) and 16 QUANT_8 weights. Takes texels
/// in `0..=255` before rounding, which smooth gradients need.
#[cfg(feature = "profile-astc")]
pub fn astc_rgb(block: &[[f32; 3]; 16]) -> [u8; 16] {
    use vela::glam::Vec3;
    let texels = block.map(Vec3::from_array);
    let mean = texels.iter().sum::<Vec3>() / 16.;
    // Principal axis by power iteration, from the texel farthest from the mean.
    let start = texels
        .iter()
        .map(|&p| p - mean)
        .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()));
    let mut axis = start.unwrap_or(Vec3::ONE).normalize_or(Vec3::ONE);
    for _ in 0..4 {
        let next = |sum: Vec3, &p: &Vec3| sum + (p - mean) * (p - mean).dot(axis);
        axis = texels.iter().fold(Vec3::ZERO, next).normalize_or(axis);
    }
    let (lo, hi) = texels.iter().fold((0f32, 0f32), |(lo, hi), &p| {
        let t = (p - mean).dot(axis);
        (lo.min(t), hi.max(t))
    });
    let fit = |a: Vec3, b: Vec3| {
        let along = b - a;
        let scale = 1. / along.length_squared().max(f32::MIN_POSITIVE);
        let mut error = 0.;
        let indices = texels.map(|p| {
            let t = ((p - a).dot(along) * scale).clamp(0., 1.) * 64.;
            let index = ASTC_WEIGHTS.partition_point(|&w| w < t).min(7);
            let below = index.saturating_sub(1);
            let nearer = t - ASTC_WEIGHTS[below] < ASTC_WEIGHTS[index] - t;
            let index = if nearer { below } else { index };
            error += (a + along * (ASTC_WEIGHTS[index] / 64.) - p).length_squared();
            index
        });
        (error, a, b, indices)
    };
    // Rounding both ends the same way flattens gradients finer than one step, so
    // rounding away from the middle is tried too.
    let rounded = |a: Vec3, b: Vec3| {
        let inside = |v: Vec3| v.clamp(Vec3::ZERO, Vec3::splat(255.));
        let near = fit(inside(a).round(), inside(b).round());
        let (low, high) = (a.min(b).floor(), a.max(b).ceil());
        let pick = |v: Vec3, other: Vec3| Vec3::select(v.cmple(other), low, high);
        let wide = fit(inside(pick(a, b)), inside(low + high - pick(a, b)));
        if wide.0 < near.0 { wide } else { near }
    };
    let mut best = rounded(mean + axis * lo, mean + axis * hi);
    for _ in 0..2 {
        // Least squares for both ends, with the weights of the best try.
        let (mut aa, mut ab, mut bb) = (0f32, 0f32, 0f32);
        let (mut pa, mut pb) = (Vec3::ZERO, Vec3::ZERO);
        for (&p, &index) in texels.iter().zip(&best.3) {
            let t = ASTC_WEIGHTS[index] / 64.;
            aa += (1. - t) * (1. - t);
            ab += (1. - t) * t;
            bb += t * t;
            pa += p * (1. - t);
            pb += p * t;
        }
        let det = aa * bb - ab * ab;
        if det < 1e-3 {
            break;
        }
        let next = rounded((pa * bb - pb * ab) / det, (pb * aa - pa * ab) / det);
        if next.0 >= best.0 {
            break;
        }
        best = next;
    }
    let (_, mut a, mut b, mut indices) = best;
    // A darker second end would mean blue contraction.
    if a.element_sum() > b.element_sum() {
        std::mem::swap(&mut a, &mut b);
        indices = indices.map(|i| 7 - i);
    }
    let mut bits = 0x53u128 | (8 << 13);
    for (i, (x, y)) in a.to_array().into_iter().zip(b.to_array()).enumerate() {
        bits |= u128::from(u16::from_le_bytes([x as u8, y as u8])) << (17 + i * 16);
    }
    let weights = (0..)
        .zip(indices)
        .fold(0u128, |w, (i, index)| w | (index as u128) << (3 * i));
    (bits | weights.reverse_bits()).to_le_bytes()
}

/// The error of the mean of an ETC2 block counts as that of so many texels: from afar the mean is
/// all that is seen of a surface.
#[cfg(feature = "profile-etc2")]
pub const ETC2_MEAN_WEIGHT: f32 = 16.;

/// Planar blocks with less error than this, a sixth of a level a texel, are not searched further.
#[cfg(feature = "profile-etc2")]
pub const ETC2_ENOUGH: f32 = 24.;

/// The 8-bit value of a colour stored in `bits`, its highest bits repeated below.
#[cfg(feature = "profile-etc2")]
pub const fn etc2_level(v: i32, bits: u32) -> i32 {
    v << (8 - bits) | v >> (2 * bits - 8)
}

/// The place of the least number and the number, without a branch: which one it is cannot be
/// foreseen, and a wrong guess costs more than the search.
#[cfg(feature = "profile-etc2")]
#[inline]
pub fn least<const N: usize>(costs: &[f32; N]) -> (usize, f32) {
    let min = costs
        .iter()
        .fold(f32::INFINITY, |min, &v| if v < min { v } else { min });
    let at = (0..)
        .zip(costs)
        .fold(0u32, |at, (i, &v)| at | u32::from(v == min) << i);
    (at.trailing_zeros() as usize % N, min)
}

/// The code of the color of a half closest to a texel, and the squared distance.
#[cfg(feature = "profile-etc2")]
#[inline]
pub fn etc2_nearest(shades: &[[i32; 3]; 4], texel: [i32; 3]) -> (usize, i32) {
    let near = (0..).zip(shades).fold(i32::MAX, |near, (code, shade)| {
        let [r, g, b] = [
            shade[0] - texel[0],
            shade[1] - texel[1],
            shade[2] - texel[2],
        ];
        near.min((r * r + g * g + b * b) << 2 | code)
    });
    ((near & 3) as usize, near >> 2)
}

/// ETC2 planar mode: a colour at the first texel and two that lie a block to the right and below,
/// with a plane through them. Returns the squared error of the texels and of their mean, and the
/// block. Exact but for the rounding of the stored colours, so it keeps flat blocks and gradients.
#[cfg(feature = "profile-etc2")]
pub fn etc2_planar(channels: &[[f32; 16]; 3]) -> (f32, u64) {
    const TEXELS: f32 = 16. + ETC2_MEAN_WEIGHT;
    let mut error = 0.;
    let mut corners = [[0u64; 3]; 3];
    for (c, (texels, corners)) in channels.iter().zip(&mut corners).enumerate() {
        let bits = if c == 1 { 7 } else { 6 };
        let top = (1 << bits) - 1;
        let level = |v| etc2_level(v, bits) as f32;
        let store = |v: f32| ((v * (top as f32 / 255.) + 0.5) as i32).clamp(0, top);
        let mut rows = [0f32; 4];
        let mut columns = [0f32; 4];
        let mut square = 0.;
        for (sum, row) in rows.iter_mut().zip(texels.as_chunks::<4>().0) {
            for (column, v) in columns.iter_mut().zip(row) {
                *sum += v;
                *column += v;
                square += v * v;
            }
        }
        // Least squares: 20 is what the squares of the steps from the middle add up to.
        let mean = rows.iter().sum::<f32>() / 16.;
        let slope = |v: [f32; 4]| (1.5 * (v[3] - v[0]) + 0.5 * (v[2] - v[1])) / 20.;
        let (x, y) = (slope(columns), slope(rows));
        let first = mean - 1.5 * (x + y);
        let (right, below) = (first + 4. * x, first + 4. * y);
        let near = |v: f32| [-1, 0, 1].map(|step| (store(v) + step).clamp(0, top));
        let (firsts, rights) = (near(first), near(right));
        let mut errors = [0f32; 9];
        let mut stored = [[0; 3]; 9];
        for (i, (error, stored)) in errors.iter_mut().zip(&mut stored).enumerate() {
            let (o, h) = (firsts[i / 3], rights[i % 3]);
            let (first, right) = (level(o) - first, level(h) - right);
            // The error is a square of the third colour, so its best value is known.
            let mean = 0.25 * first + 0.375 * right;
            let v = (1.25 * first - 0.375 * TEXELS * mean) * (1. / (0.140625 * TEXELS + 1.25));
            let v = store(below + v);
            let below = level(v) - below;
            let mean = mean + 0.375 * below;
            let turn = (right - first) * (right - first) + (below - first) * (below - first);
            *error = TEXELS * mean * mean + 1.25 * turn;
            *stored = [o, h, v];
        }
        let (best, moved) = least(&errors);
        // And what no plane can follow.
        error += moved + (square - 16. * mean * mean - 20. * (x * x + y * y)).max(0.);
        *corners = stored[best].map(|v| v as u64);
    }
    let [r, g, b] = corners;
    let bit = |v: u64, i: u32| v >> i & 1;
    let mut word = r[0] << 57 | (r[1] >> 1) << 34 | 1 << 33 | (r[1] & 1) << 32 | r[2] << 13;
    word |= bit(g[0], 6) << 56 | (g[0] & 63) << 49 | g[1] << 25 | g[2] << 6;
    word |= bit(b[0], 5) << 48 | (b[0] >> 3 & 3) << 43 | (b[0] & 7) << 39 | b[1] << 19 | b[2];
    // Read as a base and a step to the next one, red and green stay in range and blue leaves it:
    // that is how the mode is told.
    word |= bit(word, 58) << 63 | bit(word, 50) << 55;
    word |= if (word >> 43 & 3) + (word >> 40 & 3) > 3 {
        7 << 45
    } else {
        1 << 42
    };
    (error, word)
}

/// ETC2 planar mode, or individual with a per-subblock modifier search where that is closer, and
/// EAC alpha.
#[cfg(feature = "profile-etc2")]
pub fn etc2(block: &Block) -> [u8; 16] {
    const TABLE: [[i32; 2]; 8] = [
        [2, 8],
        [5, 17],
        [9, 29],
        [13, 42],
        [18, 60],
        [24, 80],
        [33, 106],
        [47, 183],
    ];
    let mut out = [0; 16];
    let (lo, hi) = block
        .iter()
        .fold((255, 0), |(l, h), p| (l.min(p[3]), h.max(p[3])));
    // One alpha is its base.
    let varied = if lo == hi { &[] } else { &block[..] };
    let base = u8::midpoint(lo, hi);
    let mul = (hi - lo).div_ceil(29);
    let mut alpha = (u64::from(base) << 56) | (u64::from(mul) << 52);
    for (i, p) in varied.iter().enumerate() {
        let code = [-3, -6, -9, -15, 2, 5, 8, 14]
            .into_iter()
            .enumerate()
            .min_by_key(|&(_, m)| {
                ((i32::from(base) + m * i32::from(mul)).clamp(0, 255) - i32::from(p[3])).abs()
            })
            .map_or(0, |(k, _)| k);
        alpha |= (code as u64) << (45 - 3 * (i % 4 * 4 + i / 4));
    }
    out[..8].copy_from_slice(&alpha.to_be_bytes());
    let channels = std::array::from_fn(|c| std::array::from_fn(|i| f32::from(block[i][c])));
    let (plane, planar) = etc2_planar(&channels);
    if plane < ETC2_ENOUGH {
        out[8..].copy_from_slice(&planar.to_be_bytes());
        return out;
    }
    let mut selectors = 0u32;
    let mut squares = 0;
    let mut off = [0; 3];
    for side in 0..2 {
        let indices = std::array::from_fn::<_, 8, _>(|i| i / 2 * 4 + side * 2 + i % 2);
        let color = std::array::from_fn::<_, 3, _>(|c| {
            let mean = indices.iter().map(|&i| i32::from(block[i][c])).sum::<i32>();
            let nibble = (mean + 68) / 136;
            out[8 + c] |= (nibble as u8) << (4 - 4 * side);
            nibble * 17
        });
        let mut best = (i32::MAX, 0, 0, [0; 3]);
        for (table, [a, b]) in TABLE.into_iter().enumerate() {
            let mut error = 0;
            let mut bits = 0;
            let mut off = [0; 3];
            let shades = [a, b, -a, -b].map(|m| color.map(|v| (v + m).clamp(0, 255)));
            for i in indices {
                let texel = std::array::from_fn(|c| i32::from(block[i][c]));
                let (code, distance) = etc2_nearest(&shades, texel);
                error += distance;
                for c in 0..3 {
                    off[c] += shades[code][c] - texel[c];
                }
                let code = code as u32;
                bits |= ((code & 1) | ((code & 2) << 15)) << (i % 4 * 4 + i / 4);
            }
            if error < best.0 {
                best = (error, table as u8, bits, off);
            }
        }
        out[11] |= best.1 << (5 - 3 * side);
        selectors |= best.2;
        squares += best.0;
        off.iter_mut().zip(best.3).for_each(|(off, d)| *off += d);
    }
    let mean = off.iter().map(|&d| d as f32 * d as f32).sum::<f32>() / 256.;
    if plane < squares as f32 + ETC2_MEAN_WEIGHT * mean {
        out[8..].copy_from_slice(&planar.to_be_bytes());
    } else {
        out[12..].copy_from_slice(&selectors.to_be_bytes());
    }
    out
}
