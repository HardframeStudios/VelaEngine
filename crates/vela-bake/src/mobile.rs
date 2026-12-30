//! Fast fixed-mode offline encoders. Both retain alpha and full XYZ normals.
use anyhow::{Result, ensure};
use vela::asset::Profile;
pub type Block = [[u8; 4]; 16];

#[inline]
pub fn encode_blocks(
    rgba: &[u8],
    w: usize,
    h: usize,
    out: &mut [u8],
    mut f: impl FnMut(&Block) -> [u8; 16],
) -> Result<()> {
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
        *dst = f(&block);
    }
    Ok(())
}

#[inline]
pub fn encode(profile: Profile, rgba: &[u8], w: usize, h: usize, out: &mut [u8]) -> Result<()> {
    match profile {
        #[cfg(feature = "profile-astc")]
        Profile::Astc => encode_blocks(rgba, w, h, out, astc),
        #[cfg(feature = "profile-etc2")]
        Profile::Etc2 => encode_blocks(rgba, w, h, out, etc2),
        _ => anyhow::bail!("disabled mobile profile"),
    }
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
    let centred = texels.map(|p| p - mean);
    // Principal axis by power iteration, from the texel farthest from the mean.
    let start = centred
        .iter()
        .copied()
        .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()));
    let mut axis = start.unwrap_or(Vec3::ONE).normalize_or(Vec3::ONE);
    for _ in 0..4 {
        let next = |sum: Vec3, &d: &Vec3| sum + d * d.dot(axis);
        axis = centred.iter().fold(Vec3::ZERO, next).normalize_or(axis);
    }
    let (lo, hi) = centred.iter().fold((0f32, 0f32), |(lo, hi), d| {
        let t = d.dot(axis);
        (lo.min(t), hi.max(t))
    });
    let [reds, greens, blues]: [[f32; 16]; 3] =
        std::array::from_fn(|c| std::array::from_fn(|i| block[i][c]));
    let fit = |a: Vec3, b: Vec3| {
        let along = b - a;
        let scale = 1. / along.length_squared().max(f32::MIN_POSITIVE);
        // Plain arrays and one step of the weights at a time: the compiler takes several
        // texels at once.
        let mut at = [0f32; 16];
        for (((t, r), g), b) in at.iter_mut().zip(reds).zip(greens).zip(blues) {
            let along = (r - a.x) * along.x + (g - a.y) * along.y + (b - a.z) * along.z;
            *t = (along * scale).clamp(0., 1.) * 64.;
        }
        let mut indices = [0u32; 16];
        let mut weights = [0f32; 16];
        for step in ASTC_WEIGHTS.windows(2) {
            let (low, high) = (step[0], step[1]);
            for ((t, index), weight) in at.iter().zip(&mut indices).zip(&mut weights) {
                // Past the middle of a step its upper weight is nearer.
                let nearer = t - low < high - t;
                *index += if nearer { 0 } else { 1 };
                *weight = if nearer { *weight } else { high };
            }
        }
        let mut errors = [0f32; 16];
        for ((((error, w), r), g), b) in errors
            .iter_mut()
            .zip(weights)
            .zip(reds)
            .zip(greens)
            .zip(blues)
        {
            let w = w / 64.;
            let (r, g, b) = (
                a.x + along.x * w - r,
                a.y + along.y * w - g,
                a.z + along.z * w - b,
            );
            *error = r * r + g * g + b * b;
        }
        let error = errors.iter().sum::<f32>();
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
            let t = ASTC_WEIGHTS[index as usize] / 64.;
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
        .fold(0u128, |w, (i, index)| w | u128::from(index) << (3 * i));
    (bits | weights.reverse_bits()).to_le_bytes()
}

/// ETC2 individual mode with a per-subblock modifier search and EAC alpha.
#[cfg(feature = "profile-etc2")]
#[inline]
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
    let base = u8::midpoint(lo, hi);
    let mul = (hi - lo).div_ceil(29);
    let mut alpha = (u64::from(base) << 56) | (u64::from(mul) << 52);
    for (i, p) in block.iter().enumerate() {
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
    let mut selectors = 0u32;
    for side in 0..2 {
        let indices = std::array::from_fn::<_, 8, _>(|i| i / 2 * 4 + side * 2 + i % 2);
        let color = std::array::from_fn::<_, 3, _>(|c| {
            let mean = indices.iter().map(|&i| i32::from(block[i][c])).sum::<i32>();
            let nibble = (mean + 68) / 136;
            out[8 + c] |= (nibble as u8) << (4 - 4 * side);
            nibble * 17
        });
        let mut best = (i32::MAX, 0, 0);
        for (table, [a, b]) in TABLE.into_iter().enumerate() {
            let mut error = 0;
            let mut bits = 0;
            for i in indices {
                let mut choice = (i32::MAX, 0);
                for (code, m) in [a, b, -a, -b].into_iter().enumerate() {
                    let diff = color
                        .iter()
                        .zip(block[i])
                        .map(|(&v, x)| ((v + m).clamp(0, 255) - i32::from(x)).pow(2))
                        .sum::<i32>();
                    choice = choice.min((diff, code as u32));
                }
                error += choice.0;
                bits |= ((choice.1 & 1) | ((choice.1 & 2) << 15)) << (i % 4 * 4 + i / 4);
            }
            best = best.min((error, table as u8, bits));
        }
        out[11] |= best.1 << (5 - 3 * side);
        selectors |= best.2;
    }
    out[12..].copy_from_slice(&selectors.to_be_bytes());
    out
}
