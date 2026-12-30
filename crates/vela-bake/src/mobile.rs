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

/// The error of the mean of an ETC2 block counts as that of so many texels: from afar the mean is
/// all that is seen of a surface.
#[cfg(feature = "profile-etc2")]
pub const ETC2_MEAN_WEIGHT: f32 = 16.;

/// Planar blocks with less error than this, a sixth of a level a texel, are not searched further.
#[cfg(feature = "profile-etc2")]
pub const ETC2_ENOUGH: f32 = 24.;

/// The 8-bit value of a colour stored in `bits`, its highest bits repeated below.
#[cfg(feature = "profile-etc2")]
#[inline]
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
#[inline]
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

/// The near and the far modifier of each ETC2 table; a texel adds or takes one of them.
#[cfg(feature = "profile-etc2")]
pub const ETC2_NEAR: [f32; 8] = [2., 5., 9., 13., 18., 24., 33., 47.];
#[cfg(feature = "profile-etc2")]
pub const ETC2_FAR: [f32; 8] = [8., 17., 29., 42., 60., 80., 106., 183.];
/// Bases tried for a half of a block, a third of a stored step apart, and for one that touches 0
/// or 255, where counting the clamp costs more than it gains to try many.
#[cfg(feature = "profile-etc2")]
pub const ETC2_BASES: usize = 7;
#[cfg(feature = "profile-etc2")]
pub const ETC2_CLAMPED_BASES: usize = 3;
/// Four bits a channel can only win where the halves are this far apart: closer ones fit a base of
/// five bits and a step to the next.
#[cfg(feature = "profile-etc2")]
pub const ETC2_APART: f32 = 20.;

/// A base of a half as stored, its best table, the squared error of the texels, and how far they
/// come out in sum.
#[cfg(feature = "profile-etc2")]
#[derive(Clone, Copy, Default)]
pub struct Etc2Base {
    pub error: f32,
    pub color: [i32; 3],
    pub table: usize,
    pub off: [f32; 3],
}

/// Half of an ETC2 block, by channel.
#[cfg(feature = "profile-etc2")]
pub struct Etc2Half {
    pub channels: [[f32; 8]; 3],
    /// Sums of the channels of every texel.
    pub gray: [f32; 8],
    pub sums: [f32; 3],
    pub square: f32,
    /// A texel is so close to 0 or 255 that the clamp of the decoder matters.
    pub clamped: bool,
}

#[cfg(feature = "profile-etc2")]
impl Etc2Half {
    #[inline]
    pub fn new(channels: [[f32; 8]; 3]) -> Self {
        let [r, g, b] = &channels;
        let texels = || channels.iter().flatten();
        Self {
            gray: std::array::from_fn(|i| r[i] + g[i] + b[i]),
            sums: channels.map(|channel| channel.iter().sum()),
            square: texels().map(|v| v * v).sum(),
            clamped: texels().any(|&v| !(2. ..=253.).contains(&v)),
            channels,
        }
    }

    /// The best table for a base of `color`, the error and the sums of the offsets. A modifier is
    /// the same for all channels, so the sum of the channels is enough to choose it.
    #[inline]
    pub fn free(&self, color: [f32; 3]) -> (f32, usize, [f32; 3]) {
        let gray = color[0] + color[1] + color[2];
        let mut costs = [0f32; 8];
        for texel in self.gray {
            let twice = 2. * (texel - gray).abs();
            let cost = |m: &[f32; 8]| m.map(|m| m * (3. * m - twice));
            let (near, far) = (cost(&ETC2_NEAR), cost(&ETC2_FAR));
            for ((cost, near), far) in costs.iter_mut().zip(near).zip(far) {
                *cost += if near < far { near } else { far };
            }
        }
        let (table, cost) = least(&costs);
        let (near, far) = (ETC2_NEAR[table], ETC2_FAR[table]);
        let moved = |texel: &f32| {
            let off = texel - gray;
            let far_off = off.abs() > 1.5 * (near + far);
            (if far_off { far } else { near }).copysign(off)
        };
        let moved = self.gray.iter().map(moved).sum::<f32>();
        let plain = (0..3).map(|c| color[c] * (8. * color[c] - 2. * self.sums[c]));
        (
            self.square + plain.sum::<f32>() + cost,
            table,
            std::array::from_fn(|c| 8. * color[c] + moved - self.sums[c]),
        )
    }

    /// [`Self::free`] with the clamp of the decoder.
    #[inline]
    pub fn clamp(&self, color: [f32; 3]) -> (f32, usize, [f32; 3]) {
        let shade = |m: &[f32; 8], sign: f32| {
            color.map(|v| {
                m.map(|m| {
                    let v = v + sign * m;
                    let v = if v > 0. { v } else { 0. };
                    if v < 255. { v } else { 255. }
                })
            })
        };
        let shades = [
            shade(&ETC2_NEAR, 1.),
            shade(&ETC2_FAR, 1.),
            shade(&ETC2_NEAR, -1.),
            shade(&ETC2_FAR, -1.),
        ];
        let [r, g, b] = &self.channels;
        let mut costs = [0f32; 8];
        for ((r, g), b) in r.iter().zip(g).zip(b) {
            let mut nearest = [f32::INFINITY; 8];
            for shade in &shades {
                let cost: [f32; 8] = std::array::from_fn(|i| {
                    let (r, g, b) = (shade[0][i] - r, shade[1][i] - g, shade[2][i] - b);
                    r * r + g * g + b * b
                });
                for (nearest, cost) in nearest.iter_mut().zip(cost) {
                    *nearest = if cost < *nearest { cost } else { *nearest };
                }
            }
            for (cost, nearest) in costs.iter_mut().zip(nearest) {
                *cost += nearest;
            }
        }
        let (table, cost) = least(&costs);
        let shades = shades.map(|shade| shade.map(|channel| channel[table] as i32));
        let mut off = [0; 3];
        for ((r, g), b) in r.iter().zip(g).zip(b) {
            let texel = [*r as i32, *g as i32, *b as i32];
            let (code, _) = etc2_nearest(&shades, texel);
            for ((off, shade), v) in off.iter_mut().zip(shades[code]).zip(texel) {
                *off += shade - v;
            }
        }
        (cost, table, off.map(|off| off as f32))
    }

    /// Bases of `bits` a channel, darker and brighter than the mean, and how many they are.
    #[inline]
    pub fn bases(&self, bits: u32) -> ([Etc2Base; ETC2_BASES], usize) {
        let top = (1 << bits) - 1;
        let mean = self.sums.map(|sum| sum * (top as f32 / (8. * 255.)) + 0.5);
        let tries = if self.clamped {
            ETC2_CLAMPED_BASES
        } else {
            ETC2_BASES
        };
        let mut bases = [Etc2Base::default(); ETC2_BASES];
        let mut len = 0;
        for i in 0..tries {
            let shift = (i as f32 - (tries / 2) as f32) / 3.;
            let color = mean.map(|v| ((v + shift).max(0.) as i32).min(top));
            if len > 0 && bases[len - 1].color == color {
                continue;
            }
            let wide = color.map(|v| etc2_level(v, bits) as f32);
            let (error, table, off) = if self.clamped {
                self.clamp(wide)
            } else {
                self.free(wide)
            };
            bases[len] = Etc2Base {
                error,
                color,
                table,
                off,
            };
            len += 1;
        }
        (bases, len)
    }
}

/// Which texel of the block the `i`-th one of a half is. Halves lie side by side, or one above the
/// other in a flipped block.
#[cfg(feature = "profile-etc2")]
#[inline]
pub const fn etc2_texel(flip: bool, half: usize, i: usize) -> usize {
    if flip {
        half * 8 + i
    } else {
        i / 2 * 4 + half * 2 + i % 2
    }
}

/// ETC2 differential and individual modes, both ways to halve the block: the block with the least
/// error of the texels and of their mean, if that is below `limit`.
#[cfg(feature = "profile-etc2")]
#[inline]
pub fn etc2_halves(channels: &[[f32; 16]; 3], limit: f32) -> Option<u64> {
    let mut best = (limit, false, 0, [Etc2Base::default(); 2]);
    for flip in [false, true] {
        let halves: [Etc2Half; 2] = std::array::from_fn(|half| {
            Etc2Half::new(std::array::from_fn(|c| {
                std::array::from_fn(|i| channels[c][etc2_texel(flip, half, i)])
            }))
        });
        let apart = |c: usize| (halves[0].sums[c] - halves[1].sums[c]).abs() >= 8. * ETC2_APART;
        for bits in [5, 4] {
            if bits == 4 && !(0..3).any(apart) {
                continue;
            }
            let ((first, n), (second, m)) = (halves[0].bases(bits), halves[1].bases(bits));
            for a in &first[..n] {
                for b in &second[..m] {
                    let step = |c: usize| (-4..4).contains(&(b.color[c] - a.color[c]));
                    if a.error + b.error >= best.0 || (bits == 5 && !(0..3).all(step)) {
                        continue;
                    }
                    let off = |c: usize| (a.off[c] + b.off[c]) * (a.off[c] + b.off[c]);
                    let mean = (off(0) + off(1) + off(2)) / 256.;
                    let error = a.error + b.error + ETC2_MEAN_WEIGHT * mean;
                    if error < best.0 {
                        best = (error, flip, bits, [*a, *b]);
                    }
                }
            }
        }
    }
    let (_, flip, bits, [a, b]) = best;
    if bits == 0 {
        return None;
    }
    let mut word = (a.table as u64) << 37
        | (b.table as u64) << 34
        | u64::from(bits == 5) << 33
        | u64::from(flip) << 32;
    for (c, (a, b)) in a.color.into_iter().zip(b.color).enumerate() {
        let pair = if bits == 5 {
            a << 3 | ((b - a) & 7)
        } else {
            a << 4 | b
        };
        word |= (pair as u64) << (56 - 8 * c);
    }
    for (half, base) in [a, b].into_iter().enumerate() {
        let color = base.color.map(|v| etc2_level(v, bits));
        let (near, far) = (ETC2_NEAR[base.table] as i32, ETC2_FAR[base.table] as i32);
        let shades = [near, far, -near, -far].map(|m| color.map(|v| (v + m).clamp(0, 255)));
        for i in 0..8 {
            let i = etc2_texel(flip, half, i);
            let (code, _) = etc2_nearest(&shades, channels.map(|channel| channel[i] as i32));
            let code = code as u64;
            word |= ((code & 1) | ((code & 2) << 15)) << (i % 4 * 4 + i / 4);
        }
    }
    Some(word)
}

/// ETC2 planar, differential or individual mode, whichever is closest, and EAC alpha.
#[cfg(feature = "profile-etc2")]
#[inline]
pub fn etc2(block: &Block) -> [u8; 16] {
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
    let (error, planar) = etc2_planar(&channels);
    let halves = (error >= ETC2_ENOUGH).then(|| etc2_halves(&channels, error));
    let color = halves.flatten().unwrap_or(planar);
    out[8..].copy_from_slice(&color.to_be_bytes());
    out
}
