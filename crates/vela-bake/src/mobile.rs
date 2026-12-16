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

/// ASTC LDR 4×4, one partition, direct RGBA (CEM 12), 16 QUANT_4 weights.
#[cfg(feature = "profile-astc")]
pub fn astc(block: &Block) -> [u8; 16] {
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

/// ETC2 individual mode with a per-subblock modifier search and EAC alpha.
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
