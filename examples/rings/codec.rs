//! Solid-colour encoders for the procedural pack. BC7 stays the desktop path;
//! ASTC 4×4 void extents cover devices without BC.
/// The 8-bit colour a solid BC7 mode 6 block decodes to: 7-bit fields with p-bit 1.
pub fn colour(rgb: [u32; 3], shade: u32) -> [u8; 4] {
    let channel = |v: u32| (v.saturating_sub(shade * 12).min(127) as u8) * 2 + 1;
    [channel(rgb[0]), channel(rgb[1]), channel(rgb[2]), 255]
}

/// BC7 mode 6 block with equal endpoints and both p-bits set; every index
/// picks the same colour, which is the visible [`colour`].
pub fn bc7_solid(rgb: [u32; 3], shade: u32) -> [u8; 16] {
    let mut bits = 0x40u128 | (3 << 63);
    let channels = colour(rgb, shade).map(|c| c >> 1).into_iter();
    for (i, v) in channels.enumerate() {
        bits |= (u128::from(v) * 129) << (7 + i * 14);
    }
    bits.to_le_bytes()
}

/// ASTC LDR 4×4 void-extent block: all-ones extent and 16-bit UNORM RGBA,
/// one constant colour for all sixteen texels.
pub fn astc_solid(rgba: [u8; 4]) -> [u8; 16] {
    let mut block = [0xFF; 16];
    block[0] = 0xFC;
    block[1] = 0xFD;
    for (i, &v) in rgba.iter().enumerate() {
        block[8 + i * 2] = v;
        block[9 + i * 2] = v;
    }
    block
}

/// Pick the shade of one compressed block.
pub fn shade(block: usize, side: usize, seed: u32, id: usize) -> usize {
    let grain_id = (seed >> 12) as usize;
    let vein = (block % side + (block / side) * (1 + grain_id % 5) + id) % (7 + grain_id % 9);
    let grain = (block as u32).wrapping_mul(0x9165db15) ^ seed;
    if side == 1 {
        0
    } else if vein == 0 {
        2
    } else {
        (grain >> 31) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bc7_solid_decodes_to_the_palette_colour() {
        let rgb = [101, 118, 109];
        for shade in 0..3 {
            let c = colour(rgb, shade);
            let bits = u128::from_le_bytes(bc7_solid(rgb, shade));
            assert_eq!(bits & 0x7f, 0x40);
            assert_eq!((bits >> 63) & 3, 3);
            for (i, &expected) in c.iter().enumerate() {
                let field = ((bits >> (7 + i * 14)) & 0x7f) as u8;
                assert_eq!(field * 2 + 1, expected, "channel {i} shade {shade}");
            }
        }
    }

    #[test]
    fn astc_void_extent_is_a_constant_ldr_block() {
        let block = astc_solid([12, 34, 56, 255]);
        assert_eq!(&block[..2], &[0xFC, 0xFD]);
        assert!(block[2..8].iter().all(|&b| b == 0xFF));
        for (i, color) in [12u16, 34, 56, 255].into_iter().enumerate() {
            let value = u16::from_le_bytes([block[8 + i * 2], block[9 + i * 2]]);
            assert_eq!(value, color * 257);
        }
    }
}
