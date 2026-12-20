#![cfg(feature = "pbr")]
use vela_texture::{TextureError, pack_orm};

#[test]
fn unaligned_planes_and_all_tail_lengths() -> Result<(), TextureError> {
    let input = std::array::from_fn::<_, 400, _>(|i| i as u8);
    for n in 0..=129 {
        let mut pixels = [[0; 4]; 131];
        let (ao, roughness, metal) = (&input[1..1 + n], &input[132..132 + n], &input[263..263 + n]);
        pack_orm(&mut pixels[1..1 + n], ao, roughness, metal)?;
        assert_eq!(pixels[0], [0; 4]);
        assert_eq!(pixels[n + 1], [0; 4]);
        for (i, pixel) in pixels[1..1 + n].iter().enumerate() {
            assert_eq!(*pixel, [ao[i], roughness[i], metal[i], 255]);
        }
        let before = pixels;
        assert!(pack_orm(&mut pixels, ao, roughness, metal).is_err());
        assert_eq!(before, pixels);
    }
    Ok(())
}

#[test]
fn pack_ormh_packs_height_channel() -> Result<(), TextureError> {
    let n = 67usize;
    let ao: Vec<u8> = (0..n).map(|i| (i * 3) as u8).collect();
    let rough: Vec<u8> = (0..n).map(|i| (i * 5 + 11) as u8).collect();
    let metal: Vec<u8> = (0..n).map(|i| (i * 7 + 23) as u8).collect();
    let height: Vec<u8> = (0..n).map(|i| (i * 11 + 37) as u8).collect();
    let mut dst = vec![[0u8; 4]; n];
    vela_texture::pack_ormh(&mut dst, &ao, &rough, &metal, &height)?;
    for i in 0..n {
        assert_eq!(dst[i], [ao[i], rough[i], metal[i], height[i]]);
    }
    Ok(())
}

#[cfg(feature = "encode-bc")]
#[test]
fn simd_bc_encoders_and_mip_chain_contracts() -> Result<(), TextureError> {
    use vela_texture::{TextureFormat, encode};
    let (w, h) = (8u32, 8u32);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            let t = ((x + y) * 16) as u8;
            rgba[i] = t;
            rgba[i + 1] = 255 - t;
            rgba[i + 2] = (t / 2).saturating_add(64);
            rgba[i + 3] = 240;
        }
    }
    let mips = encode::generate_mips_rgba8(w, h, &rgba, true)?;
    assert_eq!(mips.len(), 4); // 8, 4, 2, 1
    assert_eq!(mips[0].len(), 8 * 8 * 4);
    assert_eq!(mips[3].len(), 4);

    let bc1 = encode::encode_bc1(w, h, &rgba)?;
    assert_eq!(bc1.len(), 4 * 8); // 2x2 blocks * 8 B
    let bc4 = encode::encode_bc4(w, h, &rgba, 4, 0)?;
    assert_eq!(bc4.len(), 4 * 8);
    let bc5 = encode::encode_bc5(w, h, &rgba, 4)?;
    assert_eq!(bc5.len(), 4 * 16);
    let bc7 = encode::encode_bc7_fast(w, h, &rgba)?;
    assert_eq!(bc7.len(), 4 * 16);
    // Verify BC7 Mode 6 header (0x40), exact 128-bit endpoint/p-bit/index decoding, and accuracy.
    const W4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];
    for (bi, blk) in bc7.as_chunks::<16>().0.iter().enumerate() {
        assert_eq!(blk[0] & 0x7F, 0x40, "expected BC7 mode 6 header bit");
        let bits = u128::from_le_bytes(*blk);
        let p0 = ((bits >> 63) & 1) as u32;
        let p1 = ((bits >> 64) & 1) as u32;
        let ep = |shift: u32, pbit: u32| ((((bits >> shift) & 0x7F) as u32) << 1) | pbit;
        let e0 = [ep(7, p0), ep(21, p0), ep(35, p0), ep(49, p0)];
        let e1 = [ep(14, p1), ep(28, p1), ep(42, p1), ep(56, p1)];
        let idx0 = ((bits >> 65) & 0x7) as usize;
        let bx = (bi % 2) * 4;
        let by = (bi / 2) * 4;
        for py in 0..4 {
            for px in 0..4 {
                let pi = py * 4 + px;
                let idx = if pi == 0 {
                    idx0
                } else {
                    ((bits >> (68 + (pi - 1) * 4)) & 0xF) as usize
                };
                let w = W4[idx];
                let src = ((by + py) * 8 + (bx + px)) * 4;
                for c in 0..4 {
                    let dec = ((64 - w) * e0[c] + w * e1[c] + 32) >> 6;
                    assert!(
                        dec.abs_diff(u32::from(rgba[src + c])) <= 3,
                        "BC7 Mode 6 decode mismatch ch={c}: dec={dec} orig={}",
                        rgba[src + c]
                    );
                }
            }
        }
    }
    let auto_bc7 = encode::encode_rgba8_to_format(TextureFormat::Bc7RgbaUnormSrgb, w, h, &rgba)?;
    assert_eq!(auto_bc7.len(), bc7.len());
    Ok(())
}
