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
