//! Mips built while loading follow the material, not only the format.
use anyhow::{Context, Result};
use vela::{
    asset::{OwnedExtraLayer, Slot},
    texture::{AlphaMode, TextureFormat as F},
};

pub fn first_mip(slot: Slot, format: F, px: &[[u8; 4]; 4], alpha: AlphaMode) -> Result<Vec<u8>> {
    let layer =
        OwnedExtraLayer::from_rgba8_with_alpha(slot, 2, 2, format, px.as_flattened(), alpha)?;
    layer.mips.get(1).cloned().context("second level")
}

#[test]
fn loader_mips_follow_the_material() -> Result<()> {
    let white = [255, 255, 255, 255];
    let hidden = [[0, 0, 0, 0], white, white, [0, 0, 0, 0]];
    let base = |alpha| first_mip(Slot::Base, F::Rgba8UnormSrgb, &hidden, alpha);
    assert_eq!(base(AlphaMode::Blend)?, [255, 255, 255, 128]);
    assert_eq!(base(AlphaMode::Opaque)?, [188, 188, 188, 128]);
    // A single texel cannot be half kept: it stays, as solid as it can be.
    let kept = base(AlphaMode::Mask(0.5))?;
    assert!(kept[..3] == [255; 3] && kept[3] >= 128, "{kept:?}");
    let plain =
        OwnedExtraLayer::from_rgba8(Slot::Base, 2, 2, F::Rgba8UnormSrgb, hidden.as_flattened())?;
    assert_eq!(plain.mips.get(1), Some(&base(AlphaMode::Opaque)?));
    // Only the base map has an alpha to weight by. ORM keeps height there.
    let emissive = first_mip(Slot::Emissive, F::Rgba8UnormSrgb, &hidden, AlphaMode::Blend)?;
    assert_eq!(emissive, [188, 188, 188, 128]);
    let orm = first_mip(Slot::Orm, F::Rgba8Unorm, &hidden, AlphaMode::Blend)?;
    assert_eq!(orm, [128; 4]);
    // Two-channel normals: 0 and 45 degrees meet at 22.5, whatever B holds.
    let bevel = |b| {
        [
            [128, 128, b, 0],
            [218, 128, b, 9],
            [128, 128, b, 0],
            [218, 128, b, 9],
        ]
    };
    for b in [0, 128, 255] {
        let mip = first_mip(Slot::Normal, F::Rg8Unorm, &bevel(b), AlphaMode::Blend)?;
        let x = f32::from(mip[0]) / 127.5 - 1.;
        assert!(
            (x.asin().to_degrees() - 22.5).abs() < 0.6,
            "{mip:?} with B = {b}"
        );
    }
    Ok(())
}
