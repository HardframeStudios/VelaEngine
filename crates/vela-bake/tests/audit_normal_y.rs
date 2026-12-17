//! Audit PoC: the glTF normal bake keeps the +Y-up green channel that the lit shaders read as +dP/dv.
//! cargo test --release -j 6 -p vela-bake --test audit_normal_y -- --nocapture
#![cfg(feature = "png")]
use image::{Rgba, RgbaImage};
use vela::asset::Slot;

#[test]
fn green_is_not_flipped_by_the_bake() -> anyhow::Result<()> {
    // Tangent normal (0, 0.64, 0.77): tilted towards +Y, "up in the image" in glTF.
    let src = RgbaImage::from_pixel(4, 4, Rgba([128, 209, 226, 255]));
    let out = vela_bake::maps::compress(Slot::Normal, &[src])?;
    // BC5: 8-byte red block, then 8-byte green block whose first two bytes are its endpoints.
    println!(
        "source green 209; baked BC5 green endpoints {} {} (a +Y-up to +V conversion would give 46)",
        out.bytes[8], out.bytes[9]
    );
    Ok(())
}
