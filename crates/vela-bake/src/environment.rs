use crate::TextureData;
use anyhow::{Context, Result, ensure};
use texture_compressor::{Effort, Format, HdrImageView, Settings, encode_hdr_into};
use vela::asset::{ImageHeader, Slot};
use vela_ibl::Probe;

/// Prefilter before compression. Each face has its own partial block even at
/// 2x2 and 1x1; compressing the six faces as one tall image would mix them.
pub fn compress(
    pixels: &[[f32; 3]],
    extent: [u32; 2],
    size: u32,
    samples: u32,
) -> Result<TextureData> {
    compress_profile(vela::asset::Profile::Bc, pixels, extent, size, samples)
}

pub fn compress_profile(
    profile: vela::asset::Profile,
    pixels: &[[f32; 3]],
    extent: [u32; 2],
    size: u32,
    samples: u32,
) -> Result<TextureData> {
    compress_with_effort(profile, pixels, extent, size, samples, Effort::Fast)
}

pub fn compress_with_effort(
    profile: vela::asset::Profile,
    pixels: &[[f32; 3]],
    extent: [u32; 2],
    size: u32,
    samples: u32,
    effort: Effort,
) -> Result<TextureData> {
    ensure!(size >= 4, "BC6H cube sides must be at least four texels");
    let probe = Probe::bake(pixels, extent, size, samples)
        .context("invalid panorama, face size or sample count")?;
    let header = ImageHeader {
        slot: Slot::Environment as u32 | ((profile as u32) << 8),
        width: size,
        height: size,
        layers: 6,
    };
    if profile != vela::asset::Profile::Bc {
        return Ok(TextureData {
            header,
            diffuse: Some(probe.diffuse),
            bytes: bytemuck::cast_slice(&probe.texels).to_vec(),
            upscale_waste_bytes: 0,
            bc1_blocked_by: Vec::new(),
        });
    }
    let settings = Settings::new(Format::Bc6hUf16, effort);
    let mut bytes = vec![0; crate::chain_size(header)?];
    let mut src = probe.texels.as_slice();
    let mut dst = bytes.as_mut_slice();
    for mip in 0..header.mip_count() {
        let side = size >> mip;
        let face_len = header.level_bytes(mip).context("cube too large")? / 6;
        for _ in 0..6 {
            let (face, rest) = src.split_at((side * side) as usize);
            src = rest;
            let (blocks, rest) = dst.split_at_mut(face_len);
            dst = rest;
            let image = HdrImageView::rgba_f16(face.as_flattened(), side, side, side as usize * 4)?;
            encode_hdr_into(image, &settings, blocks)?;
        }
    }
    Ok(TextureData {
        header,
        diffuse: Some(probe.diffuse),
        bytes,
        upscale_waste_bytes: 0,
        bc1_blocked_by: Vec::new(),
    })
}
