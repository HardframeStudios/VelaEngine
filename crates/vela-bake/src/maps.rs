use crate::TextureData;
use anyhow::{Context, Result, ensure};
use image::{
    Rgba32FImage, RgbaImage,
    imageops::{FilterType, resize},
};
use std::borrow::Borrow;
use texture_compressor::{Effort, Format, ImageView, Settings, encode_into};
use vela::{
    asset::{ImageHeader, Slot},
    glam::Vec3,
};

pub fn linear(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}
pub fn srgb(x: f32) -> f32 {
    if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1. / 2.4) - 0.055
    }
}

/// Resample layers to the same block-aligned extent. Filter RGB in linear
/// light and normalize averaged tangent normals before dropping their Z.
pub fn compress(slot: Slot, layers: &[impl Borrow<RgbaImage>]) -> Result<TextureData> {
    ensure!(
        !layers.is_empty() && slot != Slot::Environment,
        "invalid color array"
    );
    let extent = |f: fn(&RgbaImage) -> u32| {
        layers
            .iter()
            .map(|layer| f(layer.borrow()))
            .max()
            .and_then(|n| n.checked_next_multiple_of(4))
            .context("invalid map extent")
    };
    let width = extent(RgbaImage::width)?;
    let height = extent(RgbaImage::height)?;
    ensure!(
        width > 0 && height > 0 && layers.iter().all(|l| !l.borrow().is_empty()),
        "empty image"
    );
    let header = ImageHeader {
        slot: slot as u32,
        width,
        height,
        layers: layers.len().try_into()?,
    };
    let mut bytes = vec![0; crate::chain_size(header)?];
    let color = matches!(slot, Slot::Base | Slot::Emissive);
    let format = if slot == Slot::Normal {
        Format::Bc5
    } else {
        Format::Bc7
    };
    let settings = Settings::new(format, Effort::Fast);
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    for (layer, src) in layers.iter().enumerate() {
        let src = src.borrow();
        let mut img = Rgba32FImage::from_fn(src.width(), src.height(), |x, y| {
            let mut p = src.get_pixel(x, y).0.map(|b| f32::from(b) / 255.);
            if color {
                for c in &mut p[..3] {
                    *c = linear(*c);
                }
            }
            image::Rgba(p)
        });
        let mut offset = 0;
        for mip in 0..header.mip_count() {
            let (w, h) = ((width >> mip).max(1), (height >> mip).max(1));
            if img.dimensions() != (w, h) {
                img = resize(&img, w, h, FilterType::Triangle);
            }
            rgba.clear();
            for sample in img.pixels_mut() {
                let mut p = sample.0;
                if color {
                    for c in &mut p[..3] {
                        *c = srgb(*c);
                    }
                }
                if slot == Slot::Normal {
                    let n = (Vec3::from_slice(&p) * 2. - Vec3::ONE).normalize_or(Vec3::Z);
                    p[..3].copy_from_slice(&((n + Vec3::ONE) * 0.5).to_array());
                    sample.0 = p;
                }
                rgba.extend(p.map(|x| (x * 255.).round() as u8));
            }
            let len = header.level_bytes(mip).context("image too large")?;
            let stride = len / header.layers as usize;
            let start = offset + stride * layer;
            encode_into(
                ImageView::rgba8(&rgba, w, h, w as usize * 4)?,
                &settings,
                &mut bytes[start..start + stride],
            )?;
            offset += len;
        }
    }
    Ok(TextureData {
        header,
        diffuse: None,
        bytes,
    })
}
