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

/// Search cuts on both axes to separate rectangular outliers as well as
/// small maps. Limit to two bindings per semantic, without bindless features.
/// Prefix/suffix maxima give O(n log n) time and deterministic layer IDs.
#[cfg(feature = "texture-buckets")]
pub fn bucket(bake: &mut crate::Bake, slot: Slot, layers: &[impl Borrow<RgbaImage>]) -> Result<()> {
    use vela::asset::BUCKET;
    ensure!(
        slot != Slot::Environment && !layers.is_empty(),
        "invalid material bucket"
    );
    let count = layers.len();
    let dims = |i: usize| {
        let (w, h) = layers[i].borrow().dimensions();
        [w.div_ceil(4), h.div_ceil(4)]
    };
    let extend = |[w, h]: [u32; 2], i| [w.max(dims(i)[0]), h.max(dims(i)[1])];
    let cost = |[w, h]: [u32; 2], n| u128::from(w) * u128::from(h) * n as u128;
    let mut order: Vec<_> = (0..count).collect();
    let mut best = order.clone();
    let mut minimum = cost((0..count).fold([0; 2], extend), count);
    let mut split = count;
    let mut suffix = vec![[0; 2]; count + 1];
    for axis in 0..2 {
        order.sort_unstable_by_key(|&i| (dims(i)[axis], dims(i)[1 - axis], i));
        for (j, &i) in order.iter().enumerate().rev() {
            suffix[j] = extend(suffix[j + 1], i);
        }
        let mut prefix = [0; 2];
        let mut cut = None;
        for (j, &i) in order.iter().enumerate().take(count - 1) {
            prefix = extend(prefix, i);
            let k = j + 1;
            let bytes = cost(prefix, k) + cost(suffix[k], count - k);
            if bytes < minimum {
                minimum = bytes;
                cut = Some(k);
            }
        }
        if let Some(k) = cut {
            split = k;
            best.copy_from_slice(&order);
        }
    }
    let index = slot as usize;
    let mut remap = vec![0; count + 1];
    for (tier, group) in [best[..split].iter(), best[split..].iter()]
        .into_iter()
        .enumerate()
    {
        if group.len() == 0 {
            continue;
        }
        let mut refs = Vec::with_capacity(group.len());
        for &i in group {
            refs.push(layers[i].borrow());
            remap[i + 1] = refs.len() as u32 | if tier == 1 { BUCKET } else { 0 };
        }
        let mut data = compress_profile(slot, &refs, bake.profile)?;
        let binding = index + tier * 5;
        data.header.slot = (data.header.slot & !255) | binding as u32;
        bake.textures[binding] = Some(data);
    }
    for material in &mut bake.materials {
        material.maps[index] = *remap
            .get(material.maps[index] as usize)
            .context("invalid layer")?;
    }
    Ok(())
}

/// Resample layers to the same block-aligned extent. Filter RGB in linear
/// light and normalize averaged tangent normals before dropping their Z.
pub fn compress(slot: Slot, layers: &[impl Borrow<RgbaImage>]) -> Result<TextureData> {
    compress_profile(slot, layers, vela::asset::Profile::Bc)
}
pub fn compress_profile(
    slot: Slot,
    layers: &[impl Borrow<RgbaImage>],
    profile: vela::asset::Profile,
) -> Result<TextureData> {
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
        slot: slot as u32 | ((profile as u32) << 8),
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
            if profile != vela::asset::Profile::Bc {
                #[cfg(any(feature = "profile-astc", feature = "profile-etc2"))]
                crate::mobile::encode(
                    profile,
                    &rgba,
                    w as usize,
                    h as usize,
                    &mut bytes[start..start + stride],
                )?;
                #[cfg(not(any(feature = "profile-astc", feature = "profile-etc2")))]
                anyhow::bail!("mobile baking profile not enabled");
            } else {
                encode_into(
                    ImageView::rgba8(&rgba, w, h, w as usize * 4)?,
                    &settings,
                    &mut bytes[start..start + stride],
                )?;
            }
            offset += len;
        }
    }
    Ok(TextureData {
        header,
        diffuse: None,
        bytes,
    })
}
