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

/// Encode whole block rows independently, using the existing Vela worker
/// pool instead of linking a second scheduler into the offline baker.
pub fn encode_bc(rgba: &[u8], w: u32, h: u32, settings: &Settings, out: &mut [u8]) -> Result<()> {
    use std::sync::Mutex;
    use vela::workers::{cpu_count, parallel_map};
    let row = w as usize * 4;
    let workers = cpu_count();
    if workers < 2 || rgba.len() < 256 * 256 * 4 || h <= 4 {
        encode_into(ImageView::rgba8(rgba, w, h, row)?, settings, out)?;
        return Ok(());
    }
    ensure!(w > 0 && rgba.len() == row * h as usize, "invalid BC source");
    let blocks = (h as usize).div_ceil(4);
    ensure!(
        out.len() == blocks * (w as usize).div_ceil(4) * 16,
        "invalid BC output"
    );
    let grain = blocks.div_ceil(workers * 2);
    let parts: Vec<_> = out
        .chunks_mut(grain * (out.len() / blocks))
        .map(Mutex::new)
        .collect();
    for result in parallel_map(parts.len(), workers, |i| -> Result<()> {
        let y = i * grain * 4;
        let rows = (h as usize - y).min(grain * 4);
        let image = ImageView::rgba8(&rgba[y * row..(y + rows) * row], w, rows as u32, row)?;
        let mut dest = parts[i]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        encode_into(image, settings, &mut dest)?;
        Ok(())
    }) {
        result?;
    }
    Ok(())
}

/// Periodic triangle filter for a halving mip. At half-pixel phase the
/// separable weights are [1,3,3,1]/8. Keep the odd-size resampler for NPOT.
pub fn repeat_half(src: &Rgba32FImage) -> Rgba32FImage {
    let (w, h) = src.dimensions();
    let dw = (w / 2).max(1);
    let dh = (h / 2).max(1);
    if (w > 1 && w % 2 != 0) || (h > 1 && h % 2 != 0) {
        return resize(src, dw, dh, FilterType::Triangle);
    }
    let offsets = |i: u32, n: u32| {
        if n == 1 {
            return [0; 4];
        }
        let x = 2 * i;
        [
            if x == 0 { n - 1 } else { x - 1 },
            x,
            x + 1,
            if x + 2 == n { 0 } else { x + 2 },
        ]
    };
    use vela::glam::Vec4;
    let filter = |[a, b, c, d]: [Vec4; 4]| ((a + d) + (b + c) * 3.) * 0.125;
    Rgba32FImage::from_fn(dw, dh, |x, y| {
        let cols = offsets(x, w);
        image::Rgba(
            filter(
                offsets(y, h)
                    .map(|iy| filter(cols.map(|ix| Vec4::from_array(src.get_pixel(ix, iy).0)))),
            )
            .to_array(),
        )
    })
}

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
    let masks = alpha_masks(slot, &bake.materials, count);
    let mut remap = vec![0; count + 1];
    for (tier, group) in [best[..split].iter(), best[split..].iter()]
        .into_iter()
        .enumerate()
    {
        if group.len() == 0 {
            continue;
        }
        let mut refs = Vec::with_capacity(group.len());
        let mut cutoffs = Vec::with_capacity(group.len());
        for &i in group {
            cutoffs.push(masks[i]);
            refs.push(layers[i].borrow());
            remap[i + 1] = refs.len() as u32 | if tier == 1 { BUCKET } else { 0 };
        }
        let mut data = compress_layers(slot, &refs, bake.profile, &cutoffs)?;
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
    compress_layers(slot, layers, profile, &[])
}

/// A single texture shared with blended materials or different cutoffs cannot
/// be rescaled consistently. Preserve its original alpha in this case.
pub fn alpha_masks(slot: Slot, materials: &[vela::asset::Surface], len: usize) -> Vec<Option<f32>> {
    let mut masks = vec![None; len];
    if slot != Slot::Base {
        return masks;
    }
    let mut shared = vec![false; len];
    for m in materials {
        let Some(i) = (m.maps[0] as usize).checked_sub(1).filter(|&i| i < len) else {
            continue;
        };
        if m.alpha == 0 || shared[i] {
            continue;
        }
        let cutoff = m.cutoff / m.base[3];
        if m.alpha != 1 || !(cutoff > 0. && cutoff <= 1.) || masks[i].is_some_and(|c| c != cutoff) {
            shared[i] = true;
            masks[i] = None;
        } else {
            masks[i] = Some(cutoff);
        }
    }
    masks
}

/// Select the alpha quantile nearest the source coverage. Use a bounded
/// histogram instead of sorting every mip or iterating over it per trial.
pub fn coverage_scale(image: &Rgba32FImage, cutoff: f32, coverage: f64) -> f32 {
    let target = (coverage * (image.len() / 4) as f64).round() as usize;
    if target == 0 {
        return 1.;
    }
    let mut histogram = [0usize; 256];
    for p in image.pixels() {
        histogram[(p[3] * 255.).round().clamp(0., 255.) as usize] += 1;
    }
    let mut count = 0;
    for i in (1..256).rev() {
        count += histogram[i];
        if count >= target {
            return ((cutoff * 255.).ceil() / i as f32).max(1.);
        }
    }
    1.
}

pub fn compress_layers(
    slot: Slot,
    layers: &[impl Borrow<RgbaImage>],
    profile: vela::asset::Profile,
    masks: &[Option<f32>],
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
        let mask = masks.get(layer).copied().flatten().map(|cutoff| {
            let n = src
                .pixels()
                .filter(|p| f32::from(p[3]) >= cutoff * 255.)
                .count();
            (cutoff, n as f64 / (src.len() / 4) as f64)
        });
        let mut img = Rgba32FImage::from_fn(src.width(), src.height(), |x, y| {
            let mut p = src.get_pixel(x, y).0.map(|b| f32::from(b) / 255.);
            if color {
                let alpha = if mask.is_some() { p[3] } else { 1. };
                for c in &mut p[..3] {
                    *c = linear(*c) * alpha;
                }
            }
            image::Rgba(p)
        });
        let mut offset = 0;
        for mip in 0..header.mip_count() {
            let (w, h) = ((width >> mip).max(1), (height >> mip).max(1));
            if img.dimensions() != (w, h) {
                img = if mip == 0 {
                    resize(&img, w, h, FilterType::Triangle)
                } else {
                    repeat_half(&img)
                };
            }
            let scale = mask.filter(|_| mip > 0).map_or(1., |(cutoff, coverage)| {
                coverage_scale(&img, cutoff, coverage)
            });
            rgba.clear();
            for sample in img.pixels_mut() {
                let mut p = sample.0;
                if mask.is_some() && p[3] > 0. {
                    let inv = p[3].recip();
                    for c in &mut p[..3] {
                        *c *= inv;
                    }
                    p[3] = (p[3] * scale).min(1.);
                }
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
                encode_bc(&rgba, w, h, &settings, &mut bytes[start..start + stride])?;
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
