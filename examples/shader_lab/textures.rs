//! Two repeating inlay patterns, filtered in linear light once at startup.
use crate::GalleryScene;
use anyhow::Result;
use vela::{gpu::wgpu as w, prelude::Mesh, texture::Texture};

pub fn gallery_maps(
    device: &w::Device,
    queue: &w::Queue,
    gallery: &mut GalleryScene,
    file: Option<&str>,
) -> Result<Option<Texture>> {
    let maps = match file {
        #[cfg(feature = "ktx2")]
        Some(path) => {
            vela::texture::Ktx2::parse(&std::fs::read(path)?)?.upload(device, queue, 128 << 20)?
        }
        #[cfg(not(feature = "ktx2"))]
        Some(_) => anyhow::bail!("--ktx2 requires --features ktx2"),
        #[cfg(feature = "texture-rgba8")]
        None => inlays(device, queue)?,
        #[cfg(not(feature = "texture-rgba8"))]
        None => return Ok(None),
    };
    let targets = [gallery.hero_torus, gallery.hero_sphere]
        .into_iter()
        .chain(gallery.orbiters.iter().map(|orb| orb.id));
    for (index, id) in targets.enumerate() {
        if let Some(mesh) = gallery.scene.get_mut::<Mesh>(id) {
            mesh.base_map = Some(index as u32 % maps.texture.depth_or_array_layers());
        }
    }
    Ok(Some(maps))
}

#[cfg(feature = "texture-rgba8")]
pub fn inlays(device: &w::Device, queue: &w::Queue) -> Result<Texture> {
    use vela::texture::TextureLayout;
    const SIDE: usize = 256;
    let layout = TextureLayout {
        format: w::TextureFormat::Rgba8UnormSrgb,
        size: w::Extent3d {
            width: SIDE as u32,
            height: SIDE as u32,
            depth_or_array_layers: 2,
        },
        mip_count: SIDE.ilog2() + 1,
    };
    let mut mask = Vec::with_capacity(2 * SIDE * SIDE);
    for layer in 0..2 {
        for y in 0..SIDE {
            for x in 0..SIDE {
                let diagonal = (x + y) % 32;
                let cross = (x + SIDE - y) % 32;
                let bright = if layer == 0 {
                    matches!(diagonal, 0..=2 | 7..=23)
                } else {
                    diagonal < 2
                        || cross < 2
                        || ((x / 16 + y / 16) % 2 == 0 && (4..28).contains(&cross))
                };
                mask.push(if bright { 1.0_f32 } else { 0.025 });
            }
        }
    }
    let mut levels = Vec::with_capacity(layout.mip_count as usize);
    for mip in 0..layout.mip_count {
        let side = SIDE >> mip;
        let mut bytes = Vec::with_capacity(mask.len() * 4);
        for &linear in &mask {
            let s = ((1.055 * linear.powf(1.0 / 2.4) - 0.055) * 255.0).round() as u8;
            bytes.extend_from_slice(&[s, s, s, 255]);
        }
        levels.push(bytes);
        if side > 1 {
            // Compact in place. Each source row pair belongs to one layer.
            for y in 0..side {
                for x in 0..side / 2 {
                    let i = 2 * (y * side + x);
                    mask[y * (side / 2) + x] =
                        (mask[i] + mask[i + 1] + mask[i + side] + mask[i + side + 1]) * 0.25;
                }
            }
            mask.truncate(mask.len() / 4);
        }
    }
    Ok(Texture::upload(device, queue, layout, &levels)?)
}
