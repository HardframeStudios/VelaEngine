use super::{Bake, Surface, resource};
use crate::maps;
use anyhow::{Result, ensure};
use gltf::{Document, material::AlphaMode};
use image::{
    Rgba, RgbaImage,
    imageops::{FilterType, resize},
};
use std::{borrow::Cow, path::Path};
use vela::asset::Slot;

/// Unique source-image pairs per array. ORM can use separate occlusion and
/// metallic-roughness images, or either alone with identity missing channels.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Sources(pub Option<usize>, pub Option<usize>);

pub fn layer(keys: &mut Vec<Sources>, sources: Sources) -> u32 {
    if sources == Sources(None, None) {
        return 0;
    }
    if let Some(i) = keys.iter().position(|&k| k == sources) {
        return i as u32 + 1;
    }
    keys.push(sources);
    keys.len() as u32
}

pub fn import(doc: &Document, buffers: &[Cow<'_, [u8]>], root: Option<&Path>) -> Result<Bake> {
    import_profile(doc, buffers, root, vela::asset::Profile::Bc)
}
pub fn import_profile(
    doc: &Document,
    buffers: &[Cow<'_, [u8]>],
    root: Option<&Path>,
    profile: vela::asset::Profile,
) -> Result<Bake> {
    import_selected(
        doc,
        buffers,
        root,
        profile,
        &vec![true; doc.materials().len()],
    )
}

pub fn import_selected(
    doc: &Document,
    buffers: &[Cow<'_, [u8]>],
    root: Option<&Path>,
    profile: vela::asset::Profile,
    selected: &[bool],
) -> Result<Bake> {
    ensure!(
        selected.len() == doc.materials().len(),
        "invalid material selection"
    );
    if doc.extensions_used().any(|e| e == "KHR_texture_transform") {
        eprintln!("glTF: KHR_texture_transform is not applied; bake transforms into TEXCOORD_0");
    }
    if doc.samplers().any(|s| {
        s.wrap_s() != gltf::texture::WrappingMode::Repeat
            || s.wrap_t() != gltf::texture::WrappingMode::Repeat
            || s.mag_filter().is_some()
            || s.min_filter().is_some()
    }) {
        eprintln!("glTF: custom sampler settings are replaced by Vela's repeat sampler");
    }
    let mut bake = Bake {
        profile,
        materials: Vec::with_capacity(doc.materials().len() + 1),
        geometries: Vec::with_capacity(doc.meshes().map(|m| m.primitives().len()).sum()),
        nodes: Vec::with_capacity(doc.nodes().len()),
        ..Bake::default()
    };
    let mut keys: [Vec<Sources>; 4] =
        std::array::from_fn(|_| Vec::with_capacity(doc.materials().len()));
    for (m, &use_material) in doc.materials().zip(selected) {
        if !use_material {
            continue;
        }
        let pbr = m.pbr_metallic_roughness();
        let base = pbr.base_color_texture();
        let normal = m.normal_texture();
        let ao = m.occlusion_texture();
        let mr = pbr.metallic_roughness_texture();
        let emissive = m.emissive_texture();
        macro_rules! source {
            ($map:ident) => {{
                if let Some(t) = &$map {
                    ensure!(t.tex_coord() == 0, "Vela materials require TEXCOORD_0");
                    Some(t.texture().source().index())
                } else {
                    None
                }
            }};
        }
        let maps = [
            layer(&mut keys[0], Sources(source!(base), None)),
            layer(&mut keys[1], Sources(source!(normal), None)),
            layer(&mut keys[2], Sources(source!(ao), source!(mr))),
            layer(&mut keys[3], Sources(source!(emissive), None)),
        ];
        bake.materials.push(Surface {
            base: pbr.base_color_factor(),
            metallic: pbr.metallic_factor(),
            roughness: pbr.roughness_factor(),
            emissive: m
                .emissive_factor()
                .map(|c| c * m.emissive_strength().unwrap_or(1.)),
            double_sided: u32::from(m.double_sided()),
            normal_scale: normal.map_or(1., |t| t.scale()),
            occlusion_strength: ao.map_or(1., |t| t.strength()),
            alpha: match m.alpha_mode() {
                AlphaMode::Opaque => 0,
                AlphaMode::Mask => 1,
                AlphaMode::Blend => 2,
            },
            cutoff: m.alpha_cutoff().unwrap_or(0.5),
            maps,
        });
    }
    let mut used = vec![false; doc.images().len()];
    for &Sources(a, b) in keys.iter().flatten() {
        for id in a.into_iter().chain(b) {
            used[id] = true;
        }
    }
    let mut images = Vec::with_capacity(doc.images().len());
    for (image, needed) in doc.images().zip(used) {
        if !needed {
            images.push(RgbaImage::default());
            continue;
        }
        let data = match image.source() {
            gltf::image::Source::Uri { uri, .. } => Cow::Owned(resource(uri, root)?),
            gltf::image::Source::View { view, .. } => {
                Cow::Borrowed(&buffers[view.buffer().index()][view.offset()..][..view.length()])
            }
        };
        images.push(image::load_from_memory(&data)?.into_rgba8());
    }
    for (slot, sources) in Slot::ALL.into_iter().zip(keys) {
        if sources.is_empty() {
            continue;
        }
        let mut layers = Vec::with_capacity(sources.len());
        for Sources(first, second) in sources {
            layers.push(match (slot, first, second) {
                (Slot::Orm, ao, mr) => {
                    Cow::Owned(orm(ao.map(|i| &images[i]), mr.map(|i| &images[i])))
                }
                // Vela reconstructs +dP/dv; glTF's tangent +Y is -dP/dv
                // with its upper-left texture origin. Convert before filtering.
                (Slot::Normal, Some(i), _) => {
                    let mut normal = images[i].clone();
                    flip_green(normal.as_mut());
                    Cow::Owned(normal)
                }
                (_, Some(i), _) => Cow::Borrowed(&images[i]),
                _ => anyhow::bail!("missing image"),
            });
        }
        #[cfg(feature = "texture-buckets")]
        maps::bucket(&mut bake, slot, &layers)?;
        #[cfg(not(feature = "texture-buckets"))]
        {
            let cutoffs = maps::alpha_masks(slot, &bake.materials, layers.len());
            bake.textures[slot as usize] =
                Some(maps::compress_layers(slot, &layers, profile, &cutoffs)?);
        }
    }
    Ok(bake)
}

pub fn orm(ao: Option<&RgbaImage>, mr: Option<&RgbaImage>) -> RgbaImage {
    let (w, h) = ao
        .into_iter()
        .chain(mr)
        .fold((1, 1), |(w, h), p| (w.max(p.width()), h.max(p.height())));
    let fit = |img: &RgbaImage| {
        (img.dimensions() != (w, h)).then(|| resize(img, w, h, FilterType::Triangle))
    };
    let (a, b) = (ao.and_then(fit), mr.and_then(fit));
    RgbaImage::from_fn(w, h, |x, y| {
        let occlusion = a.as_ref().or(ao).map_or(255, |p| p.get_pixel(x, y)[0]);
        let channels = b.as_ref().or(mr).map_or([255; 4], |p| p.get_pixel(x, y).0);
        Rgba([occlusion, channels[1], channels[2], 255])
    })
}
/// Flip normal-map Y in place, preserving red, blue and alpha exactly.
pub fn flip_green(bytes: &mut [u8]) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let bytes = {
        use std::arch::aarch64::*;
        let (blocks, tail) = bytes.as_chunks_mut::<16>();
        // SAFETY: this block is compiled only for targets with NEON enabled.
        let mask = unsafe { vreinterpretq_u8_u32(vdupq_n_u32(u32::from_ne_bytes([0, 255, 0, 0]))) };
        for block in blocks {
            // SAFETY: NEON is enabled; each exclusive block spans exactly one
            // unaligned 16-byte load and store. No access touches the tail.
            unsafe { vst1q_u8(block.as_mut_ptr(), veorq_u8(vld1q_u8(block.as_ptr()), mask)) };
        }
        tail
    };
    for p in bytes.as_chunks_mut::<4>().0 {
        p[1] = !p[1];
    }
}
