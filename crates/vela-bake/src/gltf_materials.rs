//! glTF 2.0 material textures: streaming per-slot decode, content-hash dedup,
//! optional constant-map folding, resolution capping, and Toksvig roughness mips.
use super::{MapKind, MaterialMaps, resource};
use crate::{Bake, BakeOptions, Warning, WarningKind, maps};
use anyhow::Result;
use gltf::{Document, material::AlphaMode};
use image::{
    RgbaImage,
    imageops::{FilterType, resize},
};
use std::{borrow::Cow, collections::HashMap, path::Path};
use vela::asset::{Profile, Slot, Surface};
use vela_texture::Wrap;

pub use crate::map_filter::flip_green;

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Sources(pub Option<usize>, pub Option<usize>);

pub fn import(doc: &Document, buffers: &[Cow<'_, [u8]>], root: Option<&Path>) -> Result<Bake> {
    import_profile(doc, buffers, root, Profile::Bc)
}
pub fn import_profile(
    doc: &Document,
    buffers: &[Cow<'_, [u8]>],
    root: Option<&Path>,
    profile: Profile,
) -> Result<Bake> {
    let used = vec![true; doc.materials().len()];
    import_selected(doc, buffers, root, profile, &used)
}

pub fn import_selected(
    doc: &Document,
    buffers: &[Cow<'_, [u8]>],
    root: Option<&Path>,
    profile: Profile,
    used_material: &[bool],
) -> Result<Bake> {
    let opts = BakeOptions {
        profile,
        ..BakeOptions::default()
    };
    import_selected_with_options(doc, buffers, root, &opts, used_material)
}

/// FNV-1a 64-bit content hash over `(width, height, raw RGBA bytes)`.
#[inline]
fn image_content_hash(img: &RgbaImage) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in img
        .width()
        .to_le_bytes()
        .into_iter()
        .chain(img.height().to_le_bytes())
    {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let raw = img.as_raw();
    let (chunks, tail) = raw.as_chunks::<8>();
    for chunk in chunks {
        h ^= u64::from_le_bytes(*chunk);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for &b in tail {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Detect whether every pixel in `img` equals pixel 0 within +/-1 LSB.
#[inline]
fn constant_pixel(img: &RgbaImage) -> Option<[u8; 4]> {
    let raw = img.as_raw();
    if raw.len() < 4 {
        return None;
    }
    let first = [raw[0], raw[1], raw[2], raw[3]];
    for px in raw.as_chunks::<4>().0 {
        if px[0].abs_diff(first[0]) > 1
            || px[1].abs_diff(first[1]) > 1
            || px[2].abs_diff(first[2]) > 1
            || px[3].abs_diff(first[3]) > 1
        {
            return None;
        }
    }
    Some(first)
}

fn decode_image(
    doc: &Document,
    buffers: &[Cow<'_, [u8]>],
    root: Option<&Path>,
    index: usize,
) -> Result<RgbaImage> {
    let image = doc
        .images()
        .nth(index)
        .ok_or_else(|| anyhow::anyhow!("missing image {index}"))?;
    let data = match image.source() {
        gltf::image::Source::Uri { uri, .. } => Cow::Owned(resource(uri, root)?),
        gltf::image::Source::View { view, .. } => {
            Cow::Borrowed(&buffers[view.buffer().index()][view.offset()..][..view.length()])
        }
    };
    Ok(image::load_from_memory(&data)?.into_rgba8())
}

/// Mean roughness and metalness of a metallic-roughness image, the value its
/// smallest mip would have.
pub fn mean_roughness_metallic(img: &RgbaImage) -> [f32; 2] {
    let pixels = img.as_raw().as_chunks::<4>().0;
    let sums = pixels.iter().fold([0u64; 2], |[g, b], px| {
        [g + u64::from(px[1]), b + u64::from(px[2])]
    });
    sums.map(|sum| (sum as f64 / (pixels.len().max(1) as f64 * 255.)) as f32)
}

/// Take the maps a material had to give up out of its factors, which are meant to
/// be multiplied by them, and say so.
pub fn drop_maps(
    m: &gltf::Material<'_>,
    maps: &MaterialMaps,
    surface: &mut Surface,
    mut roughness_metallic: impl FnMut(usize) -> Result<[f32; 2]>,
) -> Result<Option<Warning>> {
    let mut names = Vec::with_capacity(maps.dropped.len());
    for kind in MapKind::ALL {
        let Some(image) = maps.dropped[kind as usize] else {
            continue;
        };
        names.push(kind.name());
        match kind {
            // The first map in the order, so it always stays.
            MapKind::BaseColor => {}
            MapKind::Emissive => surface.emissive = [0.; 3],
            MapKind::MetallicRoughness => {
                let [roughness, metallic] = roughness_metallic(image)?;
                surface.roughness *= roughness;
                surface.metallic *= metallic;
            }
            MapKind::Normal => surface.normal_scale = 1.,
            MapKind::Occlusion => surface.occlusion_strength = 1.,
        }
    }
    Ok((!names.is_empty()).then(|| {
        Warning::new(
            WarningKind::Material,
            place(m),
            format!(
                "left out for another UV set or transform than its other maps: {}",
                names.join(", ")
            ),
        )
    }))
}

/// Where a warning about a material points.
pub fn place(m: &gltf::Material<'_>) -> String {
    let index = m.index().unwrap_or_default();
    match m.name() {
        Some(name) => format!("material {index} {name:?}"),
        None => format!("material {index}"),
    }
}

/// Name the maps that do not go on beyond their edges the way their own sampler says.
pub fn rewrapped_maps(m: &gltf::Material<'_>, maps: &MaterialMaps) -> Option<Warning> {
    let names: Vec<_> = MapKind::ALL
        .into_iter()
        .filter(|&kind| maps.rewrapped[kind as usize])
        .map(MapKind::name)
        .collect();
    (!names.is_empty()).then(|| {
        let [u, v] = maps.wrap;
        Warning::new(
            WarningKind::Material,
            place(m),
            format!(
                "wrap like the first map ({u:?}, {v:?}), not like their own samplers: {}",
                names.join(", ")
            ),
        )
    })
}

/// Name the maps that ask for hard texels: the bake keeps no filter, and materials are
/// drawn with linear ones unless the application sets another sampler for all of them.
pub fn smoothed_maps(m: &gltf::Material<'_>, maps: &MaterialMaps) -> Option<Warning> {
    let names: Vec<_> = MapKind::ALL
        .into_iter()
        .filter(|&kind| maps.nearest[kind as usize])
        .map(MapKind::name)
        .collect();
    (!names.is_empty()).then(|| {
        Warning::new(
            WarningKind::Material,
            place(m),
            format!(
                "the NEAREST magFilter of its samplers is not kept, set it on the material table: {}",
                names.join(", ")
            ),
        )
    })
}

pub fn import_selected_with_options(
    doc: &Document,
    buffers: &[Cow<'_, [u8]>],
    root: Option<&Path>,
    opts: &BakeOptions,
    used_material: &[bool],
) -> Result<Bake> {
    let profile = opts.profile;
    let mut bake = Bake {
        profile,
        ..Bake::default()
    };
    let mut keys: [Vec<Sources>; 4] = Default::default();
    let layer = |list: &mut Vec<Sources>, key: Sources| {
        if key == Sources(None, None) {
            return 0;
        }
        list.iter().position(|&x| x == key).unwrap_or_else(|| {
            list.push(key);
            list.len() - 1
        }) as u32
            + 1
    };
    let mut means: HashMap<usize, [f32; 2]> = HashMap::new();
    for m in doc
        .materials()
        .filter(|m| m.index().is_none_or(|i| used_material[i]))
    {
        let pbr = m.pbr_metallic_roughness();
        let normal = m.normal_texture();
        let ao = m.occlusion_texture();
        let sources = MaterialMaps::new(&m)?;
        let kept = |kind: MapKind| sources.kept[kind as usize];
        let maps = [
            layer(&mut keys[0], Sources(kept(MapKind::BaseColor), None)),
            layer(&mut keys[1], Sources(kept(MapKind::Normal), None)),
            layer(
                &mut keys[2],
                Sources(kept(MapKind::Occlusion), kept(MapKind::MetallicRoughness)),
            ),
            layer(&mut keys[3], Sources(kept(MapKind::Emissive), None)),
        ];
        let mut surface = Surface {
            base: pbr.base_color_factor(),
            metallic: pbr.metallic_factor(),
            roughness: pbr.roughness_factor(),
            emissive: m
                .emissive_factor()
                .map(|c| c * m.emissive_strength().unwrap_or(1.)),
            double_sided: u16::from(m.double_sided()),
            wrap: sources.wrap.map(Wrap::code),
            normal_scale: normal.map_or(1., |t| t.scale()),
            occlusion_strength: ao.map_or(1., |t| t.strength()),
            alpha: match m.alpha_mode() {
                AlphaMode::Opaque => 0,
                AlphaMode::Mask => 1,
                AlphaMode::Blend => 2,
            },
            cutoff: m.alpha_cutoff().unwrap_or(0.5),
            maps,
        };
        let warning = drop_maps(&m, &sources, &mut surface, |image| {
            if let Some(mean) = means.get(&image) {
                return Ok(*mean);
            }
            let mean = mean_roughness_metallic(&decode_image(doc, buffers, root, image)?);
            means.insert(image, mean);
            Ok(mean)
        })?;
        bake.warnings.extend(warning);
        bake.warnings.extend(rewrapped_maps(&m, &sources));
        bake.warnings.extend(smoothed_maps(&m, &sources));
        bake.materials.push(surface);
        bake.material_names.push(m.name().map_or_else(
            || format!("material_{}", bake.materials.len()),
            str::to_owned,
        ));
    }

    // Track per-material original normal layer index (1-based) so Slot::Orm can pair
    // each ORM layer with its material's unnormalized NormalVariancePyramid for Toksvig folding.
    let orig_normal_maps: Vec<u32> = bake.materials.iter().map(|m| m.maps[1]).collect();
    let mut normal_variances: Vec<Option<maps::NormalVariancePyramid>> = Vec::new();
    let mut normal_layer_map: Vec<u32> = Vec::new();

    // Process Normal BEFORE Orm so Toksvig normal variance pyramids feed directly into Orm mips,
    // and stream/drop decoded images per-slot to keep peak RSS minimal on 4K scenes.
    let slot_order = [Slot::Base, Slot::Normal, Slot::Orm, Slot::Emissive];
    let effort = opts.effort.to_compressor();
    for slot in slot_order {
        let s_idx = slot as usize;
        let sources = &keys[s_idx];
        if sources.is_empty() {
            continue;
        }
        let max_dim = opts.effective_max_size(slot);
        let capture_var =
            slot == Slot::Normal && opts.toksvig_strength > 0.0 && !keys[2].is_empty();
        let alpha = maps::layer_alpha(slot, &bake.materials, sources.len());
        // Mips average roughness as energy where normal variance is folded in.
        // The size cap in front of them has to do the same.
        let energy = |img_idx| {
            opts.toksvig_strength > 0.0
                && bake.materials.iter().zip(&orig_normal_maps).any(|(m, &n)| {
                    n != 0
                        && (m.maps[2] as usize)
                            .checked_sub(1)
                            .is_some_and(|i| keys[2][i].1 == Some(img_idx))
                })
        };
        // Base, normal and emissive source IDs are already unique. Only
        // ORM pairs can reuse an image. Release it at its last use instead
        // of retaining a second copy of every decoded layer.
        let fetch = |img_idx, alpha| -> Result<maps::MapLayer> {
            let img = decode_image(doc, buffers, root, img_idx)?;
            let kind = maps::map_kind(slot, alpha, slot == Slot::Orm && energy(img_idx));
            let mut layer = maps::cap_layer(&img, max_dim, kind).unwrap_or_else(|| img.into());
            if !capture_var {
                layer.normal_length = Vec::new();
            }
            Ok(layer)
        };
        let mut remaining = HashMap::with_capacity(sources.len());
        if slot == Slot::Orm {
            for &Sources(a, b) in sources {
                for id in a.into_iter().chain(b) {
                    *remaining.entry(id).or_insert(0usize) += 1;
                }
            }
        }
        let mut decoded = HashMap::with_capacity(remaining.len());
        let mut raw_layers = Vec::with_capacity(sources.len());
        for (&Sources(first, second), alpha) in sources.iter().zip(alpha) {
            let layer = match (slot, first, second) {
                (Slot::Orm, ao, mr) => {
                    for id in ao.into_iter().chain(mr) {
                        if let std::collections::hash_map::Entry::Vacant(entry) = decoded.entry(id)
                        {
                            entry.insert(fetch(id, alpha)?.image);
                        }
                    }
                    let img = if opts.preserve_orm_height {
                        orm_with_height(
                            ao.and_then(|i| decoded.get(&i)),
                            mr.and_then(|i| decoded.get(&i)),
                            None,
                            true,
                        )
                    } else {
                        orm(
                            ao.and_then(|i| decoded.get(&i)),
                            mr.and_then(|i| decoded.get(&i)),
                        )
                    };
                    for id in ao.into_iter().chain(mr) {
                        if let Some(count) = remaining.get_mut(&id) {
                            *count -= 1;
                            if *count == 0 {
                                decoded.remove(&id);
                            }
                        }
                    }
                    img.into()
                }
                // Vela reconstructs +dP/dv; glTF's tangent +Y is -dP/dv with upper-left origin.
                (Slot::Normal, Some(i), _) => {
                    let mut normal = fetch(i, alpha)?;
                    flip_green(normal.image.as_mut());
                    normal
                }
                (_, Some(i), _) => fetch(i, alpha)?,
                _ => anyhow::bail!("missing image"),
            };
            raw_layers.push(layer);
        }

        // Content-hash deduplication + optional constant-map folding.
        let mut unique_layers: Vec<maps::MapLayer> = Vec::with_capacity(raw_layers.len());
        let mut hash_to_idx: HashMap<u64, Vec<usize>> = HashMap::new();
        // 1-based remap from old layer index -> new 1-based index (0 = folded away).
        let mut dedup_remap = vec![0u32; raw_layers.len() + 1];
        let mut folded_const: Vec<Option<[u8; 4]>> = vec![None; raw_layers.len() + 1];

        for (old_i, layer) in raw_layers.into_iter().enumerate() {
            if opts.fold_constant_maps
                && let Some(c) = constant_pixel(&layer.image)
            {
                let foldable = match slot {
                    // Fold flat normals (~128,128,255) away completely, unless
                    // the size cap flattened them: roughness still needs the bumps.
                    Slot::Normal => {
                        !layer.lost_bumps()
                            && c[0].abs_diff(128) <= 2
                            && c[1].abs_diff(128) <= 2
                            && c[2] >= 250
                    }
                    // Fold constant base/ORM/emissive maps into Surface scalar factors.
                    Slot::Base | Slot::Emissive => true,
                    // Strength is ignored without a sampled AO map. A constant
                    // roughness can still vary across Toksvig-corrected mips.
                    Slot::Orm => {
                        c[0] == 255
                            && (!opts.preserve_orm_height || c[3] == 255)
                            && normal_variances.is_empty()
                    }
                    Slot::Environment => false,
                };
                if foldable {
                    folded_const[old_i + 1] = Some(c);
                    dedup_remap[old_i + 1] = 0;
                    continue;
                }
            }
            let h = image_content_hash(&layer.image);
            let existing = hash_to_idx
                .get(&h)
                .and_then(|cand| cand.iter().copied().find(|&j| unique_layers[j] == layer));
            if let Some(j) = existing {
                dedup_remap[old_i + 1] = (j + 1) as u32;
            } else {
                let new_j = unique_layers.len();
                unique_layers.push(layer);
                hash_to_idx.entry(h).or_default().push(new_j);
                dedup_remap[old_i + 1] = (new_j + 1) as u32;
            }
        }

        // Apply dedup & constant folding to materials.
        for mat in &mut bake.materials {
            let old = mat.maps[s_idx] as usize;
            if old == 0 {
                continue;
            }
            if let Some(c) = folded_const[old] {
                match slot {
                    Slot::Base => {
                        let [r, g, b, a] = c.map(|v| f32::from(v) / 255.0);
                        mat.base[0] *= maps::linear(r);
                        mat.base[1] *= maps::linear(g);
                        mat.base[2] *= maps::linear(b);
                        mat.base[3] *= a;
                    }
                    Slot::Orm => {
                        let [_, rough, metal, _] = c.map(|v| f32::from(v) / 255.0);
                        mat.roughness *= rough;
                        mat.metallic *= metal;
                    }
                    Slot::Emissive => {
                        let [r, g, b, _] = c.map(|v| f32::from(v) / 255.0);
                        mat.emissive[0] *= maps::linear(r);
                        mat.emissive[1] *= maps::linear(g);
                        mat.emissive[2] *= maps::linear(b);
                    }
                    Slot::Normal | Slot::Environment => {}
                }
                mat.maps[s_idx] = 0;
            } else {
                mat.maps[s_idx] = dedup_remap[old];
            }
        }
        if slot == Slot::Normal {
            normal_layer_map = dedup_remap;
        }
        if unique_layers.is_empty() {
            continue;
        }

        // Pair each unique ORM layer with its unique NormalVariancePyramid when uniquely linked.
        let orm_toksvig: Option<Vec<Option<&maps::NormalVariancePyramid>>> =
            if slot == Slot::Orm && opts.toksvig_strength > 0.0 && !normal_variances.is_empty() {
                let mut paired: Vec<Option<usize>> = vec![None; unique_layers.len()];
                let mut conflict = vec![false; unique_layers.len()];
                for (mat_i, mat) in bake.materials.iter().enumerate() {
                    let orm_id = mat.maps[2] as usize;
                    let orig_n = orig_normal_maps[mat_i] as usize;
                    if orm_id == 0 {
                        continue;
                    }
                    let n_dedup = normal_layer_map.get(orig_n).copied().unwrap_or(0) as usize;
                    let o_idx = orm_id - 1;
                    if n_dedup == 0 {
                        // One material lacks a normal map. Its shared ORM must
                        // not inherit variance from another material.
                        conflict[o_idx] = true;
                        paired[o_idx] = None;
                        continue;
                    }
                    let n_idx = n_dedup - 1;
                    if let Some(prev) = paired[o_idx] {
                        if prev != n_idx {
                            conflict[o_idx] = true;
                            paired[o_idx] = None;
                        }
                    } else if !conflict[o_idx] {
                        paired[o_idx] = Some(n_idx);
                    }
                }
                Some(
                    paired
                        .into_iter()
                        .map(|ni| ni.and_then(|i| normal_variances.get(i).and_then(Option::as_ref)))
                        .collect(),
                )
            } else {
                None
            };

        let layers: Vec<_> = unique_layers
            .iter()
            .zip(maps::layer_alpha(
                slot,
                &bake.materials,
                unique_layers.len(),
            ))
            .map(|(layer, alpha)| layer.source(alpha))
            .collect();
        let mut captured = capture_var.then(|| Vec::with_capacity(unique_layers.len()));
        #[cfg(feature = "texture-buckets")]
        maps::bucket_sources(
            &mut bake,
            slot,
            &layers,
            (effort, opts.compress_bc1, usize::from(opts.max_buckets)),
            maps::ToksvigArgs {
                input: orm_toksvig.as_deref(),
                strength: opts.toksvig_strength,
                output: captured.as_mut(),
            },
        )?;
        #[cfg(not(feature = "texture-buckets"))]
        {
            bake.textures[s_idx] = Some(maps::compress_sources(
                slot,
                &layers,
                &maps::CompressOptions {
                    profile,
                    effort,
                    masks: &[],
                    toksvig_in: orm_toksvig.as_deref(),
                    toksvig_strength: opts.toksvig_strength,
                    compress_bc1: opts.compress_bc1,
                },
                captured.as_mut(),
            )?);
        }
        if let Some(output) = captured {
            normal_variances = output;
        }
    }
    for header in bake.textures.iter().flatten().map(|t| t.header) {
        if header.layers > crate::PORTABLE_LAYERS {
            bake.warnings.push(Warning::new(
                WarningKind::Material,
                format!("texture array {}", header.binding()),
                format!(
                    "{} maps, but a device may take only {} in one array and then shows none of them",
                    header.layers,
                    crate::PORTABLE_LAYERS
                ),
            ));
        }
    }
    Ok(bake)
}

pub fn orm(ao: Option<&RgbaImage>, mr: Option<&RgbaImage>) -> RgbaImage {
    orm_with_height(ao, mr, None, false)
}

/// Pack `[Occlusion, Roughness, Metallic, Height]` into `Slot::Orm`.
/// When `height` is `Some`, its red channel fills alpha; otherwise when `preserve_mr_alpha`
/// is `true`, `mr`'s alpha channel is preserved; otherwise alpha is `255`.
pub fn orm_with_height(
    ao: Option<&RgbaImage>,
    mr: Option<&RgbaImage>,
    height: Option<&RgbaImage>,
    preserve_mr_alpha: bool,
) -> RgbaImage {
    let (w, h) = ao
        .into_iter()
        .chain(mr)
        .chain(height)
        .fold((1, 1), |(w, h), p| (w.max(p.width()), h.max(p.height())));
    let fit = |img: &RgbaImage| {
        (img.dimensions() != (w, h)).then(|| resize(img, w, h, FilterType::Triangle))
    };
    let (a, b, c) = (ao.and_then(fit), mr.and_then(fit), height.and_then(fit));
    let a_raw = a.as_ref().or(ao).map(|p| p.as_raw().as_slice());
    let b_raw = b.as_ref().or(mr).map(|p| p.as_raw().as_slice());
    let c_raw = c.as_ref().or(height).map(|p| p.as_raw().as_slice());
    let pixels = (w as usize) * (h as usize);
    let mut out = vec![255u8; pixels * 4];
    for i in 0..pixels {
        let o = i * 4;
        if let Some(ar) = a_raw {
            out[o] = ar[o];
        }
        if let Some(br) = b_raw {
            out[o + 1] = br[o + 1];
            out[o + 2] = br[o + 2];
            if c_raw.is_none() && preserve_mr_alpha {
                out[o + 3] = br[o + 3];
            }
        }
        if let Some(cr) = c_raw {
            out[o + 3] = cr[o];
        }
    }
    RgbaImage::from_raw(w, h, out).unwrap_or_else(|| RgbaImage::new(w, h))
}
