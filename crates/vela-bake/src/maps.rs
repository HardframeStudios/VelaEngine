use crate::TextureData;
pub use crate::map_filter::*;
use anyhow::{Context, Result, ensure};
use image::{
    Rgba32FImage, RgbaImage,
    imageops::{FilterType, resize},
};
use std::borrow::Borrow;
use texture_compressor::{Effort, Format, ImageView, Settings, encode_into};
use vela::{
    asset::{ImageHeader, Slot},
    glam::Vec4,
};
use vela_texture::{AlphaMode, Wrap, mips};

/// Per-bucket diagnostic record emitted into `--report`.
#[derive(Clone, Debug)]
pub struct BucketReport {
    pub slot: &'static str,
    pub bucket: u32,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub mips: u32,
    pub bytes: usize,
    pub upscale_waste_bytes: usize,
}

/// Encode strips of whole block rows independently, using the existing Vela worker
/// pool instead of linking a second scheduler into the offline baker. `encode` is
/// given the texels of a strip, how many rows they are, and where its blocks go.
pub fn encode_strips(
    rgba: &[u8],
    [w, h]: [u32; 2],
    out: &mut [u8],
    encode: impl Fn(&[u8], u32, &mut [u8]) -> Result<()> + Sync,
) -> Result<()> {
    use std::sync::Mutex;
    use vela::workers::{cpu_count, parallel_map};
    let row = w as usize * 4;
    let workers = cpu_count();
    if workers < 2 || rgba.len() < 256 * 256 * 4 || h <= 4 {
        return encode(rgba, h, out);
    }
    ensure!(w > 0 && rgba.len() == row * h as usize, "invalid source");
    let blocks = (h as usize).div_ceil(4);
    ensure!(out.len().is_multiple_of(blocks), "invalid output");
    let grain = blocks.div_ceil(workers * 2);
    let parts: Vec<_> = out
        .chunks_mut(grain * (out.len() / blocks))
        .map(Mutex::new)
        .collect();
    parallel_map(parts.len(), workers, |i| {
        let y = i * grain * 4;
        let rows = (h as usize - y).min(grain * 4);
        let mut dest = parts[i]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        encode(&rgba[y * row..(y + rows) * row], rows as u32, &mut dest)
    })
    .into_iter()
    .collect()
}

/// Encode an RGBA8 image in the BC format of `settings`, in strips.
pub fn encode_bc(rgba: &[u8], w: u32, h: u32, settings: &Settings, out: &mut [u8]) -> Result<()> {
    encode_strips(rgba, [w, h], out, |rgba, rows, out| {
        let image = ImageView::rgba8(rgba, w, rows, w as usize * 4)?;
        Ok(encode_into(image, settings, out)?)
    })
}

/// 2-pass separable SIMD periodic triangle filter (`[1,3,3,1]/8`) for halving mips.
/// Eliminates 4x redundant horizontal taps while producing identical weights.
pub fn repeat_half(src: &Rgba32FImage) -> Rgba32FImage {
    wrapped_half(src, [Wrap::Repeat; 2])
}

/// [`repeat_half`] for a map that goes on beyond its edges as `wrap` says, along U and V.
pub fn wrapped_half(src: &Rgba32FImage, wrap: [Wrap; 2]) -> Rgba32FImage {
    let (w, h) = src.dimensions();
    let dw = (w / 2).max(1);
    let dh = (h / 2).max(1);
    if (w > 1 && w % 2 != 0) || (h > 1 && h % 2 != 0) {
        return resize(src, dw, dh, FilterType::Triangle);
    }
    let raw = src.as_raw();
    let w_us = w as usize;
    let h_us = h as usize;
    let dw_us = dw as usize;
    let dh_us = dh as usize;
    // Texels before the first and after the last. Next to its edge a mirrored map
    // goes on with the edge texel, as a clamped one does.
    let [(left, right), (top, bottom)] = [(wrap[0], w_us), (wrap[1], h_us)].map(|(wrap, n)| {
        if wrap == Wrap::Repeat {
            (n - 1, 0)
        } else {
            (0, n - 1)
        }
    });

    // Pass 1: horizontal [1, 3, 3, 1]/8 reduction (w x h -> dw x h)
    let mut horiz = vec![Vec4::ZERO; dw_us * h_us];
    if w_us == 1 {
        for (y, dst) in horiz.iter_mut().enumerate().take(h_us) {
            let o = y * 4;
            *dst = Vec4::from_slice(&raw[o..o + 4]);
        }
    } else {
        for y in 0..h_us {
            let row = &raw[y * w_us * 4..(y + 1) * w_us * 4];
            let dst = &mut horiz[y * dw_us..(y + 1) * dw_us];
            for (x, out) in dst.iter_mut().enumerate() {
                let x0 = x * 2;
                let xm = if x0 == 0 { left } else { x0 - 1 } * 4;
                let xa = x0 * 4;
                let xb = (x0 + 1) * 4;
                let xp = if x0 + 2 == w_us { right } else { x0 + 2 } * 4;
                let a = Vec4::from_slice(&row[xm..xm + 4]);
                let b = Vec4::from_slice(&row[xa..xa + 4]);
                let c = Vec4::from_slice(&row[xb..xb + 4]);
                let d = Vec4::from_slice(&row[xp..xp + 4]);
                *out = ((a + d) + (b + c) * 3.0) * 0.125;
            }
        }
    }

    // Pass 2: vertical [1, 3, 3, 1]/8 reduction (dw x h -> dw x dh)
    let mut out_raw = vec![0.0f32; dw_us * dh_us * 4];
    if h_us == 1 {
        for x in 0..dw_us {
            out_raw[x * 4..x * 4 + 4].copy_from_slice(&horiz[x].to_array());
        }
    } else {
        for y in 0..dh_us {
            let y0 = y * 2;
            let ym = if y0 == 0 { top } else { y0 - 1 } * dw_us;
            let ya = y0 * dw_us;
            let yb = (y0 + 1) * dw_us;
            let yp = if y0 + 2 == h_us { bottom } else { y0 + 2 } * dw_us;
            let dst = &mut out_raw[y * dw_us * 4..(y + 1) * dw_us * 4];
            for x in 0..dw_us {
                let v = ((horiz[ym + x] + horiz[yp + x]) + (horiz[ya + x] + horiz[yb + x]) * 3.0)
                    * 0.125;
                dst[x * 4..x * 4 + 4].copy_from_slice(&v.to_array());
            }
        }
    }
    Rgba32FImage::from_raw(dw, dh, out_raw)
        .unwrap_or_else(|| resize(src, dw, dh, FilterType::Triangle))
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
/// Options controlling offline BC/mobile compression, effort, and Toksvig normal-length roughness folding.
pub struct CompressOptions<'a> {
    pub profile: vela::asset::Profile,
    pub effort: Effort,
    /// Alpha-test cutoff per layer, read by [`compress_layers_with_options`]. A
    /// layer without one is straight-alpha colour. [`compress_sources`] takes
    /// the mode of each layer from its [`LayerSource`] instead.
    pub masks: &'a [Option<f32>],
    pub toksvig_in: Option<&'a [Option<&'a NormalVariancePyramid>]>,
    pub toksvig_strength: f32,
    pub compress_bc1: bool,
}

#[cfg(feature = "texture-buckets")]
pub struct ToksvigArgs<'a> {
    pub input: Option<&'a [Option<&'a NormalVariancePyramid>]>,
    pub strength: f32,
    pub output: Option<&'a mut Vec<Option<NormalVariancePyramid>>>,
}

/// Scalar check whether every pixel in an RGBA8 image has alpha >= 254 (BC1 opaque eligible).
pub fn is_layer_opaque_scalar(img: &RgbaImage) -> bool {
    img.as_raw()
        .as_chunks::<4>()
        .0
        .iter()
        .all(|px| px[3] >= 254)
}

/// SIMD-accelerated check whether every pixel in an RGBA8 image has alpha >= 254.
/// Checks 16 pixels (64 bytes) per iteration via NEON `vld4q_u8`+`vminvq_u8`, or 4 pixels via SSE2.
pub fn is_layer_opaque_simd(img: &RgbaImage) -> bool {
    let raw = img.as_raw();
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        let mut i = 0usize;
        let n = raw.len();
        // SAFETY: `i + 64 <= n`, so `raw[i..i+64]` (16 RGBA8 pixels) is valid and readable.
        unsafe {
            let ptr = raw.as_ptr();
            while i + 64 <= n {
                let px = vld4q_u8(ptr.add(i));
                if vminvq_u8(px.3) < 254 {
                    return false;
                }
                i += 64;
            }
        }
        raw[i..].as_chunks::<4>().0.iter().all(|px| px[3] >= 254)
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        use core::arch::x86_64::*;
        let mut i = 0usize;
        let n = raw.len();
        // SAFETY: SSE2 is guaranteed on x86_64; `i + 16 <= n` bounds-checks 4 RGBA8 pixels.
        unsafe {
            let ptr = raw.as_ptr();
            let alpha_mask = _mm_set1_epi32(0xFF00_0000u32 as i32);
            let min_alpha = _mm_set1_epi32(0xFE00_0000u32 as i32);
            while i + 16 <= n {
                let v = _mm_loadu_si128(ptr.add(i).cast::<__m128i>());
                let a = _mm_and_si128(v, alpha_mask);
                // Unsigned >= 0xFE on byte 3 is equivalent to `(a & 0xFE00_0000) == 0xFE00_0000`.
                let ok = _mm_cmpeq_epi32(_mm_and_si128(a, min_alpha), min_alpha);
                if _mm_movemask_epi8(ok) != 0xFFFF {
                    return false;
                }
                i += 16;
            }
        }
        raw[i..].as_chunks::<4>().0.iter().all(|px| px[3] >= 254)
    }
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2")
    )))]
    is_layer_opaque_scalar(img)
}

#[cfg(feature = "texture-buckets")]
pub fn dp_partition_subset(
    indices: &[usize],
    dims: &[[u32; 2]],
    opaque: &[bool],
    max_k: usize,
    bc1_weighted: bool,
) -> Vec<(u128, Vec<Vec<usize>>)> {
    let count = indices.len();
    let cap_k = max_k.min(count);
    let mut best_by_k: Vec<(u128, Vec<Vec<usize>>)> = vec![(u128::MAX, Vec::new()); cap_k + 1];
    if count == 0 || cap_k == 0 {
        return best_by_k;
    }
    let mut order = indices.to_vec();
    for mode in 0..3 {
        order.sort_by_key(|&i| {
            let [w, h] = dims[i];
            let area = u64::from(w) * u64::from(h);
            match mode {
                0 => (w.max(h), area, w, i),
                1 => (w, area, h, i),
                _ => (h, area, w, i),
            }
        });
        let mut dp = vec![vec![u128::MAX; count + 1]; cap_k + 1];
        let mut prev = vec![vec![0usize; count + 1]; cap_k + 1];
        dp[0][0] = 0;
        for k in 1..=cap_k {
            for end in k..=count {
                let mut acc = [0u32; 2];
                let mut all_opaque = true;
                for start in (k - 1..end).rev() {
                    let idx = order[start];
                    acc = [acc[0].max(dims[idx][0]), acc[1].max(dims[idx][1])];
                    all_opaque &= opaque[idx];
                    let base = dp[k - 1][start];
                    if base == u128::MAX {
                        continue;
                    }
                    let bpb: u128 = if bc1_weighted && all_opaque { 8 } else { 16 };
                    let seg = u128::from(acc[0]) * u128::from(acc[1]) * (end - start) as u128 * bpb;
                    let total = base.saturating_add(seg);
                    if total < dp[k][end] {
                        dp[k][end] = total;
                        prev[k][end] = start;
                    }
                }
            }
            if dp[k][count] < best_by_k[k].0 {
                let mut cuts = vec![0usize; k + 1];
                let mut cur = count;
                cuts[k] = cur;
                for t in (1..=k).rev() {
                    cur = prev[t][cur];
                    cuts[t - 1] = cur;
                }
                let groups = cuts
                    .windows(2)
                    .map(|win| order[win[0]..win[1]].to_vec())
                    .collect();
                best_by_k[k] = (dp[k][count], groups);
            }
        }
    }
    best_by_k
}

#[cfg(feature = "texture-buckets")]
pub fn bucket(bake: &mut crate::Bake, slot: Slot, layers: &[impl Borrow<RgbaImage>]) -> Result<()> {
    bucket_with_options(
        bake,
        slot,
        layers,
        (Effort::Fast, false, 2),
        ToksvigArgs {
            input: None,
            strength: 0.0,
            output: None,
        },
    )
}

#[cfg(feature = "texture-buckets")]
pub fn bucket_with_options(
    bake: &mut crate::Bake,
    slot: Slot,
    layers: &[impl Borrow<RgbaImage>],
    (effort, compress_bc1, max_buckets): (Effort, bool, usize),
    toksvig: ToksvigArgs<'_>,
) -> Result<()> {
    let alpha = layer_alpha(slot, &bake.materials, layers.len());
    let sources: Vec<_> = layers
        .iter()
        .zip(alpha)
        .map(|(image, alpha)| LayerSource {
            image: image.borrow(),
            alpha,
            normal_length: &[],
        })
        .collect();
    let settings = (effort, compress_bc1, max_buckets);
    bucket_sources(bake, slot, &sources, settings, toksvig)
}

/// [`bucket_with_options`] for layers that state their alpha mode and carry what
/// the size cap removed.
#[cfg(feature = "texture-buckets")]
pub fn bucket_sources(
    bake: &mut crate::Bake,
    slot: Slot,
    layers: &[LayerSource<'_>],
    (effort, compress_bc1, max_buckets): (Effort, bool, usize),
    toksvig: ToksvigArgs<'_>,
) -> Result<()> {
    use vela::asset::BUCKET_FLAGS;
    let ToksvigArgs {
        input: toksvig_in,
        strength: toksvig_strength,
        output: mut variance_out,
    } = toksvig;
    ensure!(
        slot != Slot::Environment && !layers.is_empty(),
        "invalid material bucket"
    );
    let count = layers.len();
    let max_k = max_buckets
        .clamp(
            1,
            if cfg!(feature = "texture-buckets-4") {
                4
            } else {
                2
            },
        )
        .min(count);
    let index = slot as usize;
    let dims: Vec<[u32; 2]> = (0..count)
        .map(|i| {
            let (w, h) = layers[i].image.dimensions();
            [w.div_ceil(4), h.div_ceil(4)]
        })
        .collect();
    let bc1_slot = cfg!(feature = "profile-bc")
        && compress_bc1
        && bake.profile == vela::asset::Profile::Bc
        && matches!(slot, Slot::Base | Slot::Emissive);
    let opaque: Vec<bool> = (0..count)
        .map(|i| {
            bc1_slot
                && !matches!(layers[i].alpha, AlphaMode::Mask(_))
                && is_layer_opaque_simd(layers[i].image)
        })
        .collect();

    let all_indices: Vec<usize> = (0..count).collect();
    let mixed = dp_partition_subset(&all_indices, &dims, &opaque, max_k, bc1_slot);
    let mut best_cost = u128::MAX;
    let mut best_groups: Vec<Vec<usize>> = Vec::new();
    for (cost, groups) in mixed.into_iter().skip(1) {
        if cost < best_cost && !groups.is_empty() {
            best_cost = cost;
            best_groups = groups;
        }
    }

    // When `--compress-bc1` is enabled and both opaque and alpha-using layers exist, evaluate
    // splitting opaque (8 B/block BC1) and alpha (16 B/block BC7) into disjoint bucket slots.
    if bc1_slot && max_k >= 2 {
        let opaque_idx: Vec<usize> = (0..count).filter(|&i| opaque[i]).collect();
        let alpha_idx: Vec<usize> = (0..count).filter(|&i| !opaque[i]).collect();
        if !opaque_idx.is_empty() && !alpha_idx.is_empty() {
            let op_dp = dp_partition_subset(&opaque_idx, &dims, &opaque, max_k - 1, true);
            let al_dp = dp_partition_subset(&alpha_idx, &dims, &opaque, max_k - 1, false);
            for (k_op, (c_op, g_op)) in op_dp.iter().enumerate().skip(1) {
                let c_op = *c_op;
                if c_op == u128::MAX || g_op.is_empty() {
                    continue;
                }
                let rem = max_k - k_op;
                for (c_al, g_al) in al_dp.iter().take(al_dp.len().min(rem + 1)).skip(1) {
                    let c_al = *c_al;
                    if c_al == u128::MAX || g_al.is_empty() {
                        continue;
                    }
                    let total = c_op.saturating_add(c_al);
                    if total < best_cost {
                        best_cost = total;
                        let mut combined = Vec::with_capacity(g_op.len() + g_al.len());
                        combined.extend(g_op.iter().cloned());
                        combined.extend(g_al.iter().cloned());
                        best_groups = combined;
                    }
                }
            }
        }
    }

    // Map each unique layer index to the material names referencing it for `--report` diagnostics.
    let layer_labels = |layer_idx: usize| -> String {
        let target = (layer_idx + 1) as u32;
        let mut names = Vec::new();
        for (mi, m) in bake.materials.iter().enumerate() {
            if m.maps[index] == target {
                if let Some(name) = bake.material_names.get(mi) {
                    names.push(name.as_str());
                } else {
                    names.push("material");
                }
            }
        }
        if names.is_empty() {
            format!("layer_{layer_idx}")
        } else {
            names.join(",")
        }
    };

    let wraps = layer_wraps(slot, &bake.materials, count);
    let mut remap = vec![0; count + 1];
    if let Some(out) = variance_out.as_deref_mut() {
        out.resize_with(count, || None);
    }
    for (tier, group) in best_groups.iter().enumerate() {
        if group.is_empty() {
            continue;
        }
        let mut refs = Vec::with_capacity(group.len());
        let mut group_toksvig: Vec<Option<&NormalVariancePyramid>> =
            Vec::with_capacity(group.len());
        for &i in group {
            refs.push(layers[i]);
            group_toksvig.push(toksvig_in.and_then(|t| t.get(i)).copied().flatten());
            remap[i + 1] = refs.len() as u32 | BUCKET_FLAGS[tier];
        }
        let group_wraps: Vec<_> = group.iter().map(|&i| wraps[i]).collect();
        let mut group_var = variance_out
            .as_ref()
            .map(|_| Vec::with_capacity(group.len()));
        let mut data = compress_wrapped(
            slot,
            &refs,
            &group_wraps,
            &CompressOptions {
                profile: bake.profile,
                effort,
                masks: &[],
                toksvig_in: Some(&group_toksvig),
                toksvig_strength,
                compress_bc1,
            },
            group_var.as_mut(),
        )?;
        if let (Some(dst), Some(src)) = (variance_out.as_deref_mut(), group_var) {
            for (idx, var) in group.iter().copied().zip(src) {
                dst[idx] = var;
            }
        }
        if bc1_slot && data.header.codec() != Some(vela::asset::ImageCodec::Bc1) {
            data.bc1_blocked_by = group
                .iter()
                .copied()
                .filter(|&i| !opaque[i])
                .map(&layer_labels)
                .collect();
        }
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
/// light and preserve unnormalized normal lengths across mips for Toksvig folding.
/// Without a material to ask, the alpha of a base map is taken for coverage.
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

pub fn compress_layers(
    slot: Slot,
    layers: &[impl Borrow<RgbaImage>],
    profile: vela::asset::Profile,
    masks: &[Option<f32>],
) -> Result<TextureData> {
    compress_layers_with_options(
        slot,
        layers,
        &CompressOptions {
            profile,
            effort: Effort::Fast,
            masks,
            toksvig_in: None,
            toksvig_strength: 0.0,
            compress_bc1: false,
        },
        None,
    )
}

pub fn compress_layers_with_options(
    slot: Slot,
    layers: &[impl Borrow<RgbaImage>],
    opts: &CompressOptions<'_>,
    variance_out: Option<&mut Vec<Option<NormalVariancePyramid>>>,
) -> Result<TextureData> {
    let sources: Vec<_> = layers
        .iter()
        .enumerate()
        .map(|(i, image)| LayerSource {
            image: image.borrow(),
            alpha: opts
                .masks
                .get(i)
                .copied()
                .flatten()
                .map_or(AlphaMode::Blend, AlphaMode::Mask),
            normal_length: &[],
        })
        .collect();
    compress_sources(slot, &sources, opts, variance_out)
}

/// Build the RGBA8 mips of one layer at `width` by `height` and hand each to
/// `level`, largest first. `toksvig` adds the variance of the layer's normal map,
/// times a strength, to the roughness of an ORM map; `variance` collects that of
/// a normal map. The map repeats, see [`filter_wrapped_layer`].
pub fn filter_layer(
    slot: Slot,
    src: &LayerSource<'_>,
    size: [u32; 2],
    toksvig: Option<(&NormalVariancePyramid, f32)>,
    variance: Option<&mut NormalVariancePyramid>,
    level: impl FnMut(u32, u32, &[u8]) -> Result<()>,
) -> Result<()> {
    filter_wrapped_layer(
        slot,
        (src, [Wrap::Repeat; 2]),
        size,
        toksvig,
        variance,
        level,
    )
}

/// [`filter_layer`] for a map that goes on beyond its edges in the given way, see
/// [`layer_wraps`].
pub fn filter_wrapped_layer(
    slot: Slot,
    (src, wrap): (&LayerSource<'_>, [Wrap; 2]),
    [width, height]: [u32; 2],
    toksvig: Option<(&NormalVariancePyramid, f32)>,
    mut variance: Option<&mut NormalVariancePyramid>,
    mut level: impl FnMut(u32, u32, &[u8]) -> Result<()>,
) -> Result<()> {
    let toksvig = toksvig
        .filter(|&(_, strength)| slot == Slot::Orm && strength > 0.)
        .map(|(nv, strength)| (nv, strength, nv.lod_bias(width, height)));
    let source = src.image.as_raw();
    let kind = map_kind(slot, src.alpha, toksvig.is_some()).simplified(source);
    let mask = match kind {
        mips::MapKind::Color {
            alpha: AlphaMode::Mask(cutoff),
            ..
        } => Some((cutoff, mips::coverage(source, cutoff))),
        _ => None,
    };
    let (sw, sh) = src.image.dimensions();
    let mut texels = vec![0.0f32; source.len()];
    mips::decode_row(kind, source, texels.as_chunks_mut::<4>().0);
    // Give a capped normal back the length its filter took, so the mips below
    // see all the bumps of the source.
    for (v, &r) in texels
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src.normal_length)
    {
        v[..3].iter_mut().for_each(|x| *x *= r);
    }
    let mut img = Rgba32FImage::from_raw(sw, sh, texels).context("image float buffer")?;
    let luts = mips::srgb_luts();
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    for mip in 0..32 - width.max(height).leading_zeros() {
        let (w, h) = ((width >> mip).max(1), (height >> mip).max(1));
        // The first level too, where the layer is smaller than its array.
        let filtered = img.dimensions() != (w, h);
        if filtered {
            img = if mip == 0 {
                resize(&img, w, h, FilterType::Triangle)
            } else {
                wrapped_half(&img, wrap)
            };
        }
        let scale = mask.filter(|_| filtered).map_or(1., |(cutoff, coverage)| {
            coverage_scale(&img, cutoff, coverage)
        });
        let texels = img.as_raw().as_chunks::<4>().0;
        rgba.resize(texels.len() * 4, 0);
        if let Some((nv, strength, bias)) = toksvig {
            let lod = mip as f32 + bias;
            for ((idx, &v), out) in (0u32..).zip(texels).zip(rgba.as_chunks_mut::<4>().0) {
                let inv_kappa = nv.sample_lod(lod, [idx % w, idx / w], [w, h]);
                let a2 = (v[1].clamp(0., 1.) + strength * ALPHA2_PER_INV_KAPPA * inv_kappa).min(1.);
                *out = kind.encode([v[0], a2, v[2], v[3]], scale, luts);
            }
        } else {
            mips::encode_row(kind, texels, scale, &mut rgba);
        }
        if let Some(nv) = variance.as_deref_mut() {
            // An uncapped first level averages nothing. Leave it out instead of
            // storing width * height zeros.
            let level = if mip > 0 || !src.normal_length.is_empty() {
                texels
                    .iter()
                    .map(|&v| NormalVariancePyramid::inv_kappa(v))
                    .collect()
            } else {
                Vec::new()
            };
            nv.mips.push((w, h, level));
        }
        level(w, h, &rgba)?;
    }
    Ok(())
}

/// Encode one RGBA8 image in the format of `profile`; `bc` says which BC format
/// unless `bc1` is set.
pub fn encode_level(
    profile: vela::asset::Profile,
    bc1: bool,
    bc: &Settings,
    rgba: &[u8],
    [w, h]: [u32; 2],
    out: &mut [u8],
) -> Result<()> {
    use vela::asset::Profile;
    match profile {
        Profile::Plain => {
            ensure!(rgba.len() == out.len(), "invalid level");
            out.copy_from_slice(rgba);
            Ok(())
        }
        Profile::Astc | Profile::Etc2 => {
            #[cfg(any(feature = "profile-astc", feature = "profile-etc2"))]
            return encode_strips(rgba, [w, h], out, |rgba, rows, out| {
                crate::mobile::encode(profile, rgba, w as usize, rows as usize, out)
            });
            #[cfg(not(any(feature = "profile-astc", feature = "profile-etc2")))]
            anyhow::bail!("mobile baking profile not enabled");
        }
        Profile::Bc if bc1 => {
            #[cfg(feature = "profile-bc")]
            {
                encode_strips(rgba, [w, h], out, |rgba, rows, out| {
                    let blocks = vela_texture::encode::encode_bc1(w, rows, rgba)?;
                    ensure!(blocks.len() == out.len(), "BC1 encoded length mismatch");
                    out.copy_from_slice(&blocks);
                    Ok(())
                })
            }
            #[cfg(not(feature = "profile-bc"))]
            anyhow::bail!("BC1 profile not enabled");
        }
        Profile::Bc => encode_bc(rgba, w, h, bc, out),
    }
}

/// Build and compress the mip chain of every layer by the rules of its
/// [`map_kind`]; `opts.masks` is not read. The maps repeat, see [`compress_wrapped`].
pub fn compress_sources(
    slot: Slot,
    layers: &[LayerSource<'_>],
    opts: &CompressOptions<'_>,
    variance_out: Option<&mut Vec<Option<NormalVariancePyramid>>>,
) -> Result<TextureData> {
    compress_wrapped(slot, layers, &[], opts, variance_out)
}

/// [`compress_sources`] for layers that go on beyond their edges as `wraps` says, see
/// [`layer_wraps`]. A layer without an entry repeats.
pub fn compress_wrapped(
    slot: Slot,
    layers: &[LayerSource<'_>],
    wraps: &[[Wrap; 2]],
    opts: &CompressOptions<'_>,
    mut variance_out: Option<&mut Vec<Option<NormalVariancePyramid>>>,
) -> Result<TextureData> {
    let profile = opts.profile;
    let effort = opts.effort;
    let toksvig_in = opts.toksvig_in;
    let toksvig_strength = opts.toksvig_strength;
    ensure!(
        !layers.is_empty() && slot != Slot::Environment,
        "invalid color array"
    );
    let extent = |f: fn(&RgbaImage) -> u32| {
        layers
            .iter()
            .map(|layer| f(layer.image))
            .max()
            .and_then(|n| n.checked_next_multiple_of(4))
            .context("invalid map extent")
    };
    let width = extent(RgbaImage::width)?;
    let height = extent(RgbaImage::height)?;
    ensure!(
        width > 0 && height > 0 && layers.iter().all(|l| !l.image.is_empty()),
        "empty image"
    );
    let use_bc1 = cfg!(feature = "profile-bc")
        && opts.compress_bc1
        && profile == vela::asset::Profile::Bc
        && matches!(slot, Slot::Base | Slot::Emissive)
        && layers
            .iter()
            .all(|l| !matches!(l.alpha, AlphaMode::Mask(_)) && is_layer_opaque_simd(l.image));
    let codec = if use_bc1 {
        vela::asset::ImageCodec::Bc1
    } else {
        vela::asset::ImageCodec::Default
    };
    let header = ImageHeader {
        slot: slot as u32 | ((profile as u32) << 8) | ((codec as u32) << 16),
        width,
        height,
        layers: layers.len().try_into()?,
    };
    let mut bytes = vec![0; crate::chain_size(header)?];
    let format = if slot == Slot::Normal {
        Format::Bc5
    } else {
        Format::Bc7
    };
    let settings = Settings::new(format, effort);
    if let Some(out) = variance_out.as_deref_mut() {
        out.clear();
        out.reserve(layers.len());
    }
    for (layer, src) in layers.iter().enumerate() {
        let toksvig = toksvig_in
            .and_then(|t| t.get(layer))
            .copied()
            .flatten()
            .map(|nv| (nv, toksvig_strength));
        let mut variance =
            (slot == Slot::Normal && variance_out.is_some()).then(|| NormalVariancePyramid {
                mips: Vec::with_capacity(header.mip_count() as usize),
            });
        let mut offset = 0;
        let mut mip = 0;
        filter_wrapped_layer(
            slot,
            (src, wraps.get(layer).copied().unwrap_or_default()),
            [width, height],
            toksvig,
            variance.as_mut(),
            |w, h, rgba| {
                let len = header.level_bytes(mip).context("image too large")?;
                let stride = len / header.layers as usize;
                let start = offset + stride * layer;
                let out = &mut bytes[start..start + stride];
                (offset, mip) = (offset + len, mip + 1);
                encode_level(profile, use_bc1, &settings, rgba, [w, h], out)
            },
        )?;
        if let Some(out) = variance_out.as_deref_mut() {
            out.push(variance);
        }
    }
    let mut native_bytes = 0usize;
    for src in layers {
        let (sw, sh) = src.image.dimensions();
        let nh = ImageHeader {
            width: sw.next_multiple_of(4).max(4),
            height: sh.next_multiple_of(4).max(4),
            layers: 1,
            ..header
        };
        if let Ok(sz) = crate::chain_size(nh) {
            native_bytes = native_bytes.saturating_add(sz);
        }
    }
    let upscale_waste_bytes = bytes.len().saturating_sub(native_bytes);
    Ok(TextureData {
        header,
        diffuse: None,
        bytes,
        upscale_waste_bytes,
        bc1_blocked_by: Vec::new(),
    })
}
