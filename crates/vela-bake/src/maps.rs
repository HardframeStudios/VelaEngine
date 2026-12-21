use crate::TextureData;
use anyhow::{Context, Result, ensure};
use image::{
    Rgba32FImage, RgbaImage,
    imageops::{FilterType, resize},
};
use std::{borrow::Borrow, sync::OnceLock};
use texture_compressor::{Effort, Format, ImageView, Settings, encode_into};
use vela::{
    asset::{ImageHeader, Slot},
    glam::{Vec3, Vec4},
};

struct SrgbLuts {
    to_lin: [f32; 256],
    to_srgb: [u8; 4096],
}

fn luts() -> &'static SrgbLuts {
    static LUTS: OnceLock<SrgbLuts> = OnceLock::new();
    LUTS.get_or_init(|| {
        let mut to_lin = [0.0f32; 256];
        for (i, slot) in to_lin.iter_mut().enumerate() {
            *slot = linear(i as f32 * (1.0 / 255.0));
        }
        let mut to_srgb = [0u8; 4096];
        for (i, slot) in to_srgb.iter_mut().enumerate() {
            let s = srgb(i as f32 * (1.0 / 4095.0));
            *slot = (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        SrgbLuts { to_lin, to_srgb }
    })
}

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

/// Per-mip normal-length variance (`inv_kappa`) extracted from an unnormalized
/// tangent-space normal pyramid for vMF Toksvig roughness mip folding.
#[derive(Clone, Debug)]
pub struct NormalVariancePyramid {
    pub mips: Vec<(u32, u32, Vec<f32>)>,
}

impl NormalVariancePyramid {
    #[inline]
    pub fn sample(&self, mip: usize, x: u32, y: u32, w: u32, h: u32) -> f32 {
        let Some((nw, nh, data)) = self.mips.get(mip) else {
            return 0.0;
        };
        if *nw == 0 || *nh == 0 || data.is_empty() {
            return 0.0;
        }
        let sx = if *nw == w {
            x as usize
        } else {
            ((u64::from(x) * u64::from(*nw)) / u64::from(w.max(1))) as usize
        }
        .min(*nw as usize - 1);
        let sy = if *nh == h {
            y as usize
        } else {
            ((u64::from(y) * u64::from(*nh)) / u64::from(h.max(1))) as usize
        }
        .min(*nh as usize - 1);
        data[sy * (*nw as usize) + sx]
    }
}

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

/// 2-pass separable SIMD periodic triangle filter (`[1,3,3,1]/8`) for halving mips.
/// Eliminates 4x redundant horizontal taps while producing identical weights.
pub fn repeat_half(src: &Rgba32FImage) -> Rgba32FImage {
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
                let xm = if x0 == 0 { w_us - 1 } else { x0 - 1 } * 4;
                let xa = x0 * 4;
                let xb = (x0 + 1) * 4;
                let xp = if x0 + 2 == w_us { 0 } else { x0 + 2 } * 4;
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
            let ym = if y0 == 0 { h_us - 1 } else { y0 - 1 } * dw_us;
            let ya = y0 * dw_us;
            let yb = (y0 + 1) * dw_us;
            let yp = if y0 + 2 == h_us { 0 } else { y0 + 2 } * dw_us;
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

/// Downscale `img` to fit within `max_dim` (if `max_dim > 0`) preserving aspect ratio
/// and 4-pixel block alignment.
pub fn clamp_extent(img: &RgbaImage, max_dim: u32) -> Option<RgbaImage> {
    if max_dim == 0 {
        return None;
    }
    let (w, h) = img.dimensions();
    let hi = w.max(h);
    if hi <= max_dim {
        return None;
    }
    let scale = max_dim as f64 / hi as f64;
    let nw = (((w as f64 * scale).round() as u32).max(4) + 3) & !3;
    let nh = (((h as f64 * scale).round() as u32).max(4) + 3) & !3;
    Some(resize(
        img,
        nw.min(max_dim),
        nh.min(max_dim),
        FilterType::Triangle,
    ))
}

/// Search cuts on both axes to separate rectangular outliers as well as
/// small maps. Limit to two bindings per semantic, without bindless features.
/// Prefix/suffix maxima give O(n log n) time and deterministic layer IDs.
/// Options controlling offline BC/mobile compression, effort, and Toksvig normal-length roughness folding.
pub struct CompressOptions<'a> {
    pub profile: vela::asset::Profile,
    pub effort: Effort,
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
    let masks = alpha_masks(slot, &bake.materials, count);
    let dims: Vec<[u32; 2]> = (0..count)
        .map(|i| {
            let (w, h) = layers[i].borrow().dimensions();
            [w.div_ceil(4), h.div_ceil(4)]
        })
        .collect();
    let bc1_slot = cfg!(feature = "profile-bc")
        && compress_bc1
        && bake.profile == vela::asset::Profile::Bc
        && matches!(slot, Slot::Base | Slot::Emissive);
    let opaque: Vec<bool> = (0..count)
        .map(|i| bc1_slot && masks[i].is_none() && is_layer_opaque_simd(layers[i].borrow()))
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

    let mut remap = vec![0; count + 1];
    if let Some(out) = variance_out.as_deref_mut() {
        out.resize_with(count, || None);
    }
    for (tier, group) in best_groups.iter().enumerate() {
        if group.is_empty() {
            continue;
        }
        let mut refs = Vec::with_capacity(group.len());
        let mut cutoffs = Vec::with_capacity(group.len());
        let mut group_toksvig: Vec<Option<&NormalVariancePyramid>> =
            Vec::with_capacity(group.len());
        for &i in group {
            cutoffs.push(masks[i]);
            refs.push(layers[i].borrow());
            group_toksvig.push(toksvig_in.and_then(|t| t.get(i)).copied().flatten());
            remap[i + 1] = refs.len() as u32 | BUCKET_FLAGS[tier];
        }
        let mut group_var = variance_out
            .as_ref()
            .map(|_| Vec::with_capacity(group.len()));
        let mut data = compress_layers_with_options(
            slot,
            &refs,
            &CompressOptions {
                profile: bake.profile,
                effort,
                masks: &cutoffs,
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
    mut variance_out: Option<&mut Vec<Option<NormalVariancePyramid>>>,
) -> Result<TextureData> {
    let profile = opts.profile;
    let masks = opts.masks;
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
    let use_bc1 = cfg!(feature = "profile-bc")
        && opts.compress_bc1
        && profile == vela::asset::Profile::Bc
        && matches!(slot, Slot::Base | Slot::Emissive)
        && masks.iter().all(Option::is_none)
        && layers.iter().all(|l| is_layer_opaque_simd(l.borrow()));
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
    let color = matches!(slot, Slot::Base | Slot::Emissive);
    let format = if slot == Slot::Normal {
        Format::Bc5
    } else {
        Format::Bc7
    };
    let settings = Settings::new(format, effort);
    let tbl = luts();
    let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
    if let Some(out) = variance_out.as_deref_mut() {
        out.clear();
        out.reserve(layers.len());
    }
    for (layer, src) in layers.iter().enumerate() {
        let src = src.borrow();
        let mask = masks.get(layer).copied().flatten().map(|cutoff| {
            let n = src
                .pixels()
                .filter(|p| f32::from(p[3]) >= cutoff * 255.)
                .count();
            (cutoff, n as f64 / (src.len() / 4) as f64)
        });
        let layer_toksvig = toksvig_in.and_then(|t| t.get(layer)).copied().flatten();
        let fold_toksvig = slot == Slot::Orm && layer_toksvig.is_some() && toksvig_strength > 0.0;
        let (sw, sh) = src.dimensions();
        let mut raw_f = vec![0.0f32; sw as usize * sh as usize * 4];
        for (px, dst) in src
            .as_raw()
            .as_chunks::<4>()
            .0
            .iter()
            .zip(raw_f.as_chunks_mut::<4>().0)
        {
            if color {
                let a = f32::from(px[3]) * (1.0 / 255.0);
                let mul = if mask.is_some() { a } else { 1.0 };
                dst[0] = tbl.to_lin[px[0] as usize] * mul;
                dst[1] = tbl.to_lin[px[1] as usize] * mul;
                dst[2] = tbl.to_lin[px[2] as usize] * mul;
                dst[3] = a;
            } else if slot == Slot::Normal {
                // Store signed unit normals in [-1, 1] so repeat_half computes true unnormalized
                // average normal length r = |avg_n| across every mip level.
                let n = Vec3::new(
                    f32::from(px[0]) * (2.0 / 255.0) - 1.0,
                    f32::from(px[1]) * (2.0 / 255.0) - 1.0,
                    f32::from(px[2]) * (2.0 / 255.0) - 1.0,
                )
                .normalize_or(Vec3::Z);
                dst[0] = n.x;
                dst[1] = n.y;
                dst[2] = n.z;
                dst[3] = 1.0;
            } else if slot == Slot::Orm {
                // Keep linear roughness squared (a2 = r^4) in channel G for energy-conserving
                // Toksvig/vMF mip variance folding when paired with a normal pyramid.
                let r = f32::from(px[1]) * (1.0 / 255.0);
                let r2 = r * r;
                dst[0] = f32::from(px[0]) * (1.0 / 255.0);
                dst[1] = if fold_toksvig { r2 * r2 } else { r };
                dst[2] = f32::from(px[2]) * (1.0 / 255.0);
                dst[3] = f32::from(px[3]) * (1.0 / 255.0);
            } else {
                dst[0] = f32::from(px[0]) * (1.0 / 255.0);
                dst[1] = f32::from(px[1]) * (1.0 / 255.0);
                dst[2] = f32::from(px[2]) * (1.0 / 255.0);
                dst[3] = f32::from(px[3]) * (1.0 / 255.0);
            }
        }
        let mut img = Rgba32FImage::from_raw(sw, sh, raw_f).context("image float buffer")?;
        let mut normal_var = variance_out
            .as_ref()
            .filter(|_| slot == Slot::Normal)
            .map(|_| NormalVariancePyramid {
                mips: Vec::with_capacity(header.mip_count() as usize),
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
            // ORM only reads variance for filtered mips. Keep the index
            // aligned without allocating width * height floats for mip zero.
            let mut mip_inv_kappa = normal_var
                .as_ref()
                .filter(|_| mip > 0)
                .map(|_| Vec::with_capacity(w as usize * h as usize));
            for (idx, sample) in img.as_raw().as_chunks::<4>().0.iter().enumerate() {
                let mut p = [sample[0], sample[1], sample[2], sample[3]];
                if mask.is_some() && p[3] > 0. {
                    let inv = p[3].recip();
                    p[0] *= inv;
                    p[1] *= inv;
                    p[2] *= inv;
                    p[3] = (p[3] * scale).min(1.);
                }
                if color {
                    let to_u8 = |v: f32| {
                        let i = (v.clamp(0.0, 1.0) * 4095.0 + 0.5) as usize;
                        tbl.to_srgb[i.min(4095)]
                    };
                    rgba.extend([
                        to_u8(p[0]),
                        to_u8(p[1]),
                        to_u8(p[2]),
                        (p[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ]);
                } else if slot == Slot::Normal {
                    let avg = Vec3::new(p[0], p[1], p[2]);
                    if let Some(vbuf) = &mut mip_inv_kappa {
                        let r2 = avg.length_squared().min(1.0);
                        let inv_r = r2.max(1e-6).sqrt().recip();
                        let inv_kappa = (inv_r * ((1.0 - r2) / (3.0 - r2))).max(0.0);
                        vbuf.push(inv_kappa);
                    }
                    let n = avg.normalize_or(Vec3::Z);
                    rgba.extend([
                        ((n.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        ((n.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        ((n.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        255,
                    ]);
                } else if fold_toksvig {
                    let mut a2 = p[1].clamp(0.0, 1.0);
                    if mip > 0
                        && let Some(nv) = layer_toksvig
                    {
                        let x = (idx as u32) % w;
                        let y = (idx as u32) / w;
                        let inv_kappa = nv.sample(mip as usize, x, y, w, h);
                        a2 = (a2 + toksvig_strength * inv_kappa).min(1.0);
                    }
                    let rp = a2.sqrt().sqrt();
                    rgba.extend([
                        (p[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (rp.clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (p[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (p[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ]);
                } else {
                    rgba.extend([
                        (p[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (p[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (p[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                        (p[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
                    ]);
                }
            }
            if let Some(nv) = &mut normal_var {
                nv.mips.push((w, h, mip_inv_kappa.unwrap_or_default()));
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
            } else if use_bc1 {
                #[cfg(feature = "profile-bc")]
                {
                    let blocks = vela_texture::encode::encode_bc1(w, h, &rgba)?;
                    ensure!(blocks.len() == stride, "BC1 encoded length mismatch");
                    bytes[start..start + stride].copy_from_slice(&blocks);
                }
                #[cfg(not(feature = "profile-bc"))]
                anyhow::bail!("BC1 profile not enabled");
            } else {
                encode_bc(&rgba, w, h, &settings, &mut bytes[start..start + stride])?;
            }
            offset += len;
        }
        if let Some(out) = variance_out.as_deref_mut() {
            out.push(normal_var);
        }
    }
    let mut native_bytes = 0usize;
    for src in layers {
        let (sw, sh) = src.borrow().dimensions();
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
