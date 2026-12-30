//! The baker's side of [`vela_texture::mips`]: which rule a layer follows, the size
//! cap, and the normal variance that filtering removes and roughness takes over.
use image::{Rgba32FImage, RgbaImage};
use vela::{
    asset::{Slot, Surface},
    glam::Vec4,
};
use vela_texture::{
    AlphaMode, Wrap,
    mips::{self, MapKind},
};

/// One decoded map after the optional size cap.
#[derive(Clone, Debug, PartialEq)]
pub struct MapLayer {
    pub image: RgbaImage,
    /// Length of the mean normal behind each texel, for a capped normal map.
    /// Empty when nothing was averaged away.
    pub normal_length: Vec<f32>,
}

impl From<RgbaImage> for MapLayer {
    fn from(image: RgbaImage) -> Self {
        Self {
            image,
            normal_length: Vec::new(),
        }
    }
}

impl MapLayer {
    pub fn source(&self, alpha: AlphaMode) -> LayerSource<'_> {
        LayerSource {
            image: &self.image,
            alpha,
            normal_length: &self.normal_length,
        }
    }

    /// Whether the size cap flattened bumps this layer no longer shows.
    pub fn lost_bumps(&self) -> bool {
        self.normal_length.iter().any(|&r| r < 1. - 1e-3)
    }
}

/// One layer to compress and how its materials read it.
#[derive(Clone, Copy, Debug)]
pub struct LayerSource<'a> {
    pub image: &'a RgbaImage,
    /// Only [`Slot::Base`] reads it, see [`layer_alpha`].
    pub alpha: AlphaMode,
    /// See [`MapLayer::normal_length`].
    pub normal_length: &'a [f32],
}

/// Filtering rule of a layer. `energy`: average roughness as GGX alpha^2.
pub fn map_kind(slot: Slot, alpha: AlphaMode, energy: bool) -> MapKind {
    match slot {
        Slot::Base => MapKind::Color { srgb: true, alpha },
        Slot::Emissive => MapKind::Color {
            srgb: true,
            alpha: AlphaMode::Opaque,
        },
        Slot::Normal => MapKind::Normal { stored_z: true },
        Slot::Orm | Slot::Environment => MapKind::Orm { energy },
    }
}

/// How `material` reads the alpha of its base map, with the cutoff in units of the
/// map. A cutoff of zero keeps every texel, which is an opaque material.
pub fn surface_alpha(material: &Surface) -> AlphaMode {
    let cutoff = material.cutoff / material.base[3];
    match material.alpha {
        0 => AlphaMode::Opaque,
        1 if material.cutoff <= 0. => AlphaMode::Opaque,
        1 if cutoff > 0. && cutoff <= 1. => AlphaMode::Mask(cutoff),
        _ => AlphaMode::Blend,
    }
}

/// Alpha of a layer two materials share. An opaque material has no say: the
/// other one proves that alpha is coverage, not unrelated data. Different
/// cutoffs cannot be rescaled together, so the alpha itself stays as it is.
pub fn shared_alpha(a: AlphaMode, b: AlphaMode) -> AlphaMode {
    match (a, b) {
        (AlphaMode::Opaque, x) | (x, AlphaMode::Opaque) => x,
        (a, b) if a == b => a,
        _ => AlphaMode::Blend,
    }
}

/// Alpha mode of every layer of `slot` over all materials that use it.
pub fn layer_alpha(slot: Slot, materials: &[Surface], len: usize) -> Vec<AlphaMode> {
    let mut modes = vec![AlphaMode::Opaque; len];
    if slot == Slot::Base {
        for m in materials {
            if let Some(mode) = (m.maps[0] as usize)
                .checked_sub(1)
                .and_then(|i| modes.get_mut(i))
            {
                *mode = shared_alpha(*mode, surface_alpha(m));
            }
        }
    }
    modes
}

/// How every layer of `slot` goes on beyond its edges, along U and V. A layer that
/// materials read in different ways repeats if it does for one of them: that way its
/// mips stay seamless.
pub fn layer_wraps(slot: Slot, materials: &[Surface], len: usize) -> Vec<[Wrap; 2]> {
    let mut wraps = vec![None; len];
    for m in materials {
        let layer = m.maps.get(slot as usize).copied().unwrap_or(0) as usize;
        if let Some(known) = layer.checked_sub(1).and_then(|i| wraps.get_mut(i)) {
            let own = m.wrap.map(|code| Wrap::from_code(code).unwrap_or_default());
            let [u, v] = known.unwrap_or(own);
            let both = |a, b| if a == Wrap::Repeat { a } else { b };
            *known = Some([both(u, own[0]), both(v, own[1])]);
        }
    }
    wraps.into_iter().map(Option::unwrap_or_default).collect()
}

/// Cutoffs of the layers whose coverage can be kept, see [`layer_alpha`].
pub fn alpha_masks(slot: Slot, materials: &[Surface], len: usize) -> Vec<Option<f32>> {
    layer_alpha(slot, materials, len)
        .into_iter()
        .map(|mode| match mode {
            AlphaMode::Mask(cutoff) => Some(cutoff),
            _ => None,
        })
        .collect()
}

/// [`mips::coverage_scale`] over the alpha of a working image.
pub fn coverage_scale(image: &Rgba32FImage, cutoff: f32, coverage: f64) -> f32 {
    mips::coverage_scale(image.pixels().map(|p| p[3]), cutoff, coverage)
}

/// Extent within `max_dim`, keeping the aspect ratio and 4-texel blocks. `None` when
/// the image fits or `max_dim` is zero.
pub fn capped_extent([w, h]: [u32; 2], max_dim: u32) -> Option<[u32; 2]> {
    let hi = w.max(h);
    if max_dim == 0 || hi <= max_dim {
        return None;
    }
    let scale = f64::from(max_dim) / f64::from(hi);
    Some([w, h].map(|n| {
        let n = (f64::from(n) * scale).round() as u32;
        n.max(4).next_multiple_of(4).min(max_dim)
    }))
}

/// Downscale `img` to fit within `max_dim` by the rules of `kind`, the ones its mips
/// follow: the capped image is what a mip of the full one would be.
pub fn cap_layer(img: &RgbaImage, max_dim: u32, kind: MapKind) -> Option<MapLayer> {
    let (w, h) = img.dimensions();
    Some(resize_layer(img, capped_extent([w, h], max_dim)?, kind))
}

/// `img` at another extent, by the rules of `kind`. The aspect ratio may change: a map
/// that shares an array with square ones keeps more texels than [`cap_layer`] leaves it.
pub fn resize_layer(img: &RgbaImage, [nw, nh]: [u32; 2], kind: MapKind) -> MapLayer {
    let kind = kind.simplified(img.as_raw());
    let texels = resample(img, [nw, nh], kind);
    let scale = match kind {
        MapKind::Color {
            alpha: AlphaMode::Mask(cutoff),
            ..
        } => mips::coverage_scale(
            texels.iter().map(|v| v[3]),
            cutoff,
            mips::coverage(img.as_raw(), cutoff),
        ),
        _ => 1.,
    };
    let mut image = RgbaImage::new(nw, nh);
    mips::encode_row(kind, &texels, scale, &mut image);
    let normal_length = match kind {
        MapKind::Normal { .. } => texels
            .iter()
            .map(|&[x, y, z, _]| (x * x + y * y + z * z).sqrt().min(1.))
            .collect(),
        _ => Vec::new(),
    };
    MapLayer {
        image,
        normal_length,
    }
}

/// [`cap_layer`] for a colour map with straight alpha.
pub fn clamp_extent(img: &RgbaImage, max_dim: u32) -> Option<RgbaImage> {
    let kind = map_kind(Slot::Base, AlphaMode::Blend, false);
    cap_layer(img, max_dim, kind).map(|layer| layer.image)
}

/// Source texels under each output texel and their normalised triangle weights.
pub fn triangle_taps(from: u32, to: u32) -> Vec<(usize, Vec<f32>)> {
    let ratio = from as f32 / to as f32;
    let radius = ratio.max(1.);
    (0..to)
        .map(|i| {
            let center = (i as f32 + 0.5) * ratio;
            let first = (center - radius).floor().max(0.) as u32;
            let last = ((center + radius).ceil() as u32).clamp(first + 1, from);
            let mut weights: Vec<f32> = (first..last)
                .map(|x| (1. - ((x as f32 + 0.5 - center) / radius).abs()).max(0.))
                .collect();
            let inv = weights.iter().sum::<f32>().recip();
            weights.iter_mut().for_each(|w| *w *= inv);
            (first as usize, weights)
        })
        .collect()
}

/// Triangle filter over decoded texels. It decodes one source row at a time, so
/// an 8K map costs the memory of the result and not a gigabyte of floats.
pub fn resample(img: &RgbaImage, [nw, nh]: [u32; 2], kind: MapKind) -> Vec<[f32; 4]> {
    let (w, h) = img.dimensions();
    let (columns, rows) = (triangle_taps(w, nw), triangle_taps(h, nh));
    let mut out = vec![Vec4::ZERO; nw as usize * nh as usize];
    let mut texels = vec![[0.; 4]; w as usize];
    let mut line = vec![Vec4::ZERO; nw as usize];
    let mut open = 0;
    for (y, bytes) in img.as_raw().chunks_exact(w as usize * 4).enumerate() {
        mips::decode_row(kind, bytes, &mut texels);
        for ((first, weights), out) in columns.iter().zip(&mut line) {
            *out = texels[*first..]
                .iter()
                .zip(weights)
                .fold(Vec4::ZERO, |sum, (&v, &w)| sum + Vec4::from_array(v) * w);
        }
        while rows
            .get(open)
            .is_some_and(|(first, weights)| first + weights.len() <= y)
        {
            open += 1;
        }
        for (i, (first, weights)) in rows.iter().enumerate().skip(open) {
            let Some(&weight) = y.checked_sub(*first).and_then(|k| weights.get(k)) else {
                break;
            };
            for (sum, &v) in out[i * nw as usize..].iter_mut().zip(&line) {
                *sum += v * weight;
            }
        }
    }
    out.iter().map(Vec4::to_array).collect()
}

/// GGX `alpha^2` that a unit of `1 / kappa` adds: an approximation for narrow
/// lobes. A tight vMF lobe spreads slopes with a variance of `1 / kappa` per axis.
/// The Gaussian slope lobe whose peak is as high as that of GGX has a variance of
/// `alpha^2 / 2` per axis. GGX itself has none to match: its second moment diverges.
pub const ALPHA2_PER_INV_KAPPA: f32 = 2.;

/// Per-mip normal-length variance (`inv_kappa`) extracted from an unnormalized
/// tangent-space normal pyramid for vMF Toksvig roughness mip folding. A level
/// that averages nothing, the first of an uncapped map, has no texels.
#[derive(Clone, Debug)]
pub struct NormalVariancePyramid {
    pub mips: Vec<(u32, u32, Vec<f32>)>,
}

impl NormalVariancePyramid {
    /// `1 / kappa` of the vMF lobe whose mean vector is `v`.
    #[inline]
    pub fn inv_kappa([x, y, z, _]: [f32; 4]) -> f32 {
        let r2 = (x * x + y * y + z * z).min(1.);
        let inv_r = r2.max(1e-6).sqrt().recip();
        (inv_r * ((1. - r2) / (3. - r2))).max(0.)
    }

    /// Mean of level `mip` under texel `(x, y)` of a `w` by `h` map.
    #[inline]
    pub fn sample(&self, mip: usize, x: u32, y: u32, w: u32, h: u32) -> f32 {
        let Some((nw, nh, data)) = self.mips.get(mip).filter(|(_, _, data)| !data.is_empty())
        else {
            return 0.;
        };
        let nw = *nw as usize;
        if (nw as u32, *nh) == (w, h) {
            return data[y as usize * nw + x as usize];
        }
        let span = |i: u32, n: u32, size: u32| {
            let at = |i: u32| u64::from(i) * u64::from(n);
            let size = u64::from(size.max(1));
            let first = (at(i) / size).min(u64::from(n) - 1);
            first as usize..at(i + 1).div_ceil(size).clamp(first + 1, u64::from(n)) as usize
        };
        let (columns, rows) = (span(x, nw as u32, w), span(y, *nh, h));
        let texels = (columns.len() * rows.len()) as f32;
        rows.flat_map(|y| &data[y * nw..][columns.clone()])
            .sum::<f32>()
            / texels
    }

    /// Level whose texels are as large as those of the first level of a `w` by `h`
    /// map. Where the proportions differ the longer side of a texel decides, as it
    /// does when the GPU picks a level: this may count bumps across the short side
    /// that lie outside the texel, but loses none along the long one. Negative
    /// when that map is the finer one.
    pub fn lod_bias(&self, w: u32, h: u32) -> f32 {
        self.mips.first().map_or(0., |&(nw, nh, _)| {
            let ratio = |n: u32, m: u32| f64::from(n) / f64::from(m);
            ratio(nw, w).max(ratio(nh, h)).log2() as f32
        })
    }

    /// [`Self::sample`] between two levels. A map finer than the normals has no
    /// variance under one texel beyond what the size cap removed.
    #[inline]
    pub fn sample_lod(&self, lod: f32, [x, y]: [u32; 2], [w, h]: [u32; 2]) -> f32 {
        let lod = lod.clamp(0., self.mips.len().saturating_sub(1) as f32);
        let (mip, t) = (lod as usize, lod.fract());
        let near = self.sample(mip, x, y, w, h);
        if t == 0. {
            return near;
        }
        near + (self.sample(mip + 1, x, y, w, h) - near) * t
    }
}

/// Flip normal-map Y in place, preserving red, blue and alpha exactly (NEON + SSE2 + scalar).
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
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    let bytes = {
        use std::arch::x86_64::*;
        let (blocks, tail) = bytes.as_chunks_mut::<16>();
        // SAFETY: SSE2 is enabled; each exclusive block is 16 valid bytes.
        unsafe {
            let mask = _mm_set1_epi32(i32::from_ne_bytes([0, 255, 0, 0]));
            for block in blocks {
                let v = _mm_loadu_si128(block.as_ptr().cast());
                _mm_storeu_si128(block.as_mut_ptr().cast(), _mm_xor_si128(v, mask));
            }
        }
        tail
    };
    for p in bytes.as_chunks_mut::<4>().0 {
        p[1] = !p[1];
    }
}
