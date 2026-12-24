//! What the bytes of a material map mean, and the one set of rules every path
//! that shrinks a map follows: the size cap and the mips of the baker, and the
//! mips built while loading. The paths differ in filter kernel only.
//!
//! - Colour is averaged in linear light, weighted by alpha where the material
//!   reads alpha as coverage.
//! - Normals are averaged as vectors and normalised when a level is written.
//! - Cut-out alpha is rescaled per level so the share of kept texels holds.
pub use crate::mip_kernels::*;
use crate::{AlphaMode, TextureError};
use std::sync::LazyLock;

/// Weight an invisible texel keeps. It only decides footprints without any
/// visible texel, which then take the plain mean of the colours below.
pub const HIDDEN_WEIGHT: f32 = 1. / 4_294_967_296.;

/// Alpha resolution of [`coverage_scale`].
pub const COVERAGE_BINS: usize = 4096;

pub struct SrgbLuts {
    pub to_lin: [f32; 256],
    pub to_srgb: [u8; 4096],
}

pub fn srgb_luts() -> &'static SrgbLuts {
    static LUTS: LazyLock<SrgbLuts> = LazyLock::new(|| {
        let mut to_lin = [0.0f32; 256];
        for (i, slot) in to_lin.iter_mut().enumerate() {
            let x = i as f32 * (1.0 / 255.0);
            *slot = if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            };
        }
        let mut to_srgb = [0u8; 4096];
        for (i, slot) in to_srgb.iter_mut().enumerate() {
            let x = i as f32 * (1.0 / 4095.0);
            let s = if x <= 0.0031308 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            };
            *slot = (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        }
        SrgbLuts { to_lin, to_srgb }
    });
    &LUTS
}

/// Meaning of the four bytes of a texel. Decides the space texels are averaged in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MapKind {
    /// Straight-alpha colour. [`AlphaMode::Opaque`] ignores alpha, so it may hold
    /// anything and never touches RGB. The cutoff of [`AlphaMode::Mask`] is
    /// compared with the alpha of the map: divide it by the material's opacity.
    Color { srgb: bool, alpha: AlphaMode },
    /// Tangent-space unit normal. Without `stored_z` only XY reach the shader,
    /// which rebuilds Z; B is then never read and may hold anything.
    Normal { stored_z: bool },
    /// Occlusion, roughness, metallic and height: independent linear channels.
    /// `energy` averages roughness as GGX alpha^2 (r^4), the quantity normal
    /// variance is added to.
    Orm { energy: bool },
}

impl MapKind {
    /// Drop the alpha handling of a map that is opaque everywhere.
    pub fn simplified(self, rgba: &[u8]) -> Self {
        match self {
            Self::Color { srgb, alpha } if alpha != AlphaMode::Opaque && opaque(rgba) => {
                Self::Color {
                    srgb,
                    alpha: AlphaMode::Opaque,
                }
            }
            kind => kind,
        }
    }

    /// Bytes to the values that may be averaged. Alpha stays unweighted in W.
    #[inline]
    pub fn decode(self, px: [u8; 4], luts: &SrgbLuts) -> [f32; 4] {
        let unit = px.map(|b| f32::from(b) * (1. / 255.));
        match self {
            Self::Color { srgb, alpha } => {
                let weight = match alpha {
                    AlphaMode::Opaque => 1.,
                    _ => unit[3] + HIDDEN_WEIGHT,
                };
                let light = |c: usize| {
                    weight
                        * if srgb {
                            luts.to_lin[usize::from(px[c])]
                        } else {
                            unit[c]
                        }
                };
                [light(0), light(1), light(2), unit[3]]
            }
            Self::Normal { stored_z } => {
                let axis = |c: usize| f32::from(px[c]) * (2. / 255.) - 1.;
                let (x, y) = (axis(0), axis(1));
                let [x, y, z] = if stored_z {
                    normalize([x, y, axis(2)])
                } else {
                    [x, y, (1. - (x * x + y * y)).max(0.).sqrt()]
                };
                [x, y, z, 1.]
            }
            Self::Orm { energy } => {
                let r2 = unit[1] * unit[1];
                let g = if energy { r2 * r2 } else { unit[1] };
                [unit[0], g, unit[2], unit[3]]
            }
        }
    }

    /// Averaged values back to bytes. `alpha_scale` comes from [`coverage_scale`].
    #[inline]
    pub fn encode(self, v: [f32; 4], alpha_scale: f32, luts: &SrgbLuts) -> [u8; 4] {
        let byte = |x: f32| (x.clamp(0., 1.) * 255. + 0.5) as u8;
        match self {
            Self::Color { srgb, alpha } => {
                let (inv, a) = match alpha {
                    AlphaMode::Opaque => (1., v[3]),
                    _ => ((v[3] + HIDDEN_WEIGHT).recip(), v[3] * alpha_scale),
                };
                let color = |c: usize| {
                    let x = v[c] * inv;
                    if srgb {
                        luts.to_srgb[((x.clamp(0., 1.) * 4095. + 0.5) as usize).min(4095)]
                    } else {
                        byte(x)
                    }
                };
                [color(0), color(1), color(2), byte(a)]
            }
            Self::Normal { .. } => {
                let [x, y, z] = normalize([v[0], v[1], v[2]]).map(|n| byte(n * 0.5 + 0.5));
                [x, y, z, 255]
            }
            Self::Orm { energy } => {
                let g = if energy {
                    v[1].clamp(0., 1.).sqrt().sqrt()
                } else {
                    v[1]
                };
                [byte(v[0]), byte(g), byte(v[2]), byte(v[3])]
            }
        }
    }
}

/// +Z for a vector without a direction.
#[inline]
pub fn normalize([x, y, z]: [f32; 3]) -> [f32; 3] {
    let inv = (x * x + y * y + z * z).sqrt().recip();
    if inv > 0. && inv < f32::INFINITY {
        [x * inv, y * inv, z * inv]
    } else {
        [0., 0., 1.]
    }
}

/// Whether every alpha byte is 255.
pub fn opaque(rgba: &[u8]) -> bool {
    let (blocks, tail) = rgba.as_chunks::<64>();
    blocks
        .iter()
        .all(|b| b.as_chunks::<4>().0.iter().fold(255, |a, px| a & px[3]) == 255)
        && tail.as_chunks::<4>().0.iter().all(|px| px[3] == 255)
}

/// Share of texels an alpha test at `cutoff` keeps.
pub fn coverage(rgba: &[u8], cutoff: f32) -> f64 {
    let texels = rgba.as_chunks::<4>().0;
    let kept = texels
        .iter()
        .filter(|px| f32::from(px[3]) >= cutoff * 255.)
        .count();
    kept as f64 / texels.len().max(1) as f64
}

/// Factor on alpha after which an alpha test at `cutoff` keeps the source
/// `coverage`. It never keeps less, so sparse foliage does not thin out, and
/// may be below one, so dense foliage does not close into a solid card. Texels
/// of equal alpha pass together, which can keep more.
///
/// Every test level between two neighbouring alphas keeps the same texels. Take
/// the one nearest `cutoff`: solid texels keep their distance from the test
/// instead of landing exactly on it, where compression noise would drill holes.
pub fn coverage_scale(alpha: impl Iterator<Item = f32>, cutoff: f32, coverage: f64) -> f32 {
    let mut bins = [0u32; COVERAGE_BINS];
    let mut texels = 0u32;
    for a in alpha {
        let bin = (a.clamp(0., 1.) * COVERAGE_BINS as f32) as usize;
        bins[bin.min(COVERAGE_BINS - 1)] += 1;
        texels += 1;
    }
    let target = (coverage * f64::from(texels)).round() as u32;
    if target == 0 {
        return 1.;
    }
    let mut kept = 0;
    let Some(lowest) = (1..COVERAGE_BINS).rev().find(|&i| {
        kept += bins[i];
        kept >= target
    }) else {
        return 1.;
    };
    let rejected = (0..lowest).rev().find(|&i| bins[i] != 0);
    let edge = |bin: usize| bin as f32 / COVERAGE_BINS as f32;
    // Alpha is stored as a byte. Aim at the first one that passes, so rounding
    // drops no kept texel, and half a code away from the best rejected one.
    let test = (cutoff * 255.).ceil().max(1.);
    let above = rejected.map_or(0., |i| edge(i + 1) * test / (test - 0.5));
    let level = (test / 255.).max(above).min(edge(lowest));
    test / 255. / level
}

/// Full RGBA8 mip chain, largest first, level 0 as given. Opaque colour and
/// linear data take the byte kernels, everything else averages in `f32`
/// without rounding between levels.
pub fn generate_mips(
    width: u32,
    height: u32,
    base: &[u8],
    kind: MapKind,
) -> Result<Vec<Vec<u8>>, TextureError> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or(TextureError::InvalidSize)?;
    if width == 0 || height == 0 || base.len() != expected {
        return Err(TextureError::InvalidSize);
    }
    let count = 32 - width.max(height).leading_zeros();
    let mut mips = Vec::with_capacity(count as usize);
    mips.push(base.to_vec());
    let sizes = (1..count).map(|m| ((width >> m).max(1) as usize, (height >> m).max(1) as usize));
    let (mut w, mut h) = (width as usize, height as usize);
    let kind = kind.simplified(base);
    let srgb = match kind {
        MapKind::Color {
            srgb,
            alpha: AlphaMode::Opaque,
        } => Some(srgb),
        MapKind::Orm { energy: false } => Some(false),
        _ => None,
    };
    if let Some(srgb) = srgb {
        for (dw, dh) in sizes {
            let src = mips.last().map_or(base, Vec::as_slice);
            let next = if (w > 1 && w % 2 != 0) || (h > 1 && h % 2 != 0) {
                downsample_odd(src, w, h, dw, dh, srgb)
            } else if srgb {
                downsample_rgba8_srgb(src, w, h, dw, dh)
            } else {
                downsample_rgba8_linear(src, w, h, dw, dh)
            };
            mips.push(next);
            (w, h) = (dw, dh);
        }
        return Ok(mips);
    }
    let mask = match kind {
        MapKind::Color {
            alpha: AlphaMode::Mask(cutoff),
            ..
        } => Some((cutoff, coverage(base, cutoff))),
        _ => None,
    };
    // Two buffers take turns; the first level to need one is the largest.
    let (mut level, mut next) = (Vec::new(), Vec::new());
    let mut row = vec![[0.; 4]; w];
    for (mip, (dw, dh)) in sizes.enumerate() {
        if mip == 0 {
            halve([w, h], [dw, dh], &mut next, |y, out| {
                decode_row(kind, &base[y * w * 4..(y + 1) * w * 4], &mut row);
                halve_row(&row, out);
            });
        } else {
            halve([w, h], [dw, dh], &mut next, |y, out| {
                halve_row(&level[y * w..(y + 1) * w], out);
            });
        }
        std::mem::swap(&mut level, &mut next);
        let scale = mask.map_or(1., |(cutoff, share)| {
            coverage_scale(level.iter().map(|v| v[3]), cutoff, share)
        });
        let mut bytes = vec![0; dw * dh * 4];
        encode_row(kind, &level, scale, &mut bytes);
        mips.push(bytes);
        (w, h) = (dw, dh);
    }
    Ok(mips)
}
