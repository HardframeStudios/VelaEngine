//! Standard forward material inputs. Color maps use the texture's transfer
//! function (normally sRGB); alpha, tangent normals and ORM are linear data.
use crate::{Texture, TextureError};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum AlphaMode {
    #[default]
    Opaque,
    /// Keep coverage >= cutoff, including in the shadow map.
    Mask(f32),
    /// Straight source alpha, sorted by instance center. No depth or shadow writes.
    Blend,
}

/// Zero-based array layers. Missing or out-of-range layers are identities.
/// Base RGB, roughness, metallic and emissive multiply the mesh's linear
/// factors. Use unit factors to display a map without additional tinting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PbrMaterial {
    pub base_map: Option<u32>,
    pub normal_map: Option<u32>,
    pub orm_map: Option<u32>,
    pub emissive_map: Option<u32>,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub opacity: f32,
    pub alpha: AlphaMode,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self {
            base_map: None,
            normal_map: None,
            orm_map: None,
            emissive_map: None,
            normal_scale: 1.,
            occlusion_strength: 1.,
            opacity: 1.,
            alpha: AlphaMode::Opaque,
        }
    }
}

/// Arrays can differ in format, resolution and mip count. All share the base
/// sampler and UV set. RG8 and BC5 normals reconstruct positive Z from XY.
#[derive(Clone, Debug)]
pub struct MaterialTable {
    pub base: Texture,
    pub normal: Option<Texture>,
    pub orm: Option<Texture>,
    pub emissive: Option<Texture>,
    pub entries: Vec<PbrMaterial>,
}

impl MaterialTable {
    pub fn new(base: Texture, entries: impl Into<Vec<PbrMaterial>>) -> Self {
        Self {
            base,
            normal: None,
            orm: None,
            emissive: None,
            entries: entries.into(),
        }
    }

    pub fn validate(&self) -> Result<(), TextureError> {
        for (map, channels) in [(&self.normal, 2), (&self.orm, 3)] {
            let Some(map) = map else { continue };
            let format = map.texture.format();
            if format.is_srgb() || format.components() < channels {
                return Err(TextureError::UnsupportedFormat(format));
            }
        }
        Ok(())
    }

    /// std430 uvec4 + vec4. One-based layers leave zero for no sample. Two
    /// high bits of the base word carry the alpha mode, one of normal the codec.
    pub fn pack(&self, entry: PbrMaterial) -> [u32; 8] {
        let layer = |map: Option<&Texture>, id: Option<u32>| {
            id.filter(|&i| map.is_some_and(|m| i < m.texture.depth_or_array_layers()))
                .map_or(0, |i| i + 1)
        };
        let (mode, cutoff) = match entry.alpha {
            AlphaMode::Opaque => (0, 0.),
            AlphaMode::Mask(cutoff) => (1, cutoff.clamp(0., 1.)),
            AlphaMode::Blend => (2, 0.),
        };
        let normal = layer(self.normal.as_ref(), entry.normal_map);
        let xy = normal != 0
            && self
                .normal
                .as_ref()
                .is_some_and(|m| m.texture.format().components() == 2);
        [
            layer(Some(&self.base), entry.base_map) | (mode << 30),
            normal | (u32::from(xy) << 31),
            layer(self.orm.as_ref(), entry.orm_map),
            layer(self.emissive.as_ref(), entry.emissive_map),
            entry.normal_scale.to_bits(),
            entry.occlusion_strength.clamp(0., 1.).to_bits(),
            entry.opacity.clamp(0., 1.).to_bits(),
            cutoff.to_bits(),
        ]
    }
}

/// Pack three linear planes into upload-ready RGBA8 without temporary storage.
/// Reject mismatched lengths before touching the output.
pub fn pack_orm(
    dst: &mut [[u8; 4]],
    ao: &[u8],
    roughness: &[u8],
    metallic: &[u8],
) -> Result<(), TextureError> {
    if [ao.len(), roughness.len(), metallic.len()]
        .into_iter()
        .any(|n| n != dst.len())
    {
        return Err(TextureError::InvalidSize);
    }
    #[cfg(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2")
    ))]
    let start = {
        let (blocks, _) = dst.as_chunks_mut::<16>();
        for (((out, a), r), m) in blocks
            .iter_mut()
            .zip(ao.as_chunks::<16>().0)
            .zip(roughness.as_chunks::<16>().0)
            .zip(metallic.as_chunks::<16>().0)
        {
            // SAFETY: each chunk holds 16 readable bytes or 64 exclusive output
            // bytes, unaligned access is supported, and the ISA is a target feature.
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use core::arch::aarch64::*;
                let lanes = uint8x16x4_t(
                    vld1q_u8(a.as_ptr()),
                    vld1q_u8(r.as_ptr()),
                    vld1q_u8(m.as_ptr()),
                    vdupq_n_u8(255),
                );
                vst4q_u8(out.as_mut_ptr().cast(), lanes);
            }
            #[cfg(target_arch = "x86_64")]
            unsafe {
                use core::arch::x86_64::*;
                let a = _mm_loadu_si128(a.as_ptr().cast());
                let r = _mm_loadu_si128(r.as_ptr().cast());
                let m = _mm_loadu_si128(m.as_ptr().cast());
                let alpha = _mm_set1_epi8(-1);
                let ar = [_mm_unpacklo_epi8(a, r), _mm_unpackhi_epi8(a, r)];
                let ma = [_mm_unpacklo_epi8(m, alpha), _mm_unpackhi_epi8(m, alpha)];
                for ((pair, ar), ma) in out.as_chunks_mut::<8>().0.iter_mut().zip(ar).zip(ma) {
                    _mm_storeu_si128(pair.as_mut_ptr().cast(), _mm_unpacklo_epi16(ar, ma));
                    _mm_storeu_si128(pair.as_mut_ptr().add(4).cast(), _mm_unpackhi_epi16(ar, ma));
                }
            }
        }
        blocks.len() * 16
    };
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2")
    )))]
    let start = 0;
    for (((out, &a), &r), &m) in dst[start..]
        .iter_mut()
        .zip(&ao[start..])
        .zip(&roughness[start..])
        .zip(&metallic[start..])
    {
        *out = [a, r, m, 255];
    }
    Ok(())
}
