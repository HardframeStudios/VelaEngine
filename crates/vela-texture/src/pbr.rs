//! Standard forward material inputs. Color maps use the texture's transfer
//! function (normally sRGB); alpha, tangent normals and ORM are linear data.
pub use crate::{AlphaMode, Wrap};
use crate::{Texture, TextureError};

/// Base-color atlas addressing under `buckets`: bit 29 selects the bucket,
/// bits 24..28 encode log2(tile side), low 24 bits select a row-major tile.
/// A zero exponent keeps the normal array-layer path.
#[cfg(feature = "buckets")]
pub const TILE_SHIFT: u32 = 24;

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
    /// Parallax occlusion mapping depth scale in UV height units (`0.0` = disabled; height stored in `orm.a`).
    pub parallax_scale: f32,
    /// Optional linear RGB tint for back-lit diffuse transmission on [`AlphaMode::Glass`]
    /// (`[0.0, 0.0, 0.0]` = disabled; packed into word 7 as R5G6B5 with zero struct growth).
    pub diffuse_transmission: [f32; 3],
    /// Along U and V, for all maps of the material. The shader turns the coordinate, so it
    /// takes no sampler and materials with [`Wrap::Repeat`] do not pay for it. For a
    /// table whose sampler repeats, as the default one does.
    pub wrap: [Wrap; 2],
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
            parallax_scale: 0.,
            diffuse_transmission: [0.0; 3],
            wrap: [Wrap::Repeat; 2],
        }
    }
}

impl PbrMaterial {
    pub fn with_parallax_scale(mut self, scale: f32) -> Self {
        self.parallax_scale = scale.clamp(0., 0.25);
        self
    }

    /// Set a linear RGB back-lit diffuse transmission tint for [`AlphaMode::Glass`] materials.
    pub fn with_diffuse_transmission(mut self, tint: [f32; 3]) -> Self {
        self.diffuse_transmission = tint.map(|c| {
            if c.is_finite() {
                c.clamp(0.0, 1.0)
            } else {
                0.0
            }
        });
        self
    }

    /// Whether it does anything but repeat.
    pub fn wraps(&self) -> bool {
        self.wrap != [Wrap::Repeat; 2]
    }

    pub fn with_wrap(mut self, u: Wrap, v: Wrap) -> Self {
        self.wrap = [u, v];
        self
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
    #[cfg(feature = "buckets")]
    pub buckets: [Option<Texture>; 4],
    /// Additional resolution buckets 2 (`0..4`) and 3 (`4..8`) under `buckets-4`.
    #[cfg(feature = "buckets-4")]
    pub buckets_extra: [Option<Texture>; 8],
    pub entries: Vec<PbrMaterial>,
}

impl MaterialTable {
    pub fn new(base: Texture, entries: impl Into<Vec<PbrMaterial>>) -> Self {
        Self {
            base,
            normal: None,
            orm: None,
            emissive: None,
            #[cfg(feature = "buckets")]
            buckets: [const { None }; 4],
            #[cfg(feature = "buckets-4")]
            buckets_extra: [const { None }; 8],
            entries: entries.into(),
        }
    }

    /// Whether a material mirrors its maps or holds their edge. Pipelines have the code for
    /// it only then.
    pub fn wraps(&self) -> bool {
        self.entries.iter().any(PbrMaterial::wraps)
    }

    /// Configure the shared material sampler (e.g. anisotropy clamp or wrap mode).
    pub fn set_sampler(&mut self, device: &wgpu::Device, config: crate::SamplerConfig) {
        self.base.set_sampler(device, config);
    }

    /// Install a pre-created shared sampler across the table without creating a new GPU sampler.
    pub fn set_shared_sampler(&mut self, sampler: wgpu::Sampler) {
        self.base.set_shared_sampler(sampler);
    }

    /// Set the hardware anisotropy clamp (1..=16) on the shared material sampler.
    pub fn set_anisotropy(&mut self, device: &wgpu::Device, anisotropy: u16) {
        self.set_sampler(
            device,
            crate::SamplerConfig::default().with_anisotropy(anisotropy),
        );
    }

    pub fn validate(&self) -> Result<(), TextureError> {
        for (map, channels) in [
            (&self.normal, 2),
            (&self.orm, 3),
            #[cfg(feature = "buckets")]
            (&self.buckets[1], 2),
            #[cfg(feature = "buckets")]
            (&self.buckets[2], 3),
            #[cfg(feature = "buckets-4")]
            (&self.buckets_extra[1], 2),
            #[cfg(feature = "buckets-4")]
            (&self.buckets_extra[2], 3),
            #[cfg(feature = "buckets-4")]
            (&self.buckets_extra[5], 2),
            #[cfg(feature = "buckets-4")]
            (&self.buckets_extra[6], 3),
        ] {
            let Some(map) = map else { continue };
            let format = map.texture.format();
            if format.is_srgb() || format.components() < channels {
                return Err(TextureError::UnsupportedFormat(format));
            }
        }
        Ok(())
    }

    /// std430 uvec4 + vec4. One-based layers leave zero for no sample. Two
    /// high bits of the base word carry the alpha mode, one of normal the codec, two of
    /// ORM and of emissive how the maps go on along U and along V.
    pub fn pack(&self, entry: PbrMaterial) -> [u32; 8] {
        let layer = |slot: usize, id: Option<u32>| {
            let Some(i) = id else {
                return (0, false);
            };
            let primary = [
                Some(&self.base),
                self.normal.as_ref(),
                self.orm.as_ref(),
                self.emissive.as_ref(),
            ];
            #[cfg(feature = "buckets-4")]
            let (map, index) = {
                let bcode = (i >> 28) & 3;
                let idx = i & !(3 << 28);
                let tex = match bcode {
                    0 => primary[slot],
                    2 => self.buckets[slot].as_ref(),
                    1 => self.buckets_extra[slot].as_ref(),
                    _ => self.buckets_extra[4 + slot].as_ref(),
                };
                (tex, idx)
            };
            #[cfg(all(feature = "buckets", not(feature = "buckets-4")))]
            let (map, index) = if i & (1 << 29) != 0 {
                (self.buckets[slot].as_ref(), i ^ (1 << 29))
            } else {
                (primary[slot], i)
            };
            #[cfg(not(feature = "buckets"))]
            let (map, index) = (primary[slot], i);
            #[cfg(feature = "buckets")]
            if slot == 0 && index >> TILE_SHIFT != 0 {
                let shift = index >> TILE_SHIFT;
                let tile = index & 0x00ff_ffff;
                let valid = shift < (if cfg!(feature = "buckets-4") { 16 } else { 24 })
                    && tile < 0x00ff_ffff
                    && map.is_some_and(|m| {
                        let size = m.texture.size();
                        tile < (size.width >> shift) * (size.height >> shift)
                    });
                return (if valid { i + 1 } else { 0 }, false);
            }
            map.filter(|m| index < m.texture.depth_or_array_layers())
                .map_or((0, false), |m| {
                    (i + 1, m.texture.format().components() == 2)
                })
        };
        let (mode, cutoff) = match entry.alpha {
            AlphaMode::Opaque => (0, 0.),
            AlphaMode::Mask(cutoff) => (1, cutoff.clamp(0., 1.)),
            AlphaMode::Blend => (2, 0.),
            AlphaMode::Glass => (3, 0.),
        };
        let [wrap_u, wrap_v] = entry.wrap.map(|wrap| u32::from(wrap.code()) << 30);
        let (normal, xy) = layer(1, entry.normal_map);
        [
            layer(0, entry.base_map).0 | (mode << 30),
            normal | (u32::from(xy) << 31),
            layer(2, entry.orm_map).0 | wrap_u,
            layer(3, entry.emissive_map).0 | wrap_v,
            entry.normal_scale.to_bits(),
            entry.occlusion_strength.clamp(0., 1.).to_bits(),
            entry.opacity.clamp(0., 1.).to_bits(),
            {
                let glass_rgb565 = if mode == 3 {
                    let [r, g, b] = entry.diffuse_transmission.map(|c| {
                        if c.is_finite() {
                            c.clamp(0.0, 1.0)
                        } else {
                            0.0
                        }
                    });
                    let r5 = (r * 31.0 + 0.5) as u32;
                    let g6 = (g * 63.0 + 0.5) as u32;
                    let b5 = (b * 31.0 + 0.5) as u32;
                    (r5 << 11) | (g6 << 5) | b5
                } else {
                    0
                };
                #[cfg(feature = "parallax")]
                {
                    let low = if mode == 3 {
                        glass_rgb565
                    } else {
                        (cutoff.clamp(0., 1.) * 65535. + 0.5) as u32
                    };
                    let p = ((entry.parallax_scale.clamp(0., 0.25) * 4.0) * 65535. + 0.5) as u32;
                    (p << 16) | low
                }
                #[cfg(not(feature = "parallax"))]
                {
                    if mode == 3 {
                        // OR with +1.0f exponent (0x3f80_0000) so low-16 payload is strictly normal.
                        if glass_rgb565 != 0 {
                            0x3f80_0000 | glass_rgb565
                        } else {
                            0
                        }
                    } else {
                        cutoff.to_bits()
                    }
                }
            },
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
        const BLOCK: usize = 16;
        let (blocks, _) = dst.as_chunks_mut::<BLOCK>();
        for (((out, a), r), m) in blocks
            .iter_mut()
            .zip(ao.as_chunks::<BLOCK>().0)
            .zip(roughness.as_chunks::<BLOCK>().0)
            .zip(metallic.as_chunks::<BLOCK>().0)
        {
            // Interleave even/odd channels, then zip those pairs into pixels.
            // SAFETY: NEON is enabled. Loads read 16 bytes per plane and two
            // unaligned stores write disjoint 32-byte halves of `out`.
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use core::arch::aarch64::*;
                let a = vld1q_u8(a.as_ptr());
                let r = vld1q_u8(r.as_ptr());
                let m = vld1q_u8(m.as_ptr());
                let am = vzipq_u8(a, m);
                let rw = vzipq_u8(r, vdupq_n_u8(255));
                let dst = out.as_mut_ptr().cast::<u8>();
                vst1q_u8_x2(dst, vzipq_u8(am.0, rw.0));
                vst1q_u8_x2(dst.add(32), vzipq_u8(am.1, rw.1));
            }
            // SAFETY: SSE2 is enabled. Each input chunk is 16 readable bytes;
            // each 8-pixel output pair holds two disjoint unaligned 16-byte stores.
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
        blocks.len() * BLOCK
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

/// Pack four linear planes (`AO`, `Roughness`, `Metallic`, `Height`) into upload-ready
/// RGBA8 for native parallax occlusion mapping (`orm.a`) without temporary storage.
pub fn pack_ormh(
    dst: &mut [[u8; 4]],
    ao: &[u8],
    roughness: &[u8],
    metallic: &[u8],
    height: &[u8],
) -> Result<(), TextureError> {
    if [ao.len(), roughness.len(), metallic.len(), height.len()]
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
        const BLOCK: usize = 16;
        let (blocks, _) = dst.as_chunks_mut::<BLOCK>();
        for ((((out, a), r), m), h) in blocks
            .iter_mut()
            .zip(ao.as_chunks::<BLOCK>().0)
            .zip(roughness.as_chunks::<BLOCK>().0)
            .zip(metallic.as_chunks::<BLOCK>().0)
            .zip(height.as_chunks::<BLOCK>().0)
        {
            // SAFETY: NEON is enabled. Loads read 16 bytes per plane and two
            // unaligned stores write disjoint 32-byte halves of `out`.
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use core::arch::aarch64::*;
                let a = vld1q_u8(a.as_ptr());
                let r = vld1q_u8(r.as_ptr());
                let m = vld1q_u8(m.as_ptr());
                let h = vld1q_u8(h.as_ptr());
                let am = vzipq_u8(a, m);
                let rh = vzipq_u8(r, h);
                let dst = out.as_mut_ptr().cast::<u8>();
                vst1q_u8_x2(dst, vzipq_u8(am.0, rh.0));
                vst1q_u8_x2(dst.add(32), vzipq_u8(am.1, rh.1));
            }
            // SAFETY: SSE2 is enabled. Each input chunk is 16 readable bytes;
            // each 8-pixel output pair holds two disjoint unaligned 16-byte stores.
            #[cfg(target_arch = "x86_64")]
            unsafe {
                use core::arch::x86_64::*;
                let a = _mm_loadu_si128(a.as_ptr().cast());
                let r = _mm_loadu_si128(r.as_ptr().cast());
                let m = _mm_loadu_si128(m.as_ptr().cast());
                let h = _mm_loadu_si128(h.as_ptr().cast());
                let ar = [_mm_unpacklo_epi8(a, r), _mm_unpackhi_epi8(a, r)];
                let mh = [_mm_unpacklo_epi8(m, h), _mm_unpackhi_epi8(m, h)];
                for ((pair, ar), mh) in out.as_chunks_mut::<8>().0.iter_mut().zip(ar).zip(mh) {
                    _mm_storeu_si128(pair.as_mut_ptr().cast(), _mm_unpacklo_epi16(ar, mh));
                    _mm_storeu_si128(pair.as_mut_ptr().add(4).cast(), _mm_unpackhi_epi16(ar, mh));
                }
            }
        }
        blocks.len() * BLOCK
    };
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "sse2")
    )))]
    let start = 0;
    for i in start..dst.len() {
        dst[i] = [ao[i], roughness[i], metallic[i], height[i]];
    }
    Ok(())
}
