//! Direct queue writes; feature and adapter checks are shared with KTX2.
use super::*;
#[cfg(all(feature = "pbr", feature = "texture-encode-bc"))]
use crate::texture::{AlphaMode, mips::MapKind};
use crate::texture::{
    SamplerConfig, Texture, TextureError, TextureFormat as F, TextureLayout, TextureProfile,
};
use wgpu as w;

impl From<TextureProfile> for Profile {
    fn from(profile: TextureProfile) -> Self {
        match profile {
            TextureProfile::Bc => Self::Bc,
            TextureProfile::Astc => Self::Astc,
            TextureProfile::Etc2 => Self::Etc2,
            TextureProfile::Plain => Self::Plain,
        }
    }
}

impl ImageHeader {
    /// A suffix is a real smaller allocation, not a sampler LOD restriction.
    /// A BC mip whose logical dimensions aren't block-aligned cannot be a base.
    pub fn layout(self, first: u32) -> Result<TextureLayout, TextureError> {
        let slot = Slot::semantic(self.binding()).ok_or(TextureError::InvalidSize)?;
        let srgb = matches!(slot, Slot::Base | Slot::Emissive);
        let codec = self.codec().ok_or(TextureError::InvalidSize)?;
        let format = match self.profile().ok_or(TextureError::InvalidSize)? {
            Profile::Bc => match (codec, slot) {
                (ImageCodec::Bc1, Slot::Base | Slot::Emissive) => F::Bc1RgbaUnormSrgb,
                (ImageCodec::Bc1, Slot::Normal | Slot::Orm) => F::Bc1RgbaUnorm,
                (ImageCodec::Bc4, Slot::Base | Slot::Normal | Slot::Orm | Slot::Emissive) => {
                    F::Bc4RUnorm
                }
                (_, Slot::Base | Slot::Emissive) => F::Bc7RgbaUnormSrgb,
                (_, Slot::Normal) => F::Bc5RgUnorm,
                (_, Slot::Orm) => F::Bc7RgbaUnorm,
                (_, Slot::Environment) => F::Bc6hRgbUfloat,
            },
            _ if slot == Slot::Environment => F::Rgba16Float,
            Profile::Plain if srgb => F::Rgba8UnormSrgb,
            Profile::Plain => F::Rgba8Unorm,
            Profile::Etc2 if srgb => F::Etc2Rgba8UnormSrgb,
            Profile::Etc2 => F::Etc2Rgba8Unorm,
            Profile::Astc => F::Astc {
                block: w::AstcBlock::B4x4,
                channel: if srgb {
                    w::AstcChannel::UnormSrgb
                } else {
                    w::AstcChannel::Unorm
                },
            },
        };
        if first >= self.mip_count() {
            return Err(TextureError::InvalidMipCount);
        }
        Ok(TextureLayout {
            size: w::Extent3d {
                width: self.width >> first,
                height: self.height >> first,
                depth_or_array_layers: self.layers,
            },
            format,
            mip_count: self.mip_count() - first,
        })
    }
}

/// Options controlling synchronous baked material array uploads (`first_mip` suffix
/// drop for VRAM capping and custom hardware sampler configuration).
#[derive(Clone, Copy, Debug, Default)]
pub struct MaterialUploadOptions {
    /// First mip level to upload (`0` = full resolution, `1` = half resolution, etc.).
    /// Clamped per-array to the finest valid block-aligned mip.
    pub first_mip: u32,
    pub sampler: SamplerConfig,
    /// Optional default POM parallax depth scale applied to uploaded materials
    /// (defaults to `0.0`; requires `vela/parallax` and height packed in `orm.a`
    /// via `vela-bake --preserve-orm-height`).
    pub default_parallax_scale: f32,
}

/// One runtime texture layer to append when uploading a baked asset's material
/// arrays. `levels` must hold every mip largest-first for that single layer.
#[cfg(feature = "pbr")]
#[derive(Clone, Copy, Debug)]
pub struct ExtraLayer<'a> {
    pub slot: Slot,
    pub layout: TextureLayout,
    pub levels: &'a [&'a [u8]],
}

#[cfg(feature = "pbr")]
impl<'a> ExtraLayer<'a> {
    pub fn new(slot: Slot, width: u32, height: u32, format: F, levels: &'a [&'a [u8]]) -> Self {
        Self {
            slot,
            layout: TextureLayout {
                size: w::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                format,
                mip_count: u32::try_from(levels.len()).unwrap_or(u32::MAX),
            },
            levels,
        }
    }
}

/// Owned runtime texture layer encoded from RGBA8 (with auto-generated mip chain)
/// that borrows into [`ExtraLayer`] for `upload_materials_with_extra`.
#[cfg(all(feature = "pbr", feature = "texture-encode-bc"))]
#[derive(Clone, Debug)]
pub struct OwnedExtraLayer {
    pub slot: Slot,
    pub layout: TextureLayout,
    pub mips: Vec<Vec<u8>>,
}

#[cfg(all(feature = "pbr", feature = "texture-encode-bc"))]
impl OwnedExtraLayer {
    /// Auto-generate a full mip chain from `rgba8` (sRGB-aware for Base/Emissive,
    /// renormalised for Normal) and SIMD-encode every mip into `format`
    /// (BC1/BC4/BC5/BC7/RGBA8/RG8/R8).
    ///
    /// Like [`crate::texture::PbrMaterial::default`], this takes the material for
    /// opaque: the alpha of a base map never touches its colour. Give the alpha
    /// mode of a blended or cut-out one to [`Self::from_rgba8_with_alpha`].
    pub fn from_rgba8(
        slot: Slot,
        width: u32,
        height: u32,
        format: F,
        rgba8: &[u8],
    ) -> Result<Self, TextureError> {
        Self::from_rgba8_with_alpha(slot, width, height, format, rgba8, AlphaMode::Opaque)
    }

    /// What the bytes of a map in `slot` mean once stored as `format`. Only the
    /// base map has an alpha the material reads. Two-channel normals lose B, so
    /// it is not read either and the input may hold anything there.
    pub fn map_kind(slot: Slot, format: F, alpha: AlphaMode) -> MapKind {
        let srgb = format.is_srgb();
        match slot {
            Slot::Base => MapKind::Color { srgb, alpha },
            Slot::Normal => MapKind::Normal {
                stored_z: format.components() > 2,
            },
            _ if srgb => MapKind::Color {
                srgb,
                alpha: AlphaMode::Opaque,
            },
            _ => MapKind::Orm { energy: false },
        }
    }

    /// [`Self::from_rgba8`] for a material with `alpha`. `Blend` and `Mask` weight
    /// the colour of a base map by its alpha, so hidden texels do not leak into
    /// visible ones. `Mask` also keeps at least the share of texels that pass the cutoff
    /// on every mip; divide the cutoff by the material's `opacity`. For a layer
    /// that materials with different modes or cutoffs share, pass `Blend`.
    pub fn from_rgba8_with_alpha(
        slot: Slot,
        width: u32,
        height: u32,
        format: F,
        rgba8: &[u8],
        alpha: AlphaMode,
    ) -> Result<Self, TextureError> {
        let kind = Self::map_kind(slot, format, alpha);
        let raw_mips = crate::texture::mips::generate_mips(width, height, rgba8, kind)?;
        let mut mips = Vec::with_capacity(raw_mips.len());
        let mut mw = width;
        let mut mh = height;
        for raw in &raw_mips {
            mips.push(crate::texture::encode::encode_rgba8_to_format(
                format, mw, mh, raw,
            )?);
            mw = (mw >> 1).max(1);
            mh = (mh >> 1).max(1);
        }
        let mip_count = u32::try_from(mips.len()).map_err(|_| TextureError::InvalidMipCount)?;
        Ok(Self {
            slot,
            layout: TextureLayout {
                size: w::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                format,
                mip_count,
            },
            mips,
        })
    }

    pub fn level_slices(&self) -> Vec<&[u8]> {
        self.mips.iter().map(Vec::as_slice).collect()
    }

    pub fn as_extra<'a>(&self, slices: &'a [&'a [u8]]) -> ExtraLayer<'a> {
        ExtraLayer {
            slot: self.slot,
            layout: self.layout,
            levels: slices,
        }
    }
}

impl Image<'_> {
    pub fn upload(&self, device: &w::Device, queue: &w::Queue) -> Result<Texture, TextureError> {
        self.upload_with_options(device, queue, MaterialUploadOptions::default())
    }

    /// Upload starting from `options.first_mip` (dropping finer mips to reduce VRAM)
    /// and configuring the texture sampler via `options.sampler`.
    pub fn upload_with_options(
        &self,
        device: &w::Device,
        queue: &w::Queue,
        options: MaterialUploadOptions,
    ) -> Result<Texture, TextureError> {
        let sampler = options.sampler.create(device);
        self.upload_with_sampler(device, queue, options.first_mip, sampler)
    }

    /// Upload with an explicit `first_mip` drop and a caller-supplied shared `w::Sampler`
    /// (zero discarded temporary samplers).
    pub fn upload_with_sampler(
        &self,
        device: &w::Device,
        queue: &w::Queue,
        first_mip: u32,
        sampler: w::Sampler,
    ) -> Result<Texture, TextureError> {
        let mut first = first_mip.min(self.header.mip_count().saturating_sub(1));
        while first > 0 {
            if let Ok(layout) = self.header.layout(first)
                && layout.level(0).is_ok()
            {
                break;
            }
            first -= 1;
        }
        let layout = self.header.layout(first)?;
        Texture::upload_with_sampler(
            device,
            queue,
            layout,
            &self.levels[first as usize..],
            sampler,
        )
    }

    /// Upload this baked array plus additional per-layer mip chains directly
    /// into one GPU texture without copying the baked layers on the CPU.
    pub fn upload_with_extra(
        &self,
        device: &w::Device,
        queue: &w::Queue,
        extra: &[&[&[u8]]],
    ) -> Result<Texture, TextureError> {
        Texture::upload_with_extra(device, queue, self.header.layout(0)?, &self.levels, extra)
    }
}

#[cfg(feature = "pbr")]
pub fn scalar_binding(device: &w::Device) -> Result<Texture, TextureError> {
    scalar_binding_with_sampler(device, SamplerConfig::default().create(device))
}

#[cfg(feature = "pbr")]
pub fn scalar_binding_with_sampler(
    device: &w::Device,
    sampler: w::Sampler,
) -> Result<Texture, TextureError> {
    // No record samples this binding. WebGPU initializes unused texels to zero.
    let (width, format) = if crate::texture::formats::enabled(F::Rgba8Unorm) {
        (1, F::Rgba8Unorm)
    } else {
        (4, F::Bc7RgbaUnorm)
    };
    Texture::allocate_with_shared_sampler(
        device,
        TextureLayout {
            size: w::Extent3d {
                width,
                height: width,
                depth_or_array_layers: 1,
            },
            format,
            mip_count: 1,
        },
        sampler,
    )
}

#[cfg(feature = "pbr")]
impl<N, I> AssetData<N, I> {
    pub fn material_table(
        &self,
        mut resolve: impl FnMut(usize) -> Result<Option<Texture>, TextureError>,
        fallback: impl FnOnce() -> Result<Texture, TextureError>,
    ) -> Result<crate::texture::MaterialTable, TextureError> {
        use crate::texture::{AlphaMode, MaterialTable, PbrMaterial, Wrap};
        let base = resolve(0)?;
        let has_base = base.is_some();
        let entries: Vec<_> = self
            .materials
            .iter()
            .map(|s| {
                let [base_map, normal_map, orm_map, emissive_map] =
                    s.maps.map(|id| id.checked_sub(1));
                PbrMaterial {
                    base_map: base_map.filter(|id| has_base || id & BUCKET_MASK != 0),
                    normal_map,
                    orm_map,
                    emissive_map,
                    normal_scale: s.normal_scale,
                    occlusion_strength: s.occlusion_strength,
                    opacity: s.base[3],
                    alpha: match s.alpha {
                        1 => AlphaMode::Mask(s.cutoff),
                        2 => AlphaMode::Blend,
                        3 => AlphaMode::Glass,
                        _ => AlphaMode::Opaque,
                    },
                    parallax_scale: 0.,
                    wrap: s.wrap.map(|code| Wrap::from_code(code).unwrap_or_default()),
                    ..Default::default()
                }
            })
            .collect();
        let mut table = MaterialTable::new(
            match base {
                Some(texture) => texture,
                None => fallback()?,
            },
            entries,
        );
        table.normal = resolve(1)?;
        table.orm = resolve(2)?;
        table.emissive = resolve(3)?;
        #[cfg(feature = "texture-buckets")]
        for (i, bucket) in table.buckets.iter_mut().enumerate() {
            *bucket = resolve(i + 5)?;
        }
        #[cfg(feature = "texture-buckets-4")]
        for i in 0..4 {
            table.buckets_extra[i] = resolve(i + 10)?;
            table.buckets_extra[4 + i] = resolve(i + 15)?;
        }
        Ok(table)
    }
}

impl Asset<'_> {
    /// Inspect the primary and (with `texture-buckets`) secondary resolution
    /// layouts already occupied for a material slot.
    pub fn slot_layouts(&self, slot: Slot) -> Result<[Option<TextureLayout>; 2], TextureError> {
        if slot == Slot::Environment {
            return Err(TextureError::InvalidSize);
        }
        let primary = self.images[slot as usize]
            .as_ref()
            .map(|i| i.header.layout(0))
            .transpose()?;
        #[cfg(feature = "texture-buckets")]
        let secondary = self.images[slot as usize + 5]
            .as_ref()
            .map(|i| i.header.layout(0))
            .transpose()?;
        #[cfg(not(feature = "texture-buckets"))]
        let secondary = None;
        Ok([primary, secondary])
    }

    /// Inspect all occupied resolution bucket layouts (`[bucket0, bucket1, bucket2, bucket3]`)
    /// for a material slot across both 2-bucket (`texture-buckets`) and 4-bucket (`texture-buckets-4`) layouts.
    pub fn slot_bucket_layouts(
        &self,
        slot: Slot,
    ) -> Result<[Option<TextureLayout>; 4], TextureError> {
        if slot == Slot::Environment {
            return Err(TextureError::InvalidSize);
        }
        let base = slot as usize;
        let read = |idx: usize| -> Result<Option<TextureLayout>, TextureError> {
            self.images[idx]
                .as_ref()
                .map(|i| i.header.layout(0))
                .transpose()
        };
        let b0 = read(base)?;
        #[cfg(feature = "texture-buckets")]
        let b1 = read(base + 5)?;
        #[cfg(not(feature = "texture-buckets"))]
        let b1 = None;
        #[cfg(feature = "texture-buckets-4")]
        let (b2, b3) = (read(base + 10)?, read(base + 15)?);
        #[cfg(not(feature = "texture-buckets-4"))]
        let (b2, b3) = (None, None);
        Ok([b0, b1, b2, b3])
    }

    /// Feature-aware zero-allocation iterator yielding `(binding, TextureLayout)` for every
    /// occupied resolution bucket of `slot` (1, 2, or 4 buckets depending on enabled features).
    pub fn slot_layout_entries(&self, slot: Slot) -> Result<SlotLayoutEntries, TextureError> {
        slot_layout_entries_for(&self.images, slot, |img| &img.header)
    }

    #[cfg(feature = "pbr")]
    pub fn upload_materials(
        &self,
        device: &w::Device,
        queue: &w::Queue,
    ) -> Result<crate::texture::MaterialTable, TextureError> {
        self.upload_materials_with_options(device, queue, MaterialUploadOptions::default())
    }

    /// Upload all baked material arrays with custom `first_mip` VRAM drop and sampler config.
    /// Creates a single GPU sampler and shares it across all uploaded slots (zero discarded samplers).
    #[cfg(feature = "pbr")]
    pub fn upload_materials_with_options(
        &self,
        device: &w::Device,
        queue: &w::Queue,
        options: MaterialUploadOptions,
    ) -> Result<crate::texture::MaterialTable, TextureError> {
        let shared = options.sampler.create(device);
        self.upload_materials_with_shared_sampler(device, queue, options, shared)
    }

    /// Upload all baked material arrays reusing a cached `w::Sampler` from `samplers` across assets.
    #[cfg(feature = "pbr")]
    pub fn upload_materials_with_cache(
        &self,
        device: &w::Device,
        queue: &w::Queue,
        options: MaterialUploadOptions,
        samplers: &mut crate::texture::SamplerCache,
    ) -> Result<crate::texture::MaterialTable, TextureError> {
        let shared = samplers.get_or_create(device, options.sampler);
        self.upload_materials_with_shared_sampler(device, queue, options, shared)
    }

    #[cfg(feature = "pbr")]
    pub fn upload_materials_with_shared_sampler(
        &self,
        device: &w::Device,
        queue: &w::Queue,
        options: MaterialUploadOptions,
        sampler: w::Sampler,
    ) -> Result<crate::texture::MaterialTable, TextureError> {
        let mut table = self.material_table(
            |index| {
                self.images[index]
                    .as_ref()
                    .map(|i| {
                        i.upload_with_sampler(device, queue, options.first_mip, sampler.clone())
                    })
                    .transpose()
            },
            || scalar_binding_with_sampler(device, sampler.clone()),
        )?;
        if options.default_parallax_scale > 0. {
            for m in &mut table.entries {
                if m.orm_map.is_some() {
                    m.parallax_scale = options.default_parallax_scale;
                }
            }
        }
        Ok(table)
    }

    /// Upload all baked material arrays and append runtime layers directly into
    /// matching primary or secondary resolution buckets without copying existing
    /// baked mip payloads. Returns the table and one bucket-aware map ID per
    /// entry in `extra`, ready for [`crate::texture::PbrMaterial`].
    #[cfg(feature = "pbr")]
    pub fn upload_materials_with_extra(
        &self,
        device: &w::Device,
        queue: &w::Queue,
        extra: &[ExtraLayer<'_>],
    ) -> Result<(crate::texture::MaterialTable, Vec<u32>), TextureError> {
        let mut existing: [Option<TextureLayout>; IMAGE_SLOTS] = [None; IMAGE_SLOTS];
        let mut base_counts = [0u32; IMAGE_SLOTS];
        for (i, img) in self.images.iter().enumerate() {
            if let Some(img) = img {
                existing[i] = Some(img.header.layout(0)?);
                base_counts[i] = img.header.layers;
            }
        }
        let plan = plan_extra_layers(device, &existing, &base_counts, extra)?;
        let shared_sampler = SamplerConfig::default().create(device);
        let mut table = self.material_table(
            |index| {
                if let Some(img) = &self.images[index] {
                    if plan.per_binding[index].is_empty() {
                        img.upload_with_sampler(device, queue, 0, shared_sampler.clone())
                            .map(Some)
                    } else {
                        img.upload_with_extra(device, queue, &plan.per_binding[index])
                            .map(Some)
                    }
                } else if let Some(layout) = plan.planned[index] {
                    Texture::upload_per_layer(device, queue, layout, &plan.per_binding[index])
                        .map(Some)
                } else {
                    Ok(None)
                }
            },
            || scalar_binding_with_sampler(device, shared_sampler.clone()),
        )?;
        table.set_shared_sampler(shared_sampler);
        Ok((table, plan.ids))
    }

    #[cfg(feature = "ibl")]
    pub fn upload_environment(
        &self,
        renderer: &mut crate::lighting::gpu::LitRenderer,
        queue: &w::Queue,
    ) -> Result<bool, TextureError> {
        let image = self.images[Slot::Environment as usize].as_ref();
        upload_environment(renderer, queue, image, self.diffuse.as_ref())
    }

    /// The environment of the asset, for a scene with several: see
    /// `LitRenderer::set_environments`. `None`: it has none.
    #[cfg(feature = "ibl")]
    pub fn environment(
        &self,
    ) -> Result<Option<crate::lighting::gpu_ibl::EnvironmentData<'_>>, TextureError> {
        self.images[Slot::Environment as usize]
            .as_ref()
            .map(|image| environment_data(image, self.diffuse.as_ref()))
            .transpose()
    }
}

/// Environment of an asset, to be written into a place of `LitRenderer::environment`. Levels of
/// `image` are borrowed.
#[cfg(feature = "ibl")]
pub fn environment_data<'a>(
    image: &'a Image<'_>,
    diffuse: Option<&'a [[f32; 4]; 9]>,
) -> Result<crate::lighting::gpu_ibl::EnvironmentData<'a>, TextureError> {
    let layout = image.header.layout(0)?;
    if layout.size.depth_or_array_layers != 6 || layout.size.width != layout.size.height {
        return Err(TextureError::InvalidSize);
    }
    Ok(crate::lighting::gpu_ibl::EnvironmentData {
        layout: crate::lighting::gpu_ibl::EnvironmentLayout {
            size: layout.size.width,
            format: layout.format,
            mips: layout.mip_count,
        },
        levels: &image.levels,
        diffuse: diffuse.ok_or(TextureError::InvalidSize)?,
    })
}

/// `false` without an image: the asset has no environment.
#[cfg(feature = "ibl")]
pub fn upload_environment(
    renderer: &mut crate::lighting::gpu::LitRenderer,
    queue: &w::Queue,
    image: Option<&Image<'_>>,
    diffuse: Option<&[[f32; 4]; 9]>,
) -> Result<bool, TextureError> {
    let Some(image) = image else {
        return Ok(false);
    };
    let texture = image.upload(&renderer.device, queue)?;
    let diffuse = diffuse.ok_or(TextureError::InvalidSize)?;
    install_environment(renderer, queue, &texture, diffuse);
    renderer.environment.owned = true;
    Ok(true)
}

/// Draw the whole scene with the cube in `texture`.
#[cfg(feature = "ibl")]
pub fn install_environment(
    renderer: &mut crate::lighting::gpu::LitRenderer,
    queue: &w::Queue,
    texture: &Texture,
    sh: &[[f32; 4]; 9],
) {
    use crate::lighting::gpu_ibl::Environment;
    let mut environment = Environment::over(&renderer.device, &texture.texture);
    environment.set_diffuse(queue, 0, sh);
    renderer.install_environment(environment);
}

/// Build a combined array texture containing `resident` baked layers (GPU-copied
/// without host re-upload when present) followed by `extra` runtime layers.
#[cfg(all(feature = "pbr", feature = "texture-streaming"))]
pub fn combine_resident_with_extra(
    device: &w::Device,
    queue: &w::Queue,
    resident: Option<(&Texture, u32)>,
    base_layers: u32,
    full_layout: TextureLayout,
    extra: &[&[&[u8]]],
) -> Result<Texture, TextureError> {
    let added = u32::try_from(extra.len()).map_err(|_| TextureError::InvalidSize)?;
    let total_layers = base_layers
        .checked_add(added)
        .ok_or(TextureError::InvalidSize)?;
    let (first_mip, width, height, mip_count, format) = if let Some((tex, first)) = resident {
        let sz = tex.texture.size();
        (
            first,
            sz.width,
            sz.height,
            tex.texture.mip_level_count(),
            tex.texture.format(),
        )
    } else {
        (
            0,
            full_layout.size.width,
            full_layout.size.height,
            full_layout.mip_count,
            full_layout.format,
        )
    };
    let combined_layout = TextureLayout {
        size: w::Extent3d {
            width,
            height,
            depth_or_array_layers: total_layers,
        },
        format,
        mip_count,
    };
    let combined = match resident {
        Some((tex, _)) => {
            Texture::allocate_with_shared_sampler(device, combined_layout, tex.sampler.clone())?
        }
        None => Texture::allocate(device, combined_layout)?,
    };
    if let Some((tex, _)) = resident {
        let mut encoder = device.create_command_encoder(&w::CommandEncoderDescriptor {
            label: Some("vela residency extra copy"),
        });
        let copy_layers = tex.texture.depth_or_array_layers().min(base_layers);
        for mip in 0..mip_count {
            let level = combined_layout.level(mip)?;
            let extent = w::Extent3d {
                depth_or_array_layers: copy_layers,
                ..level.physical
            };
            encoder.copy_texture_to_texture(
                w::TexelCopyTextureInfo {
                    texture: &tex.texture,
                    mip_level: mip,
                    origin: w::Origin3d::ZERO,
                    aspect: w::TextureAspect::All,
                },
                w::TexelCopyTextureInfo {
                    texture: &combined.texture,
                    mip_level: mip,
                    origin: w::Origin3d::ZERO,
                    aspect: w::TextureAspect::All,
                },
                extent,
            );
        }
        queue.submit([encoder.finish()]);
    }
    let start = first_mip as usize;
    for (idx, levels) in extra.iter().enumerate() {
        let layer = base_layers + idx as u32;
        for mip in 0..mip_count {
            let Some(bytes) = levels.get(start + mip as usize) else {
                return Err(TextureError::InvalidMipCount);
            };
            let level = combined_layout.level(mip)?;
            let expected = u64::from(level.bytes_per_row) * u64::from(level.rows_per_image);
            if bytes.len() as u64 != expected {
                return Err(TextureError::InvalidSize);
            }
            let extent = w::Extent3d {
                depth_or_array_layers: 1,
                ..level.physical
            };
            queue.write_texture(
                w::TexelCopyTextureInfo {
                    texture: &combined.texture,
                    mip_level: mip,
                    origin: w::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
                    aspect: w::TextureAspect::All,
                },
                bytes,
                w::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(level.bytes_per_row),
                    rows_per_image: Some(level.rows_per_image),
                },
                extent,
            );
        }
    }
    Ok(combined)
}

#[cfg(feature = "pbr")]
pub struct ExtraPlan<'a> {
    pub planned: [Option<TextureLayout>; IMAGE_SLOTS],
    pub per_binding: [Vec<&'a [&'a [u8]]>; IMAGE_SLOTS],
    pub ids: Vec<u32>,
}

/// Validate `extra` layers and assign each to a matching or empty slot/bucket.
#[cfg(feature = "pbr")]
pub fn plan_extra_layers<'a>(
    device: &w::Device,
    existing: &[Option<TextureLayout>; IMAGE_SLOTS],
    base_counts: &[u32; IMAGE_SLOTS],
    extra: &[ExtraLayer<'a>],
) -> Result<ExtraPlan<'a>, TextureError> {
    let mut planned: [Option<TextureLayout>; IMAGE_SLOTS] = [None; IMAGE_SLOTS];
    let mut counts = [0usize; IMAGE_SLOTS];
    let mut assignments = Vec::with_capacity(extra.len());
    let mut ids = Vec::with_capacity(extra.len());
    let max_layers = device.limits().max_texture_array_layers;
    let same_shape = |a: TextureLayout, b: TextureLayout| {
        a.size.width == b.size.width
            && a.size.height == b.size.height
            && a.format == b.format
            && a.mip_count == b.mip_count
    };
    for layer in extra {
        if layer.slot == Slot::Environment || layer.layout.size.depth_or_array_layers != 1 {
            return Err(TextureError::InvalidSize);
        }
        let fmt = layer.layout.format;
        if matches!(layer.slot, Slot::Normal | Slot::Orm) {
            let min_channels = if layer.slot == Slot::Normal { 2 } else { 3 };
            if fmt.is_srgb() || fmt.components() < min_channels {
                return Err(TextureError::UnsupportedFormat(fmt));
            }
        }
        if !device.features().contains(fmt.required_features()) {
            return Err(TextureError::UnsupportedFormat(fmt));
        }
        if layer.levels.len() != layer.layout.mip_count as usize {
            return Err(TextureError::InvalidMipCount);
        }
        for (mip, data) in (0..layer.layout.mip_count).zip(layer.levels) {
            layer.layout.level(mip)?.check(data.len() as u64)?;
        }
        let base_slot = layer.slot as usize;
        let candidates = slot_bindings(base_slot);
        let mut chosen = candidates.into_iter().find(|&b| {
            existing[b]
                .or(planned[b])
                .is_some_and(|l| same_shape(l, layer.layout))
        });
        if chosen.is_none() {
            chosen = candidates
                .into_iter()
                .find(|&b| existing[b].is_none() && planned[b].is_none());
            if let Some(b) = chosen {
                planned[b] = Some(layer.layout);
            }
        }
        let binding = match chosen {
            Some(b) => b,
            None => {
                let format_mismatch = candidates.into_iter().any(|b| {
                    existing[b].or(planned[b]).is_some_and(|l| {
                        l.size.width == layer.layout.size.width
                            && l.size.height == layer.layout.size.height
                            && l.format != layer.layout.format
                    })
                });
                return Err(if format_mismatch {
                    TextureError::UnsupportedFormat(layer.layout.format)
                } else {
                    TextureError::InvalidSize
                });
            }
        };
        let added = u32::try_from(counts[binding]).map_err(|_| TextureError::InvalidSize)?;
        let layer_index = base_counts[binding]
            .checked_add(added)
            .filter(|&i| i < BUCKET_LIMIT && i < max_layers)
            .ok_or(TextureError::InvalidSize)?;
        counts[binding] += 1;
        assignments.push((binding, layer.levels));
        ids.push(encode_binding_layer(binding, layer_index));
    }
    let mut per_binding: [Vec<&'a [&'a [u8]]>; IMAGE_SLOTS] =
        std::array::from_fn(|i| Vec::with_capacity(counts[i]));
    for (binding, levels) in assignments {
        per_binding[binding].push(levels);
    }
    Ok(ExtraPlan {
        planned,
        per_binding,
        ids,
    })
}

/// Zero-allocation stack iterator of occupied `(binding, TextureLayout)` entries for a [`Slot`].
#[derive(Clone, Copy, Debug)]
pub struct SlotLayoutEntries {
    pub items: [Option<(usize, TextureLayout)>; 4],
    pub index: usize,
    pub len: usize,
}

impl Iterator for SlotLayoutEntries {
    type Item = (usize, TextureLayout);
    fn next(&mut self) -> Option<Self::Item> {
        while self.index < self.len {
            let item = self.items[self.index];
            self.index += 1;
            if item.is_some() {
                return item;
            }
        }
        None
    }
}

pub fn slot_layout_entries_for<I>(
    images: &[Option<I>],
    slot: Slot,
    header_of: impl Fn(&I) -> &ImageHeader,
) -> Result<SlotLayoutEntries, TextureError> {
    if slot == Slot::Environment {
        return Err(TextureError::InvalidSize);
    }
    let bindings = slot_bindings(slot as usize);
    let mut items = [None; 4];
    let mut len = 0usize;
    for binding in bindings {
        if let Some(Some(img)) = images.get(binding) {
            items[len] = Some((binding, header_of(img).layout(0)?));
            len += 1;
        }
    }
    Ok(SlotLayoutEntries {
        items,
        index: 0,
        len,
    })
}

#[cfg(feature = "asset-cache")]
impl super::cache::SharedImage {
    /// All levels, borrowed for an upload. Fails while some are still on disk.
    pub fn image(&self) -> Result<Image<'_>, TextureError> {
        let mut levels = Vec::with_capacity(self.levels.len());
        for mip in 0..self.levels.len() {
            levels.push(self.level(mip).ok_or(TextureError::InvalidSize)?);
        }
        Ok(Image {
            header: self.header,
            levels,
        })
    }
}

#[cfg(feature = "asset-cache")]
impl super::cache::CachedAsset {
    /// Upload every material array at once, like [`Asset::upload_materials`]. The asset owns
    /// its bytes, so it can do this again on another device. To spread uploads over frames
    /// within a budget, use [`super::residency::ResidencyManager`].
    #[cfg(feature = "pbr")]
    pub fn upload_materials(
        &self,
        device: &w::Device,
        queue: &w::Queue,
    ) -> Result<crate::texture::MaterialTable, TextureError> {
        let sampler = SamplerConfig::default().create(device);
        self.material_table(
            |index| {
                let Some(image) = &self.images[index] else {
                    return Ok(None);
                };
                image
                    .image()?
                    .upload_with_sampler(device, queue, 0, sampler.clone())
                    .map(Some)
            },
            || scalar_binding_with_sampler(device, sampler.clone()),
        )
    }

    /// Install the environment of the asset. `false`: it has none.
    #[cfg(feature = "ibl")]
    pub fn upload_environment(
        &self,
        renderer: &mut crate::lighting::gpu::LitRenderer,
        queue: &w::Queue,
    ) -> Result<bool, TextureError> {
        let image = self.images[Slot::Environment as usize].as_ref();
        let image = image.map(|image| image.image()).transpose()?;
        upload_environment(renderer, queue, image.as_ref(), self.diffuse.as_ref())
    }

    /// Feature-aware zero-allocation iterator yielding `(binding, TextureLayout)` for every
    /// occupied resolution bucket of `slot` on a [`super::cache::CachedAsset`].
    pub fn slot_layout_entries(&self, slot: Slot) -> Result<SlotLayoutEntries, TextureError> {
        slot_layout_entries_for(&self.images, slot, |img| &img.header)
    }
}
