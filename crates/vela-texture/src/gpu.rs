//! Queue writes accept tight block rows; no CPU repacking or 256-byte padding.
use crate::{MipLayout, TextureError, TextureLayout};
use wgpu as w;

/// Configurable material/array sampler descriptor. Defaults to trilinear filtering
/// with `8x` hardware anisotropic filtering and repeat addressing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerConfig {
    pub address_mode_u: w::AddressMode,
    pub address_mode_v: w::AddressMode,
    pub mag_filter: w::FilterMode,
    pub min_filter: w::FilterMode,
    pub mipmap_filter: w::MipmapFilterMode,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub anisotropy_clamp: u16,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            address_mode_u: w::AddressMode::Repeat,
            address_mode_v: w::AddressMode::Repeat,
            mag_filter: w::FilterMode::Linear,
            min_filter: w::FilterMode::Linear,
            mipmap_filter: w::MipmapFilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            anisotropy_clamp: 8,
        }
    }
}

impl SamplerConfig {
    pub fn with_anisotropy(mut self, clamp: u16) -> Self {
        self.anisotropy_clamp = clamp.clamp(1, 16);
        self
    }

    pub fn with_address_mode(mut self, mode: w::AddressMode) -> Self {
        self.address_mode_u = mode;
        self.address_mode_v = mode;
        self
    }

    pub fn effective_anisotropy(self) -> u16 {
        if self.mag_filter == w::FilterMode::Linear
            && self.min_filter == w::FilterMode::Linear
            && self.mipmap_filter == w::MipmapFilterMode::Linear
        {
            self.anisotropy_clamp.clamp(1, 16)
        } else {
            1
        }
    }

    pub fn key(self) -> SamplerKey {
        let canon = |v: f32| {
            if v == 0.0 {
                0.0_f32.to_bits()
            } else {
                v.to_bits()
            }
        };
        SamplerKey {
            address_mode_u: self.address_mode_u,
            address_mode_v: self.address_mode_v,
            mag_filter: self.mag_filter,
            min_filter: self.min_filter,
            mipmap_filter: self.mipmap_filter,
            lod_min_bits: canon(self.lod_min_clamp),
            lod_max_bits: canon(self.lod_max_clamp),
            anisotropy_clamp: self.effective_anisotropy(),
        }
    }

    pub fn create(&self, device: &w::Device) -> w::Sampler {
        let aniso = if self.mag_filter == w::FilterMode::Linear
            && self.min_filter == w::FilterMode::Linear
            && self.mipmap_filter == w::MipmapFilterMode::Linear
        {
            self.anisotropy_clamp.clamp(1, 16)
        } else {
            1
        };
        device.create_sampler(&w::SamplerDescriptor {
            address_mode_u: self.address_mode_u,
            address_mode_v: self.address_mode_v,
            mag_filter: self.mag_filter,
            min_filter: self.min_filter,
            mipmap_filter: self.mipmap_filter,
            lod_min_clamp: self.lod_min_clamp,
            lod_max_clamp: self.lod_max_clamp,
            anisotropy_clamp: aniso,
            ..Default::default()
        })
    }
}

/// Bit-exact cache key for [`SamplerConfig`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerKey {
    pub address_mode_u: w::AddressMode,
    pub address_mode_v: w::AddressMode,
    pub mag_filter: w::FilterMode,
    pub min_filter: w::FilterMode,
    pub mipmap_filter: w::MipmapFilterMode,
    pub lod_min_bits: u32,
    pub lod_max_bits: u32,
    pub anisotropy_clamp: u16,
}

/// Lightweight deduplicating cache of GPU [`w::Sampler`] handles keyed by [`SamplerConfig`].
/// Avoids creating redundant samplers when loading many textures or multiple `.vela` assets.
#[derive(Default, Debug)]
pub struct SamplerCache {
    pub entries: Vec<(SamplerKey, w::Sampler)>,
}

impl SamplerCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return a cached `w::Sampler` matching `config`, creating it once on first miss.
    pub fn get_or_create(&mut self, device: &w::Device, config: SamplerConfig) -> w::Sampler {
        let key = config.key();
        if let Some((_, existing)) = self.entries.iter().find(|(k, _)| *k == key) {
            return existing.clone();
        }
        let sampler = config.create(device);
        self.entries.push((key, sampler.clone()));
        sampler
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Opt-in configuration for [`Texture::allocate_renderable`].
#[cfg(feature = "render-target")]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RenderableArrayOptions {
    /// Optional sampled `D2Array` view format when different from the storage attachment format
    /// (for example `Rgba8Unorm` storage rendered directly and sampled as `Rgba8UnormSrgb`).
    pub sampled_format: Option<w::TextureFormat>,
    /// Include `COPY_SRC` usage so rendered layers can be read back without enabling `copy-source`.
    pub copy_src: bool,
    /// Sampler configuration for the allocated texture array.
    pub sampler: SamplerConfig,
}

#[cfg(feature = "render-target")]
impl RenderableArrayOptions {
    pub fn with_sampled_format(mut self, format: w::TextureFormat) -> Self {
        self.sampled_format = Some(format);
        self
    }

    pub fn with_copy_src(mut self, copy_src: bool) -> Self {
        self.copy_src = copy_src;
        self
    }

    pub fn with_sampler(mut self, sampler: SamplerConfig) -> Self {
        self.sampler = sampler;
        self
    }
}

#[derive(Clone, Debug)]
pub struct Texture {
    pub texture: w::Texture,
    /// Always a D2Array, including single-image textures.
    pub view: w::TextureView,
    pub sampler: w::Sampler,
}

impl Texture {
    /// Upload precomputed levels from largest to smallest. Never generates mips.
    pub fn upload(
        device: &w::Device,
        queue: &w::Queue,
        layout: TextureLayout,
        levels: &[impl AsRef<[u8]>],
    ) -> Result<Self, TextureError> {
        Self::upload_with_sampler(
            device,
            queue,
            layout,
            levels,
            SamplerConfig::default().create(device),
        )
    }

    /// Upload precomputed levels directly with a caller-provided (optionally shared) `w::Sampler`,
    /// avoiding allocating and discarding a temporary default sampler.
    pub fn upload_with_sampler(
        device: &w::Device,
        queue: &w::Queue,
        layout: TextureLayout,
        levels: &[impl AsRef<[u8]>],
        sampler: w::Sampler,
    ) -> Result<Self, TextureError> {
        if levels.len() != layout.mip_count as usize {
            return Err(TextureError::InvalidMipCount);
        }
        for (mip, data) in (0..layout.mip_count).zip(levels) {
            layout.level(mip)?.check(data.as_ref().len() as u64)?;
        }
        let result = Self::allocate_with_shared_sampler(device, layout, sampler)?;
        for (mip, data) in (0..layout.mip_count).zip(levels) {
            result.write(queue, layout.level(mip)?, data.as_ref());
        }
        Ok(result)
    }

    pub fn allocate(device: &w::Device, layout: TextureLayout) -> Result<Self, TextureError> {
        Self::allocate_with_sampler(device, layout, SamplerConfig::default())
    }

    pub fn allocate_with_sampler(
        device: &w::Device,
        layout: TextureLayout,
        sampler_config: SamplerConfig,
    ) -> Result<Self, TextureError> {
        Self::allocate_with_shared_sampler(device, layout, sampler_config.create(device))
    }

    /// Allocate a texture array sharing an existing `w::Sampler` handle with zero extra sampler allocations.
    pub fn allocate_with_shared_sampler(
        device: &w::Device,
        layout: TextureLayout,
        sampler: w::Sampler,
    ) -> Result<Self, TextureError> {
        layout.level(0)?;
        let TextureLayout {
            size,
            format,
            mip_count,
        } = layout;
        let limits = device.limits();
        if size.width.max(size.height) > limits.max_texture_dimension_2d
            || size.depth_or_array_layers > limits.max_texture_array_layers
        {
            return Err(TextureError::InvalidSize);
        }
        if !device.features().contains(format.required_features()) {
            return Err(TextureError::UnsupportedFormat(format));
        }
        let texture = device.create_texture(&w::TextureDescriptor {
            label: Some("vela texture"),
            size,
            format,
            dimension: w::TextureDimension::D2,
            mip_level_count: mip_count,
            sample_count: 1,
            usage: w::TextureUsages::TEXTURE_BINDING
                | w::TextureUsages::COPY_DST
                | if cfg!(feature = "copy-source") {
                    w::TextureUsages::COPY_SRC
                } else {
                    w::TextureUsages::empty()
                },
            view_formats: &[],
        });
        let view = texture.create_view(&w::TextureViewDescriptor {
            dimension: Some(w::TextureViewDimension::D2Array),
            ..Default::default()
        });
        Ok(Self {
            texture,
            view,
            sampler,
        })
    }

    /// Replace this texture's sampler using `config` (e.g. anisotropy or wrap mode).
    pub fn set_sampler(&mut self, device: &w::Device, config: SamplerConfig) {
        self.sampler = config.create(device);
    }

    /// Allocate a renderable texture array (`RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_DST`),
    /// optionally exposing a compatible sRGB/linear reinterpretation on its sampled `D2Array` view
    /// (for example `Rgba8Unorm` storage attachment with an `Rgba8UnormSrgb` sampled `D2Array` view).
    /// Upload-only [`Self::allocate`] and [`Self::upload`] defaults remain unchanged.
    #[cfg(feature = "render-target")]
    pub fn allocate_renderable(
        device: &w::Device,
        layout: TextureLayout,
        options: RenderableArrayOptions,
    ) -> Result<Self, TextureError> {
        let sampler = options.sampler.create(device);
        Self::allocate_renderable_with_shared_sampler(device, layout, options, sampler)
    }

    /// Like [`Self::allocate_renderable`], sharing an existing `w::Sampler` handle.
    #[cfg(feature = "render-target")]
    pub fn allocate_renderable_with_shared_sampler(
        device: &w::Device,
        layout: TextureLayout,
        options: RenderableArrayOptions,
        sampler: w::Sampler,
    ) -> Result<Self, TextureError> {
        layout.level(0)?;
        let TextureLayout {
            size,
            format,
            mip_count,
        } = layout;
        let limits = device.limits();
        if size.width.max(size.height) > limits.max_texture_dimension_2d
            || size.depth_or_array_layers > limits.max_texture_array_layers
        {
            return Err(TextureError::InvalidSize);
        }
        let features = device.features();
        if !features.contains(format.required_features())
            || !format
                .guaranteed_format_features(features)
                .allowed_usages
                .contains(w::TextureUsages::RENDER_ATTACHMENT)
        {
            return Err(TextureError::UnsupportedFormat(format));
        }
        let sampled = options.sampled_format.unwrap_or(format);
        let alt_view = [sampled];
        let view_formats: &[w::TextureFormat] = if sampled != format {
            if !crate::formats::enabled(sampled)
                || !features.contains(sampled.required_features())
                || sampled.remove_srgb_suffix() != format.remove_srgb_suffix()
            {
                return Err(TextureError::UnsupportedFormat(sampled));
            }
            &alt_view
        } else {
            &[]
        };
        let mut usage = w::TextureUsages::TEXTURE_BINDING
            | w::TextureUsages::COPY_DST
            | w::TextureUsages::RENDER_ATTACHMENT;
        if options.copy_src || cfg!(feature = "copy-source") {
            usage |= w::TextureUsages::COPY_SRC;
        }
        let texture = device.create_texture(&w::TextureDescriptor {
            label: Some("vela renderable texture"),
            size,
            format,
            dimension: w::TextureDimension::D2,
            mip_level_count: mip_count,
            sample_count: 1,
            usage,
            view_formats,
        });
        let view = texture.create_view(&w::TextureViewDescriptor {
            format: Some(sampled),
            dimension: Some(w::TextureViewDimension::D2Array),
            ..Default::default()
        });
        Ok(Self {
            texture,
            view,
            sampler,
        })
    }

    /// Create a checked single-layer `D2` view for `(layer, mip)` in the texture's storage format
    /// (suitable as a render-pass color attachment or linear normal/ORM/HUD view).
    pub fn layer_view(&self, layer: u32, mip: u32) -> Result<w::TextureView, TextureError> {
        self.layer_view_with_format(layer, mip, self.texture.format())
    }

    /// Create a checked single-layer `D2` view for `(layer, mip)` with an explicit view `format`
    /// (for example `Rgba8UnormSrgb` for HUD thumbnails on an `Rgba8Unorm` renderable array
    /// allocated with `sampled_format = Some(Rgba8UnormSrgb)`).
    pub fn layer_view_with_format(
        &self,
        layer: u32,
        mip: u32,
        format: w::TextureFormat,
    ) -> Result<w::TextureView, TextureError> {
        let raw = &self.texture;
        if layer >= raw.depth_or_array_layers() {
            return Err(TextureError::InvalidSize);
        }
        if mip >= raw.mip_level_count() {
            return Err(TextureError::InvalidMipCount);
        }
        let storage = raw.format();
        if format != storage && format.remove_srgb_suffix() != storage.remove_srgb_suffix() {
            return Err(TextureError::UnsupportedFormat(format));
        }
        Ok(raw.create_view(&w::TextureViewDescriptor {
            format: Some(format),
            dimension: Some(w::TextureViewDimension::D2),
            base_mip_level: mip,
            mip_level_count: Some(1),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        }))
    }

    /// Replace this texture's sampler with a pre-created shared `w::Sampler`.
    pub fn set_shared_sampler(&mut self, sampler: w::Sampler) {
        self.sampler = sampler;
    }

    /// Upload precomputed base levels plus per-layer extra mip chains into one
    /// texture array without copying the base payload into staging buffers.
    pub fn upload_with_extra(
        device: &w::Device,
        queue: &w::Queue,
        base_layout: TextureLayout,
        base_levels: &[impl AsRef<[u8]>],
        extra_layers: &[&[&[u8]]],
    ) -> Result<Self, TextureError> {
        if base_levels.len() != base_layout.mip_count as usize {
            return Err(TextureError::InvalidMipCount);
        }
        for (mip, data) in (0..base_layout.mip_count).zip(base_levels) {
            base_layout.level(mip)?.check(data.as_ref().len() as u64)?;
        }
        let extra_count =
            u32::try_from(extra_layers.len()).map_err(|_| TextureError::InvalidSize)?;
        let base_layers = base_layout.size.depth_or_array_layers;
        let total_layers = base_layers
            .checked_add(extra_count)
            .ok_or(TextureError::InvalidSize)?;
        let single = TextureLayout {
            size: w::Extent3d {
                depth_or_array_layers: 1,
                ..base_layout.size
            },
            ..base_layout
        };
        for &layer_mips in extra_layers {
            if layer_mips.len() != single.mip_count as usize {
                return Err(TextureError::InvalidMipCount);
            }
            for (mip, data) in (0..single.mip_count).zip(layer_mips) {
                single.level(mip)?.check(data.len() as u64)?;
            }
        }
        let total = TextureLayout {
            size: w::Extent3d {
                depth_or_array_layers: total_layers,
                ..base_layout.size
            },
            ..base_layout
        };
        let result = Self::allocate(device, total)?;
        for (mip, data) in (0..base_layout.mip_count).zip(base_levels) {
            result.write_at(queue, 0, base_layout.level(mip)?, data.as_ref());
        }
        for (offset, &layer_mips) in extra_layers.iter().enumerate() {
            let z = base_layers + offset as u32;
            for (mip, data) in (0..single.mip_count).zip(layer_mips) {
                result.write_at(queue, z, single.level(mip)?, data);
            }
        }
        Ok(result)
    }

    /// Upload a texture array from separate per-layer mip chains without
    /// repacking layers into contiguous per-mip staging buffers.
    pub fn upload_per_layer(
        device: &w::Device,
        queue: &w::Queue,
        single_layout: TextureLayout,
        layers: &[&[&[u8]]],
    ) -> Result<Self, TextureError> {
        let count = u32::try_from(layers.len())
            .ok()
            .filter(|&n| n > 0)
            .ok_or(TextureError::InvalidSize)?;
        let single = TextureLayout {
            size: w::Extent3d {
                depth_or_array_layers: 1,
                ..single_layout.size
            },
            ..single_layout
        };
        for &layer_mips in layers {
            if layer_mips.len() != single.mip_count as usize {
                return Err(TextureError::InvalidMipCount);
            }
            for (mip, data) in (0..single.mip_count).zip(layer_mips) {
                single.level(mip)?.check(data.len() as u64)?;
            }
        }
        let total = TextureLayout {
            size: w::Extent3d {
                depth_or_array_layers: count,
                ..single.size
            },
            ..single
        };
        let result = Self::allocate(device, total)?;
        for (z, &layer_mips) in layers.iter().enumerate() {
            for (mip, data) in (0..single.mip_count).zip(layer_mips) {
                result.write_at(queue, z as u32, single.level(mip)?, data);
            }
        }
        Ok(result)
    }

    /// Write one validated level of this texture (all layers).
    pub fn write(&self, queue: &w::Queue, level: MipLayout, data: &[u8]) {
        self.write_at(queue, 0, level, data);
    }

    /// Write one validated level starting at array layer `first_layer`.
    pub fn write_at(&self, queue: &w::Queue, first_layer: u32, level: MipLayout, data: &[u8]) {
        let mut dst = self.texture.as_image_copy();
        dst.mip_level = level.mip;
        dst.origin.z = first_layer;
        queue.write_texture(
            dst,
            data,
            w::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(level.bytes_per_row),
                rows_per_image: Some(level.rows_per_image),
            },
            level.physical,
        );
    }

    /// Validate and write a full mip chain for one array layer.
    pub fn write_layer(
        &self,
        queue: &w::Queue,
        layer: u32,
        levels: &[impl AsRef<[u8]>],
    ) -> Result<(), TextureError> {
        self.write_layers_at(queue, layer, 1, levels)
    }

    /// Validate every mip before writing `layer_count` contiguous array layers
    /// starting at `first_layer`.
    pub fn write_layers_at(
        &self,
        queue: &w::Queue,
        first_layer: u32,
        layer_count: u32,
        levels: &[impl AsRef<[u8]>],
    ) -> Result<(), TextureError> {
        let raw = &self.texture;
        if layer_count == 0
            || first_layer
                .checked_add(layer_count)
                .is_none_or(|end| end > raw.depth_or_array_layers())
        {
            return Err(TextureError::InvalidSize);
        }
        let layout = TextureLayout {
            size: w::Extent3d {
                depth_or_array_layers: layer_count,
                ..raw.size()
            },
            format: raw.format(),
            mip_count: raw.mip_level_count(),
        };
        if levels.len() != layout.mip_count as usize {
            return Err(TextureError::InvalidMipCount);
        }
        for (mip, data) in (0..layout.mip_count).zip(levels) {
            layout.level(mip)?.check(data.as_ref().len() as u64)?;
        }
        for (mip, data) in (0..layout.mip_count).zip(levels) {
            self.write_at(queue, first_layer, layout.level(mip)?, data.as_ref());
        }
        Ok(())
    }
}
